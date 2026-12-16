"""serve/workspace_tools.py - the built-in agent tools: file reading and writing, a directory list,
a shell, and the web, all confined to one workspace directory (where the server was started from,
or --agent-workspace / STRATA_AGENT_WORKSPACE).

The tools are offered to a chat request that asks for server-side tools (`"strata_mcp": true`,
the same opt-in MCP tools use) and run through the very same loop (run_with_mcp): the model
writes a call, this module runs it here, the result goes back to the model, and it continues -
turn after turn - until it answers without tools.  Nothing else changes: a request that does not
ask for server-side tools is served exactly as before.

The object quacks like an McpServer (a `.name` and a `call(tool, arguments, timeout_s, cancel)`
answering in MCP's result shape), so McpHub routes, calls and reports it without a second path.

An agent UI recognises the tools from /health's `agent` field (workspace, tools, bash) and drives
them through /v1/chat/completions - the standard tool-calling API, no private protocol.
"""

import os
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

BASH_TIMEOUT_S = 120                # the shell's own limit, however long the hub waits for an MCP server
MAX_PATH_BYTES = 4096
MAX_READ_FILE_BYTES = 8 * 1024 * 1024
READ_OUTPUT_BYTES = 256 * 1024
MAX_WRITE_BYTES = 1024 * 1024
MAX_EDIT_STRING_BYTES = 512 * 1024
MAX_LIST_ENTRIES = 1000
BASH_OUTPUT_BYTES = 64 * 1024
READ_LINE_DEFAULT = 2000
READ_LINE_MAX = 5000
WEB_TIMEOUT_S = 25
WEB_MAX_CHARS = 40 * 1024
WEB_AGENT_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36")


class ToolOutcome:
    __slots__ = ("ok", "output")

    def __init__(self, ok, output):
        self.ok, self.output = ok, output


def _fail(message):
    return ToolOutcome(False, message)


def _arg_string(args, key):
    v = args.get(key)
    return v if isinstance(v, str) else None


def _arg_int(args, key, low, high, fallback):
    """The fallback when absent or null; None on a wrong type or out of range."""
    if key not in args or args[key] is None:
        return fallback
    v = args[key]
    if isinstance(v, bool) or not isinstance(v, int) or v < low or v > high:
        return None
    return v


def human_bytes(n):
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n // 1024} KiB"
    if n < 1024 * 1024 * 1024:
        return f"{n // (1024 * 1024)} MiB"
    return f"{n // (1024 * 1024 * 1024)} GiB"


# ── Workspace and path confinement ─────────────────────────────────────────────────────

def _canon_dir(path):
    try:
        resolved = str(os.path.realpath(path))
    except OSError:
        return None
    return resolved if os.path.isdir(resolved) else None


def path_inside(candidate, root):
    c, r = str(candidate), str(root)
    if c == r:
        return True
    if len(c) <= len(r) or c[:len(r)] != r:
        return False
    return c[len(r)] in "/\\"


def resolve_workspace(requested):
    """'~' expands; the result must be an existing directory, or None."""
    home = os.path.expanduser("~")
    candidate = requested or home
    if candidate.startswith("~"):
        rest = candidate[1:].lstrip("/\\")
        candidate = os.path.join(home, rest) if rest else home
    try:
        resolved = str(os.path.realpath(candidate))
    except OSError:
        return None
    return resolved if os.path.isdir(resolved) else None


def read_text_file(path, max_bytes):
    try:
        if not os.path.isfile(path):
            return (False, "", f"not a readable file: {path}")
        size = os.path.getsize(path)
        if size > max_bytes:
            return (False, "", f"file is {size} bytes; limit is {max_bytes}")
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return (False, "", f"cannot read {path}")
    if b"\0" in data[:8192]:
        return (False, "", f"binary file: {path}")
    return (True, data.decode("utf-8", "replace"), "")


def write_text_file(path, text):
    parent = os.path.dirname(path)
    if parent:
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError:
            return (False, f"cannot create directory for {path}")
        if not os.path.isdir(parent):
            return (False, f"cannot create directory for {path}")
    try:
        with open(path, "wb") as f:
            f.write(text.encode("utf-8", "replace"))
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        return (False, f"cannot open {path} for writing")
    return (True, "")


# ── The tools ──────────────────────────────────────────────────────────────────────────

def tool_list_dir(root, args):
    requested = _arg_string(args, "path")
    if requested is None:
        requested = "."
    dirpath = _resolve(root, requested, False)
    if dirpath is None:
        return _fail("path is outside the workspace or invalid: " + requested)
    if not os.path.isdir(dirpath):
        return _fail("not a directory: " + requested)
    lines, overflowed = [], False
    try:
        with os.scandir(dirpath) as it:
            for entry in it:
                if len(lines) >= MAX_LIST_ENTRIES:
                    overflowed = True
                    break
                try:
                    if entry.is_dir():
                        lines.append(entry.name + "/")
                    else:
                        size = entry.stat().st_size if entry.is_file() else 0
                        lines.append(f"{entry.name}  {human_bytes(size)}")
                except OSError:
                    lines.append(entry.name)
    except OSError:
        return _fail("cannot list directory: " + requested)
    lines.sort()
    if overflowed:
        lines.append(f"[showing first {MAX_LIST_ENTRIES} entries]")
    if not lines:
        return ToolOutcome(True, "(empty directory)")
    return ToolOutcome(True, "\n".join(lines))


def tool_read_file(root, args):
    path_arg = _arg_string(args, "path")
    if path_arg is None:
        return _fail("missing required argument 'path'")
    file = _resolve(root, path_arg, False)
    if file is None:
        return _fail("path is outside the workspace or invalid: " + path_arg)
    offset = _arg_int(args, "offset", 1, 100000000, 1)
    if offset is None:
        return _fail("'offset' must be an integer >= 1")
    limit = _arg_int(args, "limit", 1, READ_LINE_MAX, READ_LINE_DEFAULT)
    if limit is None:
        return _fail("'limit' must be an integer in [1, 5000]")
    ok, text, error = read_text_file(file, MAX_READ_FILE_BYTES)
    if not ok:
        return _fail(error)
    lines, begin = [], 0
    while True:                                       # no trailing empty line
        nl = text.find("\n", begin)
        if nl < 0:
            lines.append(text[begin:])
            break
        lines.append(text[begin:nl])
        begin = nl + 1
        if begin >= len(text):
            break
    start = offset - 1
    if start >= len(lines):
        return _fail(f"offset {offset} is past the end of the file ({len(lines)} lines)")
    end = min(len(lines), start + limit)
    window = "\n".join(lines[start:end])
    if len(window.encode("utf-8", "replace")) > READ_OUTPUT_BYTES:
        window = window.encode("utf-8", "replace")[:READ_OUTPUT_BYTES].decode("utf-8", "replace") \
            + "\n[line window truncated]"
    if start > 0 or end < len(lines):
        window += f"\n[showing lines {offset}-{end} of {len(lines)}]"
    return ToolOutcome(True, window)


def tool_write_file(root, args):
    path_arg = _arg_string(args, "path")
    content = _arg_string(args, "content")
    if path_arg is None:
        return _fail("missing required argument 'path'")
    if content is None:
        return _fail("missing required argument 'content'")
    size = len(content.encode("utf-8", "replace"))
    if size > MAX_WRITE_BYTES:
        return _fail(f"content is {size} bytes; limit is {MAX_WRITE_BYTES}")
    file = _resolve(root, path_arg, True)
    if file is None:
        return _fail("path is outside the workspace or invalid: " + path_arg)
    ok, error = write_text_file(file, content)
    if not ok:
        return _fail(error)
    return ToolOutcome(True, f"wrote {size} bytes to {path_arg}")


def tool_edit_file(root, args):
    path_arg = _arg_string(args, "path")
    old_string = _arg_string(args, "old_string")
    new_string = _arg_string(args, "new_string")
    if path_arg is None:
        return _fail("missing required argument 'path'")
    if old_string is None or not old_string:
        return _fail("missing required argument 'old_string'")
    if new_string is None:
        return _fail("missing required argument 'new_string'")
    if max(len(old_string.encode()), len(new_string.encode())) > MAX_EDIT_STRING_BYTES:
        return _fail(f"old_string/new_string exceed the {MAX_EDIT_STRING_BYTES} byte limit")
    file = _resolve(root, path_arg, True)
    if file is None:
        return _fail("path is outside the workspace or invalid: " + path_arg)
    ok, text, error = read_text_file(file, MAX_READ_FILE_BYTES)
    if not ok:
        return _fail(error)
    matches = text.count(old_string)
    if matches == 0:
        return _fail("old_string not found in " + path_arg)
    if matches > 1:
        return _fail(f"old_string matches {matches} times in {path_arg}; include surrounding context "
                     "to disambiguate")
    ok, error = write_text_file(file, text.replace(old_string, new_string, 1))
    if not ok:
        return _fail(error)
    return ToolOutcome(True, f"edited {path_arg} (1 replacement)")


def _spawn_shell(command, cwd):
    """The shell process for a bash call.  POSIX: `sh -c` in its own session, so a timeout or a cancel
    kills the whole process tree.  Windows: `cmd /c` (no `sh` there, and no process groups either -
    only the direct child dies)."""
    if os.name == "nt":
        return subprocess.Popen(["cmd", "/c", command], cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
    script = f"cd {shlex.quote(cwd)} 2>/dev/null || exit 127\n{command}"
    return subprocess.Popen(["sh", "-c", script], cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)


def _terminate(proc):
    try:
        if os.name == "nt":
            proc.kill()                                   # TerminateProcess: the direct child
        else:
            os.killpg(os.getpgid(proc.pid), 9)
    except (OSError, ProcessLookupError):
        pass


def run_bash(command, cwd, timeout_s, cancel=None):
    """`sh -c` (`cmd /c` on Windows) with the workspace as the working directory, stdout and stderr merged,
    the process killed on timeout or cancel, output capped, a non-zero exit a failure.  The output is read
    on its own thread (select() cannot watch a pipe on Windows) so a silent command still times out."""
    try:
        proc = _spawn_shell(command, cwd)
    except OSError as e:
        return _fail(f"cannot start shell: {e}")
    chunks = []

    def drain():
        try:
            while True:
                b = proc.stdout.read(65536)
                if not b:
                    break
                chunks.append(b)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout_s
    timed_out = False
    while True:
        if cancel is not None and cancel.is_set():
            _terminate(proc)
            proc.wait()
            reader.join(2.0)
            return _fail("cancelled")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        if proc.poll() is not None:
            break
        time.sleep(min(0.05, remaining))
    if timed_out:
        _terminate(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    reader.join(5.0)                     # EOF once the process is gone; a grandchild holding the pipe may delay it
    try:
        proc.stdout.close()
    except (OSError, ValueError):
        pass
    out, truncated = bytearray(), False
    for b in chunks:
        take = min(len(b), BASH_OUTPUT_BYTES - len(out))
        out += b[:take]
        if take < len(b):
            truncated = True
            break
    if timed_out:
        return _fail(f"timed out after {timeout_s}s")
    if truncated:
        out += b"\n[output truncated]"
    code = proc.returncode
    text = out.decode("utf-8", "replace")
    if code is not None and code < 0:
        return _fail(f"killed by signal {-code}")
    if code != 0:
        return _fail(f"exit code {code}" + ("" if not text else "\n" + text))
    return ToolOutcome(True, text if text else "(no output)")


def tool_bash(root, args, cancel=None):
    command = _arg_string(args, "command")
    if command is None or not command:
        return _fail("missing required argument 'command'")
    if len(command.encode("utf-8", "replace")) > MAX_EDIT_STRING_BYTES:
        return _fail("command exceeds the length limit")
    return run_bash(command, root, BASH_TIMEOUT_S, cancel)


# ── Web tools ──────────────────────────────────────────────────────────────────────────

def _url_encode(s):
    return urllib.parse.quote(s, safe="-_.~")


def _ci_find(haystack, needle, start=0):
    return haystack.lower().find(needle.lower(), start)


def _ddg_target(href):
    u = href.find("uddg=")
    if u < 0:
        return href
    s = u + 5
    e = href.find("&", s)
    enc = href[s:] if e < 0 else href[s:e]
    dec = urllib.parse.unquote(enc)
    return dec if dec else href


def html_to_text(html):
    """Drop script/style/etc and comments, break on block tags, strip the rest, decode a few
    entities, collapse whitespace runs."""
    s = html
    for tag in ("script", "style", "noscript", "head", "svg"):
        open_tag, close_tag = "<" + tag, "</" + tag + ">"
        while True:
            o = _ci_find(s, open_tag, 0)
            if o < 0:
                break
            c = _ci_find(s, close_tag, o)
            if c < 0:
                s = s[:o]
                break
            s = s[:o] + s[c + len(close_tag):]
    while True:
        o = s.find("<!--")
        if o < 0:
            break
        c = s.find("-->", o + 4)
        if c < 0:
            s = s[:o]
            break
        s = s[:o] + s[c + 3:]
    for brk in ("<br>", "<br/>", "</p>", "</div>", "<li>", "</li>", "<tr>", "</tr>",
                "<h1>", "</h1>", "<h2>", "</h2>", "<h3>", "</h3>", "<h4>", "</h4>",
                "<h5>", "</h5>", "<h6>", "</h6>"):
        pos = 0
        while True:
            pos = _ci_find(s, brk, pos)
            if pos < 0:
                break
            s = s[:pos] + "\n" + s[pos + len(brk):]
            pos += 1
    out, i = [], 0
    while i < len(s):
        if s[i] == "<":
            e = s.find(">", i)
            i = len(s) if e < 0 else e + 1
            continue
        out.append(s[i])
        i += 1
    s = "".join(out)
    entities = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "#39": "'", "nbsp": " "}
    out, i = [], 0
    while i < len(s):
        if s[i] == "&":
            e = s.find(";", i)
            if 0 <= e - i <= 10:
                repl = entities.get(s[i + 1:e])
                if repl:
                    out.append(repl)
                    i = e + 1
                    continue
        out.append(s[i])
        i += 1
    s = "".join(out)
    out, nl = [], 0
    for c in s:
        if c == "\n":
            nl += 1
            if nl <= 2:
                out.append("\n")
        elif c in " \t\f":
            if out and out[-1] not in " \n":
                out.append(" ")
        else:
            out.append(c)
    s = "".join(out)
    return s


def _http_get(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": WEB_AGENT_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (True, r.read().decode("utf-8", "replace"), "")
    except urllib.error.HTTPError as e:
        try:
            return (True, e.read().decode("utf-8", "replace"), "")
        except Exception:
            return (False, "", f"HTTP {e.code}")
    except Exception as e:
        return (False, "", str(e))


def tool_web_fetch(args):
    url = _arg_string(args, "url")
    if not url:
        return _fail("web_fetch requires a 'url'")
    if not url.startswith("http://") and not url.startswith("https://"):
        return _fail("web_fetch url must start with http:// or https://")
    ok, body, err = _http_get(url, WEB_TIMEOUT_S)
    if not ok:
        return _fail("web_fetch failed: " + err)
    text = html_to_text(body)
    if len(text.encode("utf-8", "replace")) > WEB_MAX_CHARS:
        text = text.encode("utf-8", "replace")[:WEB_MAX_CHARS].decode("utf-8", "replace") + "\n[truncated]"
    if not text:
        text = "(empty response)"
    return ToolOutcome(True, text)


def tool_web_search(args):
    q = _arg_string(args, "query")
    if not q:
        return _fail("web_search requires a 'query'")
    url = "https://html.duckduckgo.com/html/?q=" + _url_encode(q)
    ok, body, err = _http_get(url, WEB_TIMEOUT_S + 2)
    if not ok:
        return _fail("web search failed: " + err)
    out = f"Web search results for: {q}\n\n"
    pos, n = 0, 0
    while n < 8:
        pos = _ci_find(body, "result__a", pos)
        if pos < 0:
            break
        tag_open = body.rfind("<a", 0, pos + 1)
        tag_close = body.find(">", pos)
        if tag_open < 0 or tag_close < 0:
            break
        tag = body[tag_open:tag_close + 1]
        href = title = ""
        hp = tag.find('href="')
        if hp >= 0:
            h0 = hp + 6
            h1 = tag.find('"', h0)
            if h1 >= 0:
                href = _ddg_target(tag[h0:h1])
        t0 = tag_close + 1
        t1 = body.find("</a>", t0)
        if t1 >= 0:
            title = html_to_text(body[t0:t1])
        if href or title:
            n += 1
            out += f"{n}. {title}\n   {href}\n"
        pos = tag_close + 1
    if n == 0:
        text = html_to_text(body)
        if len(text.encode("utf-8", "replace")) > WEB_MAX_CHARS:
            text = text.encode("utf-8", "replace")[:WEB_MAX_CHARS].decode("utf-8", "replace")
        return ToolOutcome(True, "No parsed results; raw page text:\n" + text)
    out += "\nUse web_fetch on a result URL to read the full page."
    return ToolOutcome(True, out)


# ── The tool set ───────────────────────────────────────────────────────────────────────

def _string_property(description):
    return {"type": "string", "description": description}


def _tool_specs():
    """(name, description, parameters schema, handler) - the handlers take (root, args[, cancel])."""
    specs = [
        ("read_file", "Read a text file inside the workspace. Returns a line window of the file.",
         {"type": "object",
          "properties": {"path": _string_property("File path, relative to the workspace or absolute inside it."),
                         "offset": {"type": "integer", "description": "First line to read (1-based, default 1)."},
                         "limit": {"type": "integer", "description": "Maximum lines to return (default 2000, max 5000)."}},
          "required": ["path"], "additionalProperties": False},
         tool_read_file),
        ("write_file", "Write a file inside the workspace, creating parent directories. Overwrites.",
         {"type": "object",
          "properties": {"path": _string_property("File path, relative to the workspace or absolute inside it."),
                         "content": _string_property("Full file content.")},
          "required": ["path", "content"], "additionalProperties": False},
         tool_write_file),
        ("edit_file", "Replace an exact string in a file inside the workspace. old_string must match exactly once.",
         {"type": "object",
          "properties": {"path": _string_property("File path, relative to the workspace or absolute inside it."),
                         "old_string": _string_property("Exact text to replace; include surrounding context."),
                         "new_string": _string_property("Replacement text.")},
          "required": ["path", "old_string", "new_string"], "additionalProperties": False},
         tool_edit_file),
        ("list_dir", "List a directory inside the workspace: one entry per line, sizes for files, '/' after directories.",
         {"type": "object",
          "properties": {"path": _string_property("Directory, relative to the workspace or absolute inside it "
                                                  "(default: the workspace root).")},
          "additionalProperties": False},
         tool_list_dir),
    ]
    return specs


def _web_specs():
    return [
        ("web_fetch", "Fetch a URL over HTTP(S) and return its readable text. Use it to read an article, "
                      "documentation or a page the user names or that web_search found.",
         {"type": "object",
          "properties": {"url": _string_property("Absolute http(s) URL to fetch.")},
          "required": ["url"], "additionalProperties": False},
         None),
        ("web_search", "Search the web and return ranked result titles and URLs. Use it to find sources "
                       "for a question about the world, then web_fetch the promising ones.",
         {"type": "object",
          "properties": {"query": _string_property("Search query.")},
          "required": ["query"], "additionalProperties": False},
         None),
    ]


def _bash_spec():
    shell = "cmd /c" if os.name == "nt" else "sh -c"
    return ("bash", f"Run a shell command (`{shell}`) with the workspace as the working directory. "
                    "stdout and stderr are merged; a non-zero exit is a failure.",
            {"type": "object",
             "properties": {"command": _string_property("The command to run.")},
             "required": ["command"], "additionalProperties": False},
            tool_bash)


class WorkspaceTools:
    """The built-in tools over one workspace directory.  McpHub routes and calls it like any
    server of its own: `.name`, and `call(tool, arguments, timeout_s, cancel)` answering in MCP's
    result shape (`{"content": [{"type": "text", ...}], "isError": ...}`)."""

    def __init__(self, workspace, bash=True, web=True):
        root = _canon_dir(workspace)
        if root is None:
            raise ValueError(f"workspace is not a readable directory: {workspace}")
        self.workspace = root
        self.bash, self.web = bool(bash), bool(web)

    @property
    def name(self):
        return "workspace"

    def specs(self):
        out = _tool_specs()
        if self.web:
            out += [(n, d, p, None) for n, d, p, _ in _web_specs()]
        if self.bash:
            out.append(_bash_spec())
        return out

    @property
    def tools(self):
        """The tool list in the shape McpServer keeps it ({name, description, inputSchema}), so McpHub routes,
        offers and reports the built-ins through the very same code as a configured server's tools."""
        return [{"name": n, "description": d, "inputSchema": p} for n, d, p, _ in self.specs()]

    def names(self):
        return {n for n, _, _, _ in self.specs()}

    def _resolve(self, requested, write):
        """An absolute path inside the workspace, or a path under the root, or None."""
        if not requested or len(requested.encode("utf-8", "replace")) > MAX_PATH_BYTES:
            return None
        if any(ord(c) < 0x20 for c in requested):
            return None
        candidate = requested
        if not os.path.isabs(candidate):
            candidate = os.path.join(self.workspace, candidate)
        try:
            resolved = str(os.path.realpath(candidate))
        except OSError:
            return None
        return resolved if path_inside(resolved, self.workspace) else None

    def call(self, tool, arguments, timeout_s=None, cancel=None):
        """One call, in MCP's result shape.  The hub caps the text and counts it."""
        arguments = arguments if isinstance(arguments, dict) else {}
        if tool in ("read_file", "write_file", "edit_file", "list_dir"):
            handler = {t[0]: t[3] for t in _tool_specs()}[tool]
            out = handler(self.workspace, arguments)
        elif tool == "bash":
            if not self.bash:
                out = _fail("the bash tool is not available on this server")
            else:
                out = tool_bash(self.workspace, arguments, cancel)
        elif tool == "web_fetch":
            if not self.web:
                out = _fail("the web tools are not available on this server")
            else:
                out = tool_web_fetch(arguments)
        elif tool == "web_search":
            if not self.web:
                out = _fail("the web tools are not available on this server")
            else:
                out = tool_web_search(arguments)
        else:
            out = _fail("unknown tool '" + str(tool) + "'")
        return {"content": [{"type": "text", "text": out.output}], "isError": not out.ok}


def _resolve(root, requested, write):
    """Kept for the module-level tool functions: the workspace root is all there is."""
    if not requested or len(requested.encode("utf-8", "replace")) > MAX_PATH_BYTES:
        return None
    if any(ord(c) < 0x20 for c in requested):
        return None
    candidate = requested
    if not os.path.isabs(candidate):
        candidate = os.path.join(root, candidate)
    try:
        resolved = str(os.path.realpath(candidate))
    except OSError:
        return None
    return resolved if path_inside(resolved, root) else None