"""serve/test_workspace_tools.py - the built-in agent tools (serve/workspace_tools.py): the tools themselves and
their path confinement, the hub routing that offers them under their plain names (status does not count them:
the web app's own chat must not change), and the tool loop running one over HTTP against the mock engine
(no GPU, no pack, no MCP server).

    python -m unittest serve.test_workspace_tools -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.mcp import McpHub  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_mcp import ScriptedEngine, call_script  # noqa: E402
from serve.workspace_tools import WorkspaceTools  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Tools(unittest.TestCase):
    """The seven tools over one workspace: reading and writing, editing, listing, the shell, and the paths
    that must not leave the workspace."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = str(Path(self.dir.name).resolve())
        self.tools = WorkspaceTools(self.root)
        self.addCleanup(self.dir.cleanup)

    def call(self, name, **args):
        res = self.tools.call(name, args)
        return (not res.get("isError"), res["content"][0]["text"])

    def test_write_read_edit_list(self):
        ok, out = self.call("write_file", path="notes/todo.txt", content="one\ntwo\nthree\n")
        self.assertTrue(ok, out)
        ok, out = self.call("read_file", path="notes/todo.txt")
        self.assertTrue(ok, out)
        self.assertEqual(out, "one\ntwo\nthree")
        ok, out = self.call("read_file", path="notes/todo.txt", offset=2, limit=1)
        self.assertTrue(ok, out)
        self.assertEqual(out, "two\n[showing lines 2-2 of 3]")
        ok, out = self.call("edit_file", path="notes/todo.txt", old_string="two", new_string="2")
        self.assertTrue(ok, out)
        self.assertEqual(Path(self.root, "notes/todo.txt").read_text(), "one\n2\nthree\n")
        ok, out = self.call("list_dir", path="notes")
        self.assertTrue(ok, out)
        self.assertIn("todo.txt", out)
        ok, out = self.call("list_dir")
        self.assertTrue(ok, out)
        self.assertIn("notes/", out)

    def test_edit_needs_exactly_one_match(self):
        self.call("write_file", path="a.txt", content="x\n")
        ok, out = self.call("edit_file", path="a.txt", old_string="never", new_string="y")
        self.assertFalse(ok)
        self.assertIn("not found", out)
        self.call("write_file", path="b.txt", content="dup\ndup\n")
        ok, out = self.call("edit_file", path="b.txt", old_string="dup", new_string="x")
        self.assertFalse(ok)
        self.assertIn("matches 2 times", out)

    def test_paths_stay_inside_the_workspace(self):
        for name, args in (("write_file", {"path": "../escape.txt", "content": "x"}),
                           ("read_file", {"path": "/etc/passwd"}),
                           ("edit_file", {"path": "../escape.txt", "old_string": "a", "new_string": "b"}),
                           ("list_dir", {"path": "/"})):
            with self.subTest(name=name, args=args):
                ok, out = self.call(name, **args)
                self.assertFalse(ok)
                self.assertIn("outside the workspace", out)
        self.assertFalse(Path(self.root).parent.joinpath("escape.txt").exists())
        # a symlink inside the workspace must not lead out either (realpath decides, not the path as written)
        outside = Path(self.dir.name).parent / "outside-target.txt"
        outside.write_text("secret")
        self.addCleanup(outside.unlink, missing_ok=True)
        link = Path(self.root) / "link.txt"
        link.symlink_to(outside)
        ok, out = self.call("read_file", path="link.txt")
        self.assertFalse(ok)
        self.assertIn("outside the workspace", out)

    def test_bash_runs_in_the_workspace(self):
        ok, out = self.call("bash", command="pwd")
        self.assertTrue(ok, out)
        self.assertEqual(out.strip(), self.root)
        self.call("write_file", path="in.txt", content="data")
        ok, out = self.call("bash", command="cat in.txt && echo done")
        self.assertTrue(ok, out)
        self.assertEqual(out, "datadone\n")
        ok, out = self.call("bash", command="exit 3")
        self.assertFalse(ok)
        self.assertIn("exit code 3", out)
        ok, out = self.call("bash", command="echo oops >&2; exit 1")
        self.assertFalse(ok)
        self.assertIn("oops", out)                                    # stderr is merged

    def test_missing_and_wrong_arguments(self):
        ok, out = self.call("read_file")
        self.assertFalse(ok)
        self.assertIn("missing required argument", out)
        ok, out = self.call("read_file", path="a.txt", offset="first")
        self.assertFalse(ok)
        ok, out = self.call("no_such_tool")
        self.assertFalse(ok)
        self.assertIn("unknown tool", out)

    def test_the_tool_list(self):
        names = [t["name"] for t in self.tools.tools]
        self.assertEqual(names, ["read_file", "write_file", "edit_file", "list_dir",
                                 "web_fetch", "web_search", "bash"])
        for t in self.tools.tools:
            self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertIn("description", t)
        self.assertTrue(self.tools.call("bash", {"command": "true"})["content"])   # the MCP result shape
        no_shell = WorkspaceTools(self.root, bash=False, web=False)
        self.assertEqual([t["name"] for t in no_shell.tools],
                         ["read_file", "write_file", "edit_file", "list_dir"])
        res = self.tools.call("web_fetch", {})                     # the raw MCP result shape, not the tuple
        self.assertTrue(res["isError"])


class HubRouting(unittest.TestCase):
    """McpHub offers and calls the built-ins like an MCP server's tools - under their plain names - but does not
    count them in status(): the web app offers server-side tools on its own only when a configured server does."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = str(Path(self.dir.name).resolve())
        self.hub = McpHub({})
        self.hub.attach_workspace(WorkspaceTools(self.root))
        self.addCleanup(self.dir.cleanup)

    def test_routes_and_templates(self):
        routes = self.hub.routes()
        self.assertIn("bash", routes)
        self.assertIs(routes["bash"][0], self.hub.builtin)
        tmpl = {t["name"]: t for t in self.hub.template_tools()}
        self.assertEqual(len(tmpl), 7)
        self.assertEqual(tmpl["bash"]["parameters"]["required"], ["command"])
        self.assertEqual([t["name"] for t in self.hub.template_tools(exclude={"bash"})],
                         ["read_file", "write_file", "edit_file", "list_dir", "web_fetch", "web_search"])

    def test_status_does_not_count_the_builtins(self):
        status = self.hub.status()
        self.assertEqual(status["servers"], [])
        self.assertEqual(status["tools"], 0)

    def test_call(self):
        r = self.hub.call("bash", {"command": "echo hub"})
        self.assertTrue(r["ok"], r["text"])
        self.assertEqual(r["text"], "hub\n")
        self.assertEqual((r["server"], r["tool"]), ("workspace", "bash"))
        r = self.hub.call("read_file", {"path": "nope.txt"})
        self.assertFalse(r["ok"])
        self.assertIn("not a readable file", r["text"])


class HttpLoop(unittest.TestCase):
    """The chat over HTTP (`"strata_mcp": true`, as an agent UI sends it): the model calls a built-in tool, the
    server runs it in the workspace, the model answers with its result; a request that does not ask sees nothing."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = str(Path(self.dir.name).resolve())
        self.hub = McpHub({}, {"max_rounds": 2})
        self.hub.attach_workspace(WorkspaceTools(self.root))
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.dir.cleanup()

    def start(self, *scripts):
        tok = ByteTokenizer()
        self.engine = ScriptedEngine(tok, list(scripts))
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.mcp = self.hub
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, body, stream=True):
        body = {"model": "m", "messages": [{"role": "user", "content": "do it"}], "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    @staticmethod
    def chunks(text):
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]

    def test_tool_call_then_answer(self):
        self.start(call_script("write_file", path="out.txt", content="hello from the tool"),
                   "</think>\n\nWrote it.")
        code, text = self.post({"strata_mcp": True})
        self.assertEqual(code, 200, text)
        cs = self.chunks(text)
        mcp = [c["strata_mcp"] for c in cs if "strata_mcp" in c]
        self.assertEqual([m["event"] for m in mcp], ["start", "call", "result"])
        self.assertEqual(mcp[1]["arguments"], {"path": "out.txt", "content": "hello from the tool"})
        self.assertEqual((mcp[1]["server"], mcp[1]["tool"]), ("workspace", "write_file"))
        self.assertTrue(mcp[2]["ok"], mcp[2]["text"])
        self.assertEqual(Path(self.root, "out.txt").read_text(), "hello from the tool")
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in cs)
        self.assertEqual(content, "Let me check.Wrote it.")
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertIn('"name": "write_file"', self.engine.prompt_text(0))     # the built-ins are in the prompt
        self.assertIn("<tool_response>\nwrote", self.engine.prompt_text(1))   # and the result reaches the model
        self.assertEqual(cs[-1]["choices"][0]["finish_reason"], "stop")

    def test_health_advertises_the_agent(self):
        self.start("</think>\n\nok.")
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            health = json.loads(r.read().decode())
        agent = health["agent"]
        self.assertEqual(agent["transport"], "chat")
        self.assertEqual(agent["workspace"], self.root)
        self.assertEqual(agent["bash"], True)
        self.assertEqual(sorted(agent["tools"]),
                         ["bash", "edit_file", "list_dir", "read_file", "web_fetch", "web_search", "write_file"])
        self.assertEqual(agent["max_turns"], agent["max_rounds"])

    def test_plain_requests_get_no_builtin_tools(self):
        self.start(call_script("write_file", path="x.txt", content="y"), "</think>\n\nnever")
        code, text = self.post({})
        self.assertEqual(code, 200, text)
        self.assertNotIn("write_file", self.engine.prompt_text(0))
        cs = self.chunks(text)
        self.assertFalse([c for c in cs if "strata_mcp" in c])
        self.assertFalse(Path(self.root, "x.txt").exists())
        for req in ({"strata_mcp": "yes"}, {"strata_mcp": 1}):         # only a real true opts in
            self.post(req)
            self.assertNotIn("write_file", self.engine.prompt_text(-1))

    def test_non_stream(self):
        self.start(call_script("list_dir"), "</think>\n\n(listed)")
        code, text = self.post({"strata_mcp": True}, stream=False)
        self.assertEqual(code, 200, text)
        msg = json.loads(text)["choices"][0]["message"]
        self.assertEqual(msg["content"], "Let me check.(listed)")
        self.assertTrue(msg["strata_mcp"][-1]["ok"])


if __name__ == "__main__":
    unittest.main()