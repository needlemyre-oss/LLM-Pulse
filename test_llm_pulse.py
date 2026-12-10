import contextlib
import io
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import llm_pulse  # noqa: E402


class _Quiet(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")


class FakeOllama(_Quiet):
    def do_GET(self):
        if self.path == "/api/version":
            self._json({"version": "0.5.7"})
        elif self.path == "/api/tags":
            self._json({"models": [
                {"name": "nomic-embed-text:latest", "size": 274_000_000},
                {"name": "llama3.2:3b", "size": 2_000_000_000},
            ]})
        elif self.path == "/api/ps":
            self._json({"models": [{"name": "llama3.2:3b", "size": 2_400_000_000, "size_vram": 2_400_000_000}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        req = self._body()
        if req.get("model") != "llama3.2:3b":
            return self._json({"error": f"model '{req.get('model')}' not found"}, 404)
        n = req["options"]["num_predict"]
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for _ in range(n):
            self.wfile.write(b'{"response":"tok ","done":false}\n')
        self.wfile.write(json.dumps({"done": True, "eval_count": n, "eval_duration": n * 5_000_000}).encode() + b"\n")


class FakeOpenAI(_Quiet):
    def do_GET(self):
        if self.path == "/v1/models":
            self._json({"object": "list", "data": [{"id": "qwen2.5-7b-instruct"}]})
        else:
            self._json({"error": "nope"}, 404)

    def do_POST(self):
        req = self._body()
        n = req["max_tokens"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _ in range(n):
            chunk = {"choices": [{"delta": {"content": "tok "}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(f'data: {json.dumps({"choices": [], "usage": {"completion_tokens": n}})}\n\n'.encode())
        self.wfile.write(b"data: [DONE]\n\n")


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class LlmPulseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ollama_srv, cls.ollama = serve(FakeOllama)
        cls.openai_srv, cls.openai = serve(FakeOpenAI)

    @classmethod
    def tearDownClass(cls):
        cls.ollama_srv.shutdown()
        cls.openai_srv.shutdown()

    def test_probe_ollama(self):
        s = llm_pulse.probe(None, self.ollama)
        self.assertEqual((s.name, s.flavour, s.version), ("Ollama", "ollama", "0.5.7"))
        self.assertEqual(len(s.models), 2)
        self.assertEqual(s.loaded[0]["name"], "llama3.2:3b")

    def test_probe_openai_autodetect(self):
        s = llm_pulse.probe(None, self.openai)
        self.assertEqual(s.flavour, "openai")
        self.assertEqual(s.models[0]["name"], "qwen2.5-7b-instruct")

    def test_probe_closed_port_returns_none(self):
        self.assertIsNone(llm_pulse.probe("x", "http://127.0.0.1:9", timeout=0.2))

    def test_pick_target_prefers_loaded_then_skips_embeddings(self):
        s = llm_pulse.probe(None, self.ollama)
        self.assertEqual(llm_pulse.pick_target([s])[1], "llama3.2:3b")
        s.loaded = []
        self.assertEqual(llm_pulse.pick_target([s])[1], "llama3.2:3b")  # not the embed model

    def test_bench_ollama_uses_server_timings(self):
        s = llm_pulse.probe(None, self.ollama)
        r = llm_pulse.run_once(s, "llama3.2:3b", "hi", 20)
        self.assertEqual(r.tokens, 20)
        self.assertAlmostEqual(r.tok_per_s, 200.0, places=1)

    def test_bench_openai_counts_usage(self):
        s = llm_pulse.probe(None, self.openai)
        r = llm_pulse.run_once(s, "qwen2.5-7b-instruct", "hi", 15)
        self.assertEqual(r.tokens, 15)
        self.assertGreaterEqual(r.tok_per_s, 0)

    def test_bench_error_message_is_readable(self):
        s = llm_pulse.probe(None, self.ollama)
        with self.assertRaises(Exception) as ctx:
            llm_pulse.run_once(s, "nope:1b", "hi", 5)
        self.assertIn("not found", llm_pulse.describe_error(ctx.exception))

    def test_cli_scan_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = llm_pulse.main(["scan", "--json", "--url", self.ollama, "--url", self.openai])
        data = json.loads(buf.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual({s["flavour"] for s in data["servers"]}, {"ollama", "openai"})

    def test_cli_flags_work_before_subcommand(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            llm_pulse.main(["--json", "--url", self.ollama, "scan"])
        self.assertEqual(len(json.loads(buf.getvalue())["servers"]), 1)

    def test_cli_scan_exit_code_when_nothing_found(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(llm_pulse.main(["scan", "--url", "http://127.0.0.1:9", "--timeout", "0.2"]), 1)

    def test_cli_bench_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = llm_pulse.main(["bench", "--json", "--url", self.ollama, "-n", "2", "--tokens", "10"])
        data = json.loads(buf.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(len(data["runs"]), 2)
        self.assertEqual(data["model"], "llama3.2:3b")

    def test_human_bytes(self):
        self.assertEqual(llm_pulse.human_bytes(2_000_000_000), "2.0 GB")
        self.assertEqual(llm_pulse.human_bytes(None), "?")


if __name__ == "__main__":
    unittest.main()
