import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread


ROOT = Path(__file__).resolve().parent.parent
API = "/openapi/v2"
TASK = f"{API}/tasks/mock-task"
KEY = "test-only-key"
GLB = b"glTF test content"


class MeshyHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, status, data, headers=()):
        is_json = isinstance(data, dict)
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        if is_json:
            self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode() if is_json else data)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, dict(self.headers), payload))
        if self.server.create_error:
            self.reply(401, {"message": f"Invalid credential: {KEY}"})
            return
        task = {"id": "mock-task", "status": "PENDING"}
        location = TASK
        if self.path == f"{API}/text-to-3d":
            task["result"] = task["id"]
            location = f"{API}/text-to-3d/{task['id']}"
        self.reply(202, task, (("Location", location), ("Retry-After", self.server.create_delay)))

    def do_GET(self):
        self.server.requests.append((self.path, dict(self.headers), None))
        if self.path == TASK:
            self.server.polls += 1
            if self.server.polls == 1:
                self.reply(200, {"status": "IN_PROGRESS"}, (("Retry-After", "0"),))
            elif self.server.task_error:
                self.reply(200, {"status": "FAILED", "task_error": {"message": "Mock generation failed"}})
            else:
                url = f"http://127.0.0.1:{self.server.server_port}/asset.glb"
                self.reply(200, {"status": "SUCCEEDED", "output": {"model_urls": {"glb": url}}})
        elif self.path == "/asset.glb":
            self.reply(200, self.server.glb)
        else:
            self.reply(404, {"message": "Unexpected URL"})


class MeshyAdapterTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "run"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MeshyHandler)
        self.server.requests = []
        self.server.polls = 0
        self.server.create_delay = "0"
        self.server.create_error = False
        self.server.task_error = False
        self.server.glb = GLB
        thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def invoke(self, env=None, **fields):
        clean_env = {key: value for key, value in os.environ.items() if not key.startswith("MESHY_")}
        clean_env.update(
            MESHY_API_KEY=KEY,
            MESHY_API_BASE=f"http://127.0.0.1:{self.server.server_port}",
            MESHY_POLL_INTERVAL="10",
            MESHY_TIMEOUT="3",
            NO_PROXY="127.0.0.1",
        )
        clean_env.update(env or {})
        request = {"kind": "model", "output_dir": str(self.output), **fields}
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/meshy-adapter.py")],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            env=clean_env,
            timeout=5,
        )

    def assert_glb(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(json.loads(result.stdout), {"file": "model.glb"})
        self.assertEqual((self.output / "model.glb").read_bytes(), GLB)

    def assert_error(self, result, message):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertNotIn(KEY, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse((self.output / "model.glb").exists())

    def test_text_to_3d(self):
        self.assert_glb(self.invoke(prompt="  a wooden crate  "))
        paths = [path for path, _, _ in self.server.requests]
        self.assertEqual(paths, [f"{API}/text-to-3d", TASK, TASK, "/asset.glb"])
        for _, headers, _ in self.server.requests[:-1]:
            self.assertEqual(headers["User-Agent"], "op-nova/0.3.1")
            self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        self.assertNotIn("Authorization", self.server.requests[-1][1])
        self.assertEqual(self.server.requests[0][2], {
            "prompt": "a wooden crate",
            "ai_model": "latest",
            "should_texture": True,
            "texture_model": "meshy-7",
            "target_formats": ["glb"],
        })

    def test_image_to_3d_with_local_reference(self):
        reference = ROOT / "assets/nova-mark-64.png"
        self.assert_glb(self.invoke(references=[str(reference)], model="meshy-7.5",
                                    env={"MESHY_AI_MODEL": "meshy-6-lite"}))
        path, _, payload = self.server.requests[0]
        self.assertEqual(path, f"{API}/image-to-3d")
        self.assertEqual(payload["ai_model"], "meshy-7.5")
        self.assertEqual(payload["image_url"],
                         "data:image/png;base64," + base64.b64encode(reference.read_bytes()).decode("ascii"))
        self.assertNotIn("prompt", payload)

    def test_mesh_only_with_brief_fallback(self):
        result = self.invoke(prompt=" ", brief=" x" + "y" * 850,
                             env={"MESHY_SHOULD_TEXTURE": "false", "MESHY_AI_MODEL": "meshy-6-lite"})
        self.assert_glb(result)
        payload = self.server.requests[0][2]
        self.assertEqual(payload["prompt"], "x" + "y" * 799)
        self.assertEqual(payload["ai_model"], "meshy-6-lite")
        self.assertIs(payload["should_texture"], False)
        self.assertNotIn("texture_model", payload)

    def test_missing_api_key(self):
        self.assert_error(self.invoke(env={"MESHY_API_KEY": ""}), "MESHY_API_KEY must be set")
        self.assertEqual(self.server.requests, [])

    def test_missing_prompt_and_reference(self):
        self.assert_error(self.invoke(prompt=" ", brief=" ", references=[]), "needs a prompt")
        self.assertEqual(self.server.requests, [])

    def test_failed_task(self):
        self.server.task_error = True
        self.assert_error(self.invoke(prompt="crate"), "Meshy task FAILED: Mock generation failed")

    def test_retry_after_respects_timeout(self):
        self.server.create_delay = "60"
        self.assert_error(self.invoke(prompt="crate", env={"MESHY_TIMEOUT": "0.5"}), "Meshy task timed out")
        self.assertEqual(self.server.polls, 0)

    def test_invalid_glb(self):
        self.server.glb = b"not a glb"
        self.assert_error(self.invoke(prompt="crate"), "download is not a GLB")

    def test_http_error_does_not_echo_api_key(self):
        self.server.create_error = True
        self.assert_error(self.invoke(prompt="crate"), "Meshy API HTTP 401: Invalid credential: [redacted]")


if __name__ == "__main__":
    unittest.main()
