#!/usr/bin/env python3
import base64
import json
import mimetypes
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen


API_VERSION = "/openapi/v2"
USER_AGENT = "op-nova/0.3.1"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Expected an HTTP(S) URL")
    return parsed


def api_request(opener, url, key, timeout, payload=None):
    headers = {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    try:
        with opener.open(Request(url, data=body, headers=headers), timeout=timeout) as response:
            task = json.load(response)
            if not isinstance(task, dict):
                raise ValueError("Meshy returned an invalid task response")
            return task, response.headers
    except HTTPError as error:
        with error:
            try:
                message = json.load(error).get("message")
            except (ValueError, AttributeError):
                message = None
        raise ValueError(f"Meshy API HTTP {error.code}" + (f": {message}" if message else "")) from None


def nonempty(value):
    return value.strip() if isinstance(value, str) else ""


def generation_request(data):
    texture = os.environ.get("MESHY_SHOULD_TEXTURE", "true").strip().lower()
    payload = {
        "ai_model": nonempty(data.get("model")) or nonempty(os.environ.get("MESHY_AI_MODEL")) or "latest",
        "should_texture": texture not in ("0", "false", "no"),
        "target_formats": ["glb"],
    }
    if payload["should_texture"]:
        payload["texture_model"] = os.environ.get("MESHY_TEXTURE_MODEL", "meshy-7")

    references = data.get("references")
    reference = nonempty(data.get("reference"))
    if not reference and isinstance(references, list) and references:
        reference = nonempty(references[0])
    if reference:
        if not reference.startswith(("https://", "http://", "data:")):
            mime = mimetypes.guess_type(reference)[0] or "application/octet-stream"
            encoded = base64.b64encode(Path(reference).read_bytes()).decode("ascii")
            reference = f"data:{mime};base64,{encoded}"
        payload["image_url"] = reference
        return "image-to-3d", payload

    prompt = nonempty(data.get("prompt")) or nonempty(data.get("brief"))
    if not prompt:
        raise ValueError("Meshy needs a prompt, brief, or reference image")
    payload["prompt"] = prompt[:800]
    return "text-to-3d", payload


def task_url(base, task_id, location):
    path = f"{API_VERSION}/tasks/{quote(task_id, safe='')}"
    canonical = base + path
    if location:
        target = urlsplit(urljoin(base + "/", location))
        # Text to 3D can return a legacy Location; read all v2 tasks on the Tasks route.
        if target[:2] == urlsplit(base)[:2] and target.path == path:
            return target.geturl()
    return canonical


def poll_delay(headers, default):
    try:
        delay = int(headers.get("Retry-After", ""))
    except ValueError:
        return default
    return delay if delay >= 0 else default


def run(key):
    data = json.load(sys.stdin)
    if not isinstance(data, dict) or data.get("kind") != "model":
        raise ValueError("Expected an OP Nova model request")
    output_dir = nonempty(data.get("output_dir"))
    if not output_dir:
        raise ValueError("Expected output_dir for the GLB")
    endpoint, payload = generation_request(data)
    base = os.environ.get("MESHY_API_BASE", "https://api.meshy.ai").rstrip("/")
    parsed = http_url(base)
    if parsed.path or parsed.query or parsed.fragment or parsed.username is not None:
        raise ValueError("MESHY_API_BASE must be an HTTP(S) origin")
    interval = float(os.environ.get("MESHY_POLL_INTERVAL", "5"))
    timeout = float(os.environ.get("MESHY_TIMEOUT", "600"))
    if not 0 <= interval < float("inf") or not 0 < timeout < float("inf"):
        raise ValueError("MESHY_TIMEOUT must be positive and MESHY_POLL_INTERVAL nonnegative")
    deadline = time.monotonic() + timeout

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Meshy task timed out")
        return seconds

    opener = build_opener(NoRedirect())
    task, headers = api_request(opener, f"{base}{API_VERSION}/{endpoint}", key, remaining(), payload)
    task_id = nonempty(task.get("id")) or nonempty(task.get("result"))
    if not task_id:
        raise ValueError("Meshy create response is missing a task ID")
    url = task_url(base, task_id, headers.get("Location"))
    status = task.get("status")
    while status in (None, "PENDING", "IN_PROGRESS"):
        time.sleep(min(poll_delay(headers, interval), remaining()))
        task, headers = api_request(opener, url, key, remaining())
        status = task.get("status")

    if status in ("FAILED", "CANCELED"):
        error = task.get("task_error")
        message = error.get("message") if isinstance(error, dict) else error
        raise ValueError(f"Meshy task {status}" + (f": {message}" if message else ""))
    if status != "SUCCEEDED":
        raise ValueError("Meshy returned an unknown task status")

    output = task.get("output") or {}
    model_urls = output.get("model_urls") if isinstance(output, dict) else None
    glb_url = nonempty(model_urls.get("glb")) if isinstance(model_urls, dict) else ""
    if not glb_url:
        raise ValueError("Meshy task did not return a GLB URL")
    http_url(glb_url)
    with urlopen(Request(glb_url, headers={"User-Agent": USER_AGENT}), timeout=remaining()) as response:
        glb = response.read()
    if not glb.startswith(b"glTF"):
        raise ValueError("Meshy download is not a GLB")
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.glb").write_bytes(glb)
    print(json.dumps({"file": "model.glb"}))


def main():
    key = os.environ.get("MESHY_API_KEY", "").strip()
    if not key:
        print("Meshy adapter: MESHY_API_KEY must be set", file=sys.stderr)
        return 1
    try:
        run(key)
    except (OSError, ValueError) as error:
        message = str(error).replace(key, "[redacted]")
        print(f"Meshy adapter: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
