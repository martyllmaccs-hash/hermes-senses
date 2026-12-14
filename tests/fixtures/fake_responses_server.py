"""Offline Responses-API fixture server (O3 contract).

Loopback only. Each POST consumes the next scripted step and answers with an SSE stream in the shape the
installed Hermes Codex runtime consumes (``response.output_item.done`` items, then a terminal
``response.completed``), or with an HTTP error body. Request bodies are kept IN MEMORY ONLY so tests can
inspect what reached the wire; nothing is written to disk.

Contract (stable for Sonnet's tests):

    server = FakeResponsesServer([step, step, ...]).start()
    server.base_url                  # "http://127.0.0.1:<port>/v1"
    server.requests                  # list[dict] parsed JSON bodies, in order
    server.raw_requests              # list[bytes]
    server.stop()

    step = Reply(items=[...])        # 200 SSE stream with these output items
    step = Fail(status=400, error={"code": ..., "message": ..., "type": ...})
    step = callable(body) -> Reply | Fail   # computed from the received body

Fixture outputs are synthetic. Nothing here is evidence of perception by any model.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Union

FIXTURE_MODEL = "fixture-model"


@dataclass
class Reply:
    items: list[dict[str, Any]]
    response_id: str = "resp_fixture"
    status: str = "completed"


@dataclass
class Fail:
    status: int = 400
    error: dict[str, Any] = field(default_factory=lambda: {
        "type": "invalid_request_error", "code": "fixture_error", "message": "fixture rejection"})


Step = Union[Reply, Fail, Callable[[dict[str, Any]], Union[Reply, Fail]]]


def text_message(text: str, msg_id: str = "msg_fixture") -> dict[str, Any]:
    return {"type": "message", "id": msg_id, "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def function_call(name: str, arguments: dict[str, Any] | str, call_id: str, item_id: str = "fc_fixture") -> dict:
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"type": "function_call", "id": item_id, "call_id": call_id, "name": name,
            "arguments": args, "status": "completed"}


def video_read_call(call_id: str, video_id: str, start: float, end: float, *, fps: float = 2,
                    width: int = 64, height: int = 36, modalities=("frames", "audio"),
                    compression: float | None = 0.05, item_id: str = "vrc_fixture") -> dict[str, Any]:
    """Documented client ``video_read_call`` shape (tools-video-understanding guide)."""
    item: dict[str, Any] = {
        "type": "video_read_call", "id": item_id, "call_id": call_id, "execution": "client",
        "status": "completed", "video_id": video_id, "start_seconds": start, "end_seconds": end,
        "modalities": list(modalities), "frames": {"fps": fps, "size": {"width": width, "height": height}},
    }
    if compression is not None:
        item["compression"] = compression
    return item


def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


REPLAYED_ID_TYPES = {"video_read_call", "video_metadata_call", "function_call", "reasoning"}


def replayed_item_ids(body: dict[str, Any]) -> list[str]:
    """Output-item ids a request replays on input items of the given types (``store=False``: nothing to bind to)."""
    return [str(it.get("id")) for it in (body.get("input") or [])
            if isinstance(it, dict) and it.get("type") in REPLAYED_ID_TYPES and it.get("id")]


class FakeResponsesServer:
    def __init__(self, script: list[Step], *, model: str = FIXTURE_MODEL, strict_replay_ids: bool = False) -> None:
        """``strict_replay_ids``: answer HTTP 400 (without consuming a script step) when a request replays an output
        item ``id`` on a native call/function call, as the Codex backend does for ``store=False`` replays
        (installed ``agent/codex_responses_adapter.py:51-53, 489-501, 560-567`` strips them for that reason)."""
        self.script = list(script)
        self.model = model
        self.strict_replay_ids = strict_replay_ids
        self.strict_rejections: list[list[str]] = []
        self.requests: list[dict[str, Any]] = []
        self.raw_requests: list[bytes] = []
        self.unscripted = 0
        self.zstd_bodies = 0
        self.other_paths: list[str] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    # -- lifecycle -------------------------------------------------------------------------------
    def start(self) -> "FakeResponsesServer":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # no stderr noise, no request logging
                pass

            def do_POST(self) -> None:  # noqa: N802
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if (self.headers.get("Content-Encoding") or "").lower() == "zstd":
                    from compression import zstd       # Hermes zstd-compresses bodies for the official Codex URL
                    owner.zstd_bodies += 1
                    raw = zstd.decompress(raw)
                if not self.path.rstrip("/").endswith("/responses"):
                    owner.other_paths.append(self.path)  # e.g. model-metadata probes: not part of the script
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                owner._handle(self, raw)

            def do_GET(self) -> None:  # noqa: N802
                owner.other_paths.append(self.path)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> "FakeResponsesServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    # -- handling --------------------------------------------------------------------------------
    def _next_step(self, body: dict[str, Any]) -> Union[Reply, Fail]:
        with self._lock:
            if not self.script:
                self.unscripted += 1
                return Reply([text_message("fixture: script exhausted")])
            step = self.script.pop(0)
        return step(body) if callable(step) else step

    def _handle(self, handler: BaseHTTPRequestHandler, raw: bytes) -> None:
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {"_unparseable": True}
        with self._lock:
            self.raw_requests.append(raw)
            self.requests.append(body)
        ids = replayed_item_ids(body) if self.strict_replay_ids else []
        if ids:
            with self._lock:
                self.strict_rejections.append(ids)
            step: Union[Reply, Fail] = Fail(400, {
                "type": "invalid_request_error", "code": None, "param": "input",
                "message": f"Item with id '{ids[0]}' not found. Items are not persisted when `store` is set to false."})
        else:
            step = self._next_step(body)
        if isinstance(step, Fail):
            data = json.dumps({"error": step.error}).encode()
            handler.send_response(step.status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
            return
        response = {"id": step.response_id, "object": "response", "status": step.status,
                    "model": body.get("model") or self.model, "output": step.items,
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
        events: list[dict[str, Any]] = []
        for idx, item in enumerate(step.items):
            events.append({"type": "response.output_item.added", "output_index": idx, "item": item})
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
        events.append({"type": "response.completed", "response": response})
        data = _sse(events)
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
