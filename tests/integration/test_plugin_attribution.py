"""A coding plugin's write held while what labels it cannot be read, played by the plugin's
own flusher (`integrations/claude-code-plugin/hooks/loom-flush.mjs`) against this process's
server over HTTP (`per_item_writes`), through a loopback port that hands each request to it.

x read the copy `P`, whose list leaves out r, a reader of `eng`. While the item set of x's
write cannot be stored, the server answers the flusher's `memory.set` 503
`derivation_pending` and stores nothing: the flusher keeps the write whole in its durable
state. Once the set can be stored, the next flusher sends it again unchanged and it lands as
any write drawn from that read does: kept in x's own scope.

Runs against this process's ClickHouse (LOOM_CH_*), with node on PATH.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from server.memory.store import label_item_sets
from tests.integration.per_item_writes import (  # noqa: F401 — fixture reuse
    AGENT,
    ENG,
    SHADOW,
    Writes,
    kept_entries,
    labelled_reads,
    per_item,
    served,
    writes,
)

pytestmark = pytest.mark.asyncio

ROOT = Path(__file__).resolve().parents[2]
FLUSHER = ROOT / "integrations/claude-code-plugin/hooks/loom-flush.mjs"
TEXT = "The list price rises four percent next quarter."
# The request headers the in-process client sets itself.
_OWN_HEADERS = {b"host", b"content-length", b"transfer-encoding"}


@contextlib.asynccontextmanager
async def _forwarding(http: httpx.AsyncClient) -> AsyncIterator[str]:
    """The base URL of a loopback port that hands each request to `http`, the in-process
    server's client, for a client that is another process."""

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        body, more = b"", True
        while more:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        headers = [(k, v) for k, v in scope["headers"] if k.lower() not in _OWN_HEADERS]
        query = scope["query_string"].decode()
        url = scope["path"] + (f"?{query}" if query else "")
        r = await http.request(scope["method"], url, content=body, headers=headers)
        kind = r.headers.get("content-type", "application/json").encode()
        await send(
            {
                "type": "http.response.start",
                "status": r.status_code,
                "headers": [(b"content-type", kind)],
            }
        )
        await send({"type": "http.response.body", "body": r.content})

    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="warning"))
    with socket.create_server(("127.0.0.1", 0)) as bound:
        serving = asyncio.create_task(server.serve(sockets=[bound]))
        try:
            async with asyncio.timeout(10):
                while not server.started:  # noqa: ASYNC110 — uvicorn sets a flag
                    await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{bound.getsockname()[1]}"
        finally:
            server.should_exit = True
            await serving


def _private(path: Path, value: Any) -> None:
    """Write `value` as JSON to `path`, readable by its owner alone, as the plugin's state
    files are."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f)


async def _flush(home: Path, url: str, token: str, job: dict[str, Any]) -> None:
    """One flusher run of `job`, in `home`, against `url` with `token`."""
    path = home / "loom-flush-1700000000000-1.json"
    _private(path, job)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "TMPDIR": str(home),
        "LOOM_BASE_URL": url,
        "LOOM_API_KEY": token,
        "LOOM_MODE": "memory",
    }
    proc = await asyncio.create_subprocess_exec(
        "node", str(FLUSHER), str(path), env=env, cwd=home, stdin=asyncio.subprocess.DEVNULL
    )
    async with asyncio.timeout(60):
        await proc.wait()


def _held(home: Path) -> list[Path]:
    return sorted((home / ".loom" / "state" / "held").glob("*.json"))


async def test_a_write_held_for_an_unreadable_record_is_sent_again_and_lands_kept(
    writes: Writes,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    if not shutil.which("node"):
        pytest.skip("the flusher needs node on PATH")
    w = writes.w
    await writes.read(w.item_p)
    stored = label_item_sets.insert_set
    holding = True

    async def insert_set(*args: Any, **kwargs: Any) -> Any:
        if holding:
            raise RuntimeError("the item sets cannot be written")
        return await stored(*args, **kwargs)

    monkeypatch.setattr(label_item_sets, "insert_set", insert_set)
    body = {
        "org": w.org,
        "namespace": ENG,
        "agent": AGENT,
        "memory_key": "held-note",
        "value": TEXT,
    }
    token = w.tokens["xw"]

    async with _forwarding(w.http) as url:
        await _flush(tmp_path, url, token, {"posts": [{"op": "memory.set", "body": body}]})
        [held] = _held(tmp_path)
        entry = json.loads(held.read_text())
        assert (entry["op"], entry["attempts"]) == ("memory.set", 0), entry
        assert {k: entry["body"][k] for k in body} == body, entry
        assert token not in held.read_text(), "the token is kept as a fingerprint"
        assert await writes.heads("held-note") == []

        # The record reads again, and the write is due: the next flusher sends it unchanged.
        holding = False
        _private(held, {**entry, "next_ms": 0})
        await _flush(tmp_path, url, token, {"held": True})

    assert _held(tmp_path) == []
    (head,) = await writes.heads("held-note")
    assert (head["namespace"], head["user_id"], head["value"]) == (SHADOW, "x", TEXT), head
    assert kept_entries(head["entries"]) == ["user:x#kept"], head
