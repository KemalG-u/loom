"""`kept_count` on context.pack, in this process over HTTP (`per_item_writes`): x read the
copy `P`, whose list names x and l, and wrote into `eng`, which r reads too, so the write is
kept in x's own scope.

A pack that sends `kept_count` answers `kept`, the live rows kept in its person's own scope
that it still reads, with the dashboard's Memories page in the namespace that holds them;
one that does not send it answers none. l, whom `P`'s list names, counts none of x's kept
rows, and a kept row x deletes is counted no more.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.integration.per_item_writes import (  # noqa: F401 — fixture reuse
    AGENT,
    ENG,
    Writes,
    labelled_reads,
    per_item,
    served,
    writes,
)

pytestmark = pytest.mark.asyncio

TEXT = "The list price rises four percent next quarter."


async def _kept(writes: Writes, who: str, **fields: Any) -> Any:  # noqa: F811
    body = {"namespace": ENG, "agent": AGENT, "query": "list price", **fields}
    return (await writes.w.ok(who, "context.pack", body)).get("kept")


async def test_a_pack_counts_the_rows_kept_in_its_persons_own_scope(
    writes: Writes,  # noqa: F811
) -> None:
    w = writes.w
    before = await _kept(writes, "xw", kept_count=True)
    assert before is not None and before["capped"] is False, before
    await writes.read(w.item_p)
    out = await writes.ok("kept-note", TEXT)
    assert out["withheld"]["kept_in"] == {"namespace": ENG, "user_id": "x"}, out

    counted = await _kept(writes, "xw", kept_count=True)
    assert counted["count"] == before["count"] + 1, counted
    assert counted["link"].endswith(f"/memories?namespace={ENG}"), counted
    # Asked for nothing, the pack counts nothing.
    assert await _kept(writes, "xw") is None
    # l reads the copy, but the row is kept for x alone.
    assert (await _kept(writes, "l", kept_count=True))["count"] == 0

    key = {"namespace": ENG, "agent": AGENT, "user_id": "x", "memory_key": "kept-note"}
    assert (await w.ok("xw", "memory.delete", key))["tombstoned"]
    assert (await _kept(writes, "xw", kept_count=True))["count"] == before["count"]
