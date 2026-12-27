"""`kept_count` on context.pack: the live rows kept in the caller's person's own scope that
the caller still reads, counted to 10,000, with the dashboard page that lists them; nothing
read for a pack that does not send the field, and nothing of the count's scope recorded
as the request's reads."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from server.auth import authz, namespace_labels, reach
from server.core import ch, label_scope, per_item_scope, pg, request_work
from server.core.per_item_scope import Items, PerItemScope, Rows
from server.memory.api.models_context import ContextPackInput, KeptCount
from server.memory.app import context_pack, kept_count, labels
from server.memory.app.context_pack import handle_context_pack
from server.memory.store import kept_rows
from tests.unit.clickhouse_local import CLICKHOUSE, KeptCH, ddl

ORG = "acme"
ORIGIN = "https://loom.example.com"


class _Reads:
    """The reads one count makes, faked: the label sets holding the person's kept entry,
    the targets the caller reads, the sets the request's scope admits and each shadow's
    live rows under the sets it is asked for."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        sets: Mapping[str, frozenset[int]],
        admitted: Mapping[str, tuple[int, ...]] | None = None,
        readable: Iterable[str] | None = None,
        live: Mapping[str, int] | None = None,
        person: str = "ana",
    ) -> None:
        self.sets = dict(sets)
        self.admitted = dict(admitted if admitted is not None else {})
        self.readable = None if readable is None else set(readable)
        self.live = dict(live or {})
        self.kept_sets: list[tuple[str, str]] = []
        self.scopes: list[tuple[str, tuple[str, ...]]] = []
        self.bound: list[per_item_scope.PerItemScope] = []
        self.counted: list[tuple[str, frozenset[int], int]] = []
        monkeypatch.setattr(labels, "request_person", lambda: person)
        monkeypatch.setattr(namespace_labels, "kept_sets", self._kept_sets)
        monkeypatch.setattr(authz, "readable_among", self._readable_among)
        monkeypatch.setattr(label_scope, "scope", self._scope)
        monkeypatch.setattr(kept_rows, "count_live", self._count_live)
        monkeypatch.setattr(kept_count, "dashboard_origin", lambda: ORIGIN)

    async def _kept_sets(self, org: str, person: str) -> dict[str, frozenset[int]]:
        self.kept_sets.append((org, person))
        return self.sets

    async def _readable_among(self, org: str, namespaces: Any, *, unverified: str) -> list[str]:
        names = sorted(set(namespaces))
        return [n for n in names if self.readable is None or n in self.readable]

    async def _scope(self, org: str, targets: Any) -> label_scope.LabelScope:
        key = tuple(sorted(targets))
        self.scopes.append((org, key))
        self.bound.append(per_item_scope.current())
        # The installed loader notes what it admits for the run's record of the reads.
        request_work.note_admitted(self.admitted, {})
        return label_scope.LabelScope(targets=key, shadows=self.admitted)

    async def _count_live(self, org: str, shadow: str, sets: Any, *, cap: int) -> int:
        self.counted.append((shadow, frozenset(sets), cap))
        return min(self.live.get(shadow, 0), cap)


async def test_a_person_with_no_kept_rows_counts_zero_and_reads_no_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(monkeypatch, sets={})

    assert await kept_count.kept_count(ORG) == KeptCount(link=f"{ORIGIN}/memories")
    assert reads.kept_sets == [(ORG, "ana")]
    assert (reads.scopes, reads.counted) == ([], [])


async def test_only_the_sets_the_scope_admits_in_targets_the_caller_reads_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(
        monkeypatch,
        sets={
            "eng~derived": frozenset({3, 4}),
            "ops~derived": frozenset({5}),
            "fin~derived": frozenset({6}),
        },
        # an item's list no longer admits ana in set 4, and the scope reads fin not at all
        admitted={"eng~derived": (1, 3), "ops~derived": (5,)},
        readable={"eng", "ops"},
        live={"eng~derived": 2, "ops~derived": 0},
    )

    out = await kept_count.kept_count(ORG)

    assert out == KeptCount(count=2, capped=False, link=f"{ORIGIN}/memories?namespace=eng")
    assert reads.scopes == [(ORG, ("eng", "ops"))]
    assert reads.counted == [
        ("eng~derived", frozenset({3}), 10_000),
        ("ops~derived", frozenset({5}), 9_998),
    ]


async def test_rows_in_several_namespaces_link_the_memories_page_of_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3}), "ops~derived": frozenset({5})},
        admitted={"eng~derived": (3,), "ops~derived": (5,)},
        live={"eng~derived": 1, "ops~derived": 4},
    )

    assert await kept_count.kept_count(ORG) == KeptCount(count=5, link=f"{ORIGIN}/memories")


async def test_the_count_stops_at_ten_thousand_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(
        monkeypatch,
        sets={s: frozenset({1}) for s in ("a~derived", "b~derived", "c~derived")},
        admitted={s: (1,) for s in ("a~derived", "b~derived", "c~derived")},
        live={"a~derived": 9_000, "b~derived": 5_000, "c~derived": 7},
    )

    out = await kept_count.kept_count(ORG)

    assert (out.count, out.capped) == (10_000, True)
    # the second shadow is counted to what is left of the cap, and the third not at all
    assert [(shadow, cap) for shadow, _, cap in reads.counted] == [
        ("a~derived", 10_000),
        ("b~derived", 1_000),
    ]


@pytest.mark.parametrize("narrowed", [False, True])
async def test_no_person_or_an_audience_counts_none(
    monkeypatch: pytest.MonkeyPatch, narrowed: bool
) -> None:
    reads = _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3})},
        admitted={"eng~derived": (3,)},
        live={"eng~derived": 1},
        person="ana" if narrowed else "",
    )
    monkeypatch.setattr(reach, "narrowed", lambda: narrowed)

    assert await kept_count.kept_count(ORG) == KeptCount(link=f"{ORIGIN}/memories")
    assert (reads.kept_sets, reads.counted) == ([], [])


async def test_the_count_checks_each_kept_set_as_a_read_and_records_none_of_it_as_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3, 4})},
        admitted={"eng~derived": (3, 4)},
        live={"eng~derived": 2},
    )

    # context.pack recalls: with no `include_per_item` sent it serves no item and counts.
    recall = PerItemScope(Items.NONE, Rows.NONE, clamp=frozenset({"c"}), counts=True)
    with per_item_scope.bound(recall), request_work.collect_served() as served:
        out = await kept_count.kept_count(ORG)
        assert per_item_scope.current() is recall

    assert out.count == 2
    assert served.admitted == {}, "a count serves no row: the run's record takes none"
    [scope] = reads.bound
    assert (scope.items, scope.clamp, scope.counts, scope.checks_rows) == (
        Items.ADMITTED,
        frozenset(),
        False,
        True,
    )
    assert scope.checked_sets == frozenset({("eng~derived", 3), ("eng~derived", 4)})


def _pack(**kw: Any) -> ContextPackInput:
    return ContextPackInput(
        org=ORG, namespace="eng", agent="a", query="q", only_sections=["memories"], **kw
    )


async def _no_memories(st: Any) -> None:
    return None


async def test_a_pack_counts_kept_rows_only_when_it_sends_kept_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(context_pack, "_pack_memories", _no_memories)
    reads = _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3})},
        admitted={"eng~derived": (3,)},
        live={"eng~derived": 1},
    )

    plain = await handle_context_pack(_pack())
    assert plain.kept is None
    assert (reads.kept_sets, reads.counted) == ([], [])

    out = await handle_context_pack(_pack(kept_count=True))
    assert out.kept == KeptCount(count=1, link=f"{ORIGIN}/memories?namespace=eng")
    assert "kept" not in out.sections and out.partial is False


async def test_a_count_that_fails_leaves_the_pack_whole_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(context_pack, "_pack_memories", _no_memories)

    async def fail(org: str) -> KeptCount:
        raise RuntimeError("the label sets cannot be read")

    monkeypatch.setattr(context_pack, "kept_count", fail)

    out = await handle_context_pack(_pack(kept_count=True))

    assert out.kept is None
    assert (out.partial, out.partial_reason) == (False, "")


# --- the statements on clickhouse-local ------------------------------------------------


@pytest.mark.skipif(CLICKHOUSE is None, reason="clickhouse binary not installed")
async def test_the_kept_sets_of_a_person_are_found_in_every_shadow_of_the_org(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live label set of any shadow whose entries hold the person's kept entry is found,
    its id read as the unsigned id; a removed one, another person's and another org's are
    not."""
    kept = KeptCH(tmp_path, ddl("label_sets"))
    monkeypatch.setattr(ch, "get_client", lambda: kept)
    monkeypatch.setattr(pg, "enabled", lambda: False)
    big = 2**63 + 5
    mine = label_scope.kept_entry("Ana")

    async def put(org: str, ns: str, label: int, entries: list[str], removed: int = 0) -> None:
        row = {"org": org, "namespace": ns, "label_set_id": label, "input_namespaces": entries}
        await kept.insert("loom.label_sets", [row | {"removed": removed, "item_set_id": 7}])

    await put(ORG, "eng~derived", 41, ["eng", mine])
    await put(ORG, "ops~derived", big, [mine])
    await put(ORG, "ops~derived", 43, [mine], removed=1)
    await put(ORG, "ops~derived", 44, [label_scope.kept_entry("bo")])
    await put("globex", "eng~derived", 45, [mine])

    assert await namespace_labels.kept_sets(ORG, "ana") == {
        "eng~derived": frozenset({41}),
        "ops~derived": frozenset({big}),
    }
    assert await namespace_labels.kept_sets(ORG, "cy") == {}


@pytest.mark.skipif(CLICKHOUSE is None, reason="clickhouse binary not installed")
async def test_a_shadows_live_rows_under_the_sets_are_counted_to_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the latest version of a row counts, a tombstoned one and a row of another set,
    shadow or org do not, and the count stops at its cap."""
    kept = KeptCH(tmp_path, ddl("memory"))
    monkeypatch.setattr(ch, "get_client", lambda: kept)
    monkeypatch.setattr(pg, "enabled", lambda: False)

    async def put(org: str, ns: str, key: str, label: int, version: int, gone: bool = False):
        row: dict[str, Any] = {
            "org": org,
            "namespace": ns,
            "agent": "a",
            "memory_key": key,
            "value": "v",
            "label_set_id": label,
            "version": version,
        }
        if gone:
            row["tombstoned_at"] = "2026-01-02 00:00:00"
        await kept.insert("loom.memory", [row])

    await put(ORG, "eng~derived", "k1", 3, 1)
    await put(ORG, "eng~derived", "k1", 3, 2)
    await put(ORG, "eng~derived", "k2", 4, 1)
    await put(ORG, "eng~derived", "k3", 3, 1)
    await put(ORG, "eng~derived", "k3", 3, 2, gone=True)
    await put(ORG, "eng~derived", "k4", 9, 1)
    await put(ORG, "ops~derived", "k5", 3, 1)
    await put("globex", "eng~derived", "k6", 3, 1)

    assert await kept_rows.count_live(ORG, "eng~derived", {3, 4}, cap=100) == 2
    assert await kept_rows.count_live(ORG, "eng~derived", {3, 4}, cap=1) == 1
    assert await kept_rows.count_live(ORG, "eng~derived", set(), cap=100) == 0
