"""`kept_count` on context.pack: the live rows kept in the caller's person's own scope that
the caller still reads, counted to 10,000, with the dashboard page that lists them; nothing
read for a pack that does not send the field, and nothing of the count's scope recorded
as the request's reads."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from server.auth import authz, namespace_labels, reach
from server.core import ch, grant_cache, label_scope, per_item_scope, pg, request_work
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
    the targets the caller reads (or whose grant is `unverified`), the sets the request's
    scope admits, with the shadows it could not read whole, and each shadow's live rows
    under the sets it is asked for."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        sets: Mapping[str, frozenset[int]],
        admitted: Mapping[str, tuple[int, ...]] | None = None,
        readable: Iterable[str] | None = None,
        unverified: Iterable[str] = (),
        capped: Iterable[str] = (),
        shadows_unread: bool = False,
        items_unchecked: bool = False,
        live: Mapping[str, int] | None = None,
        person: str = "ana",
    ) -> None:
        self.sets = dict(sets)
        self.admitted = dict(admitted if admitted is not None else {})
        self.readable = None if readable is None else set(readable)
        self.unverified = set(unverified)
        self.capped = frozenset(capped)
        self.shadows_unread = shadows_unread
        self.items_unchecked = items_unchecked
        self.live = dict(live or {})
        self.kept_sets: list[tuple[str, str]] = []
        self.scopes: list[tuple[str, tuple[str, ...]]] = []
        self.bound: list[per_item_scope.PerItemScope] = []
        self.memos: list[namespace_labels.ItemMemo] = []
        self.counted: list[tuple[dict[str, frozenset[int]], int]] = []
        monkeypatch.setattr(labels, "request_person", lambda: person)
        monkeypatch.setattr(namespace_labels, "kept_sets", self._kept_sets)
        monkeypatch.setattr(authz, "row_reach", self._row_reach)
        monkeypatch.setattr(label_scope, "scope", self._scope)
        monkeypatch.setattr(kept_rows, "count_live", self._count_live)
        monkeypatch.setattr(kept_count, "dashboard_origin", lambda: ORIGIN)

    async def _kept_sets(self, org: str, person: str) -> dict[str, frozenset[int]]:
        self.kept_sets.append((org, person))
        return self.sets

    async def _row_reach(self, org: str, namespace: str) -> bool | None:
        if namespace in self.unverified:
            return None
        return self.readable is None or namespace in self.readable

    async def _scope(self, org: str, targets: Any) -> label_scope.LabelScope:
        key = tuple(sorted(targets))
        self.scopes.append((org, key))
        self.bound.append(per_item_scope.current())
        self.memos.append(namespace_labels._memo())
        # The installed loader notes what it admits for the run's record of the reads.
        request_work.note_admitted(self.admitted, {})
        return label_scope.LabelScope(
            targets=key,
            shadows=self.admitted,
            capped=self.capped,
            shadows_unread=self.shadows_unread,
            items_unchecked=self.items_unchecked,
        )

    async def _count_live(self, org: str, sets: Mapping[str, Any], *, cap: int) -> dict[str, int]:
        asked = {shadow: frozenset(ids) for shadow, ids in sets.items() if ids}
        self.counted.append((asked, cap))
        out: dict[str, int] = {}
        for shadow in sorted(asked):
            if n := min(self.live.get(shadow, 0), cap - sum(out.values())):
                out[shadow] = n
        return out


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
    # one count over every shadow, of the sets the scope admits alone
    assert reads.counted == [
        ({"eng~derived": frozenset({3}), "ops~derived": frozenset({5})}, 10_000)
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

    assert out == KeptCount(count=10_000, capped=True, link=f"{ORIGIN}/memories")
    assert [cap for _, cap in reads.counted] == [10_000]


async def test_no_readable_target_counts_zero_without_a_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(monkeypatch, sets={"eng~derived": frozenset({3})}, readable=())

    assert await kept_count.kept_count(ORG) == KeptCount(link=f"{ORIGIN}/memories")
    assert (reads.scopes, reads.counted) == ([], [])


@pytest.mark.parametrize(
    "short",
    [
        {"unverified": ["ops"]},
        {"shadows_unread": True},
        {"capped": ["eng~derived"]},
        {"items_unchecked": True},
        {"sets": {"eng~derived": frozenset(range(1, label_scope.SHADOW_IDS_BOUND_MAX + 2))}},
    ],
    ids=[
        "grant-unverified",
        "sets-unread",
        "shadow-capped",
        "items-unchecked",
        "past-the-item-check",
    ],
)
async def test_a_count_that_would_be_short_raises(
    monkeypatch: pytest.MonkeyPatch, short: dict[str, Any]
) -> None:
    """A grant that could not be verified, label sets the scope could not read whole, a
    kept set whose items were not all checked, and more of the person's sets in one shadow
    than one item check takes: no count."""
    world: dict[str, Any] = {
        "sets": {"eng~derived": frozenset({3}), "ops~derived": frozenset({5})},
        "admitted": {"eng~derived": (3,), "ops~derived": (5,)},
        "live": {"eng~derived": 1, "ops~derived": 1},
    }
    reads = _Reads(monkeypatch, **(world | short))

    with pytest.raises(namespace_labels.LabelStateUnavailable):
        await kept_count.kept_count(ORG)
    assert reads.counted == []


async def test_a_capped_shadow_holding_none_of_the_sets_leaves_the_count_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3})},
        admitted={"eng~derived": (3,)},
        capped=["ops~derived"],
        live={"eng~derived": 1},
    )

    assert (await kept_count.kept_count(ORG)).count == 1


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


async def test_the_count_checks_items_in_a_memo_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request's other reads have spent every item row it may load: the count's scope
    loads and checks in a memo of its own, and leaves the request's as it was."""
    reads = _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3})},
        admitted={"eng~derived": (3,)},
        live={"eng~derived": 1},
    )
    principal = object()
    monkeypatch.setattr("server.auth.context.current_auth", lambda: principal)
    spent = namespace_labels.ItemMemo(loaded=label_scope.LABEL_ITEM_ROWS_LOADED_MAX)
    namespace_labels.items_memo.set((principal, spent))

    assert (await kept_count.kept_count(ORG)).count == 1

    [memo] = reads.memos
    assert memo is not spent and memo.loaded == 0
    assert namespace_labels._memo() is spent


def _pack(**kw: Any) -> ContextPackInput:
    return ContextPackInput(
        org=ORG, namespace="eng", agent="a", query="q", only_sections=["memories"], **kw
    )


async def _no_memories(st: Any) -> None:
    return None


async def test_a_pack_counts_kept_rows_only_when_it_sends_kept_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _Reads(
        monkeypatch,
        sets={"eng~derived": frozenset({3})},
        admitted={"eng~derived": (3,)},
        live={"eng~derived": 1},
    )

    async def memories_after_the_count(st: Any) -> None:
        # The pack waits for the count only while a section runs.
        for _ in range(100):
            if reads.counted:
                return
            await asyncio.sleep(0)

    monkeypatch.setattr(context_pack, "_pack_memories", memories_after_the_count)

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


async def test_a_count_still_running_when_the_sections_are_done_leaves_no_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pack waits for the count only while its sections run, as for advice: a slow
    count delays nothing, answers no `kept` and is no cut."""
    monkeypatch.setattr(context_pack, "_pack_memories", _no_memories)
    started = asyncio.Event()

    async def slow(org: str) -> KeptCount:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("never answered")

    monkeypatch.setattr(context_pack, "kept_count", slow)

    out = await asyncio.wait_for(handle_context_pack(_pack(kept_count=True)), timeout=5)

    assert started.is_set()
    assert out.kept is None
    assert (out.partial, out.partial_reason) == (False, "")


async def test_the_kept_sets_are_read_once_per_mark_and_refused_past_one_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A person's kept sets are kept until a new label set drops them in this process or
    moves the org's mark; more of them than one read loads is no answer, as a count of
    part of them would be short."""
    found = [{"namespace": "eng~derived", "label_set_id": 3}]
    reads: list[dict[str, Any]] = []

    class _Client:
        async def query_all(
            self, sql: str, params: dict[str, Any], *, settings: Any = None
        ) -> list[dict[str, Any]]:
            # read as a shadow's sets are: a set a write just added is found
            assert ch.sequential_reads_active() and settings == ch.decision_settings()
            reads.append(params)
            return found

    monkeypatch.setattr(ch, "get_client", _Client)
    monkeypatch.setattr(pg, "enabled", lambda: False)
    monkeypatch.setattr(namespace_labels, "SETS_READ_MAX", 2)

    for _ in range(2):
        assert await namespace_labels.kept_sets(ORG, "ana") == {"eng~derived": frozenset({3})}
    assert [r["cap"] for r in reads] == [3]
    # A write in this process that adds a label set drops them at once.
    namespace_labels.drop_shadow_sets(ORG, "ops~derived")
    found = [
        {"namespace": "eng~derived", "label_set_id": 3},
        {"namespace": "ops~derived", "label_set_id": 4},
    ]
    assert await namespace_labels.kept_sets(ORG, "ana") == {
        "eng~derived": frozenset({3}),
        "ops~derived": frozenset({4}),
    }
    assert len(reads) == 2

    monkeypatch.setattr(grant_cache, "mark", lambda org, kind: 1)
    found = [{"namespace": "eng~derived", "label_set_id": i} for i in (3, 4, 5)]
    with pytest.raises(namespace_labels.LabelStateUnavailable):
        await namespace_labels.kept_sets(ORG, "ana")
    assert len(reads) == 3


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
    shadow or org do not, every shadow is counted in one statement, and the count stops at
    its cap in all."""
    kept = KeptCH(tmp_path, ddl("memory"))
    monkeypatch.setattr(ch, "get_client", lambda: kept)
    monkeypatch.setattr(pg, "enabled", lambda: False)

    async def put(
        org: str, ns: str, key: str, label: int, version: int, gone: bool = False
    ) -> None:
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

    sets = {"eng~derived": {3, 4}, "ops~derived": {3}}
    assert await kept_rows.count_live(ORG, sets, cap=100) == {"eng~derived": 2, "ops~derived": 1}
    # a set is counted only in its own shadow
    assert await kept_rows.count_live(ORG, {"eng~derived": {4}, "ops~derived": {9}}, cap=100) == {
        "eng~derived": 1
    }
    counted = await kept_rows.count_live(ORG, sets, cap=2)
    assert sum(counted.values()) == 2
    assert await kept_rows.count_live(ORG, {"eng~derived": set()}, cap=100) == {}
