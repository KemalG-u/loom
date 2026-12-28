"""The lexical leg's plan from a scope's term statistics
(server/knowledge/domain/content_postings.py, server/knowledge/app/content_bm25.py) and the
refresh that copies content shards' term counts to the cell's rollup
(server/knowledge/app/content_term_stats.py), with no ClickHouse: fake shard and cell
clients that answer the modules' statements from rows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from server.core import ch, content_directory, content_placement, org_registry, ttl_cache
from server.knowledge.app import content_bm25, content_term_stats
from server.knowledge.domain import content_postings as postings
from server.knowledge.domain.content_postings import (
    CORPUS_TERM,
    LEVELS,
    ScopeStats,
    TermRead,
    TermStats,
)
from server.knowledge.store import content_postings as postings_store
from server.knowledge.store import content_term_stats as store
from server.workers import pass_context
from tests.unit.clock_fake import ManualClock

_KEYS = 1 << 64


def _crossings(levels: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """`TermStats.crossings` of postings at `levels`, as `STATS_SQL` keeps them: each level,
    best first, where the running count reaches a power of two, and the last."""
    held = sorted(Counter(levels).items())
    out: list[tuple[int, int, int]] = []
    running = 0
    for i, (lv, n) in enumerate(held):
        if (running + n).bit_length() > running.bit_length() or i == len(held) - 1:
            out.append((lv, running, n))
        running += n
    return tuple(out)


# -- the plan -----------------------------------------------------------------------------


def _skewed_split(total: int, seed: int) -> tuple[list[TermStats], np.ndarray, np.ndarray]:
    """One term's postings over 32 slices of skewed sizes whose chunk lengths differ, so
    their levels do: the largest slices hold the lightest postings. Each slice's counts,
    and every posting's level and key."""
    rng = np.random.default_rng(seed)
    weights = 1.2 ** np.arange(32)
    sizes = rng.multinomial(total, weights / weights.sum())
    stats: list[TermStats] = []
    levels: list[np.ndarray] = []
    keys: list[np.ndarray] = []
    for i, n in enumerate(sizes):
        if not n:
            continue
        centre = 80 + 25 * (31 - i)
        lv = np.clip(np.round(rng.gamma(2.0, centre / 2.0, n)), 0, LEVELS - 1).astype(np.int64)
        levels.append(lv)
        keys.append(rng.integers(0, _KEYS, n, dtype=np.uint64))
        stats.append(TermStats(int(n), _crossings(lv.tolist())))
    return stats, np.concatenate(levels), np.concatenate(keys)


def _taken(read: TermRead, levels: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Which postings every shard's read of `read` takes."""
    if read.level is None:
        return np.ones(len(levels), dtype=bool)
    at = levels == read.level
    if read.key is not None:
        at &= keys < np.uint64(read.key)
    return (levels < read.level) | at


@pytest.mark.parametrize("budget", [64, 1024])
@pytest.mark.parametrize("times", [2.5, 16, 300])
@pytest.mark.parametrize("seed", [1, 2])
def test_merged_crossings_read_about_twice_the_budget_and_every_one_of_the_scopes_best(
    budget: int, times: float, seed: int
) -> None:
    stats, levels, keys = _skewed_split(int(times * budget), seed)
    scope = postings.merged(stats)
    assert scope is not None and scope.chunks == len(levels)
    read = postings.term_read(7, scope, 2 * budget)
    assert read is not None and read.level is not None
    taken = _taken(read, levels, keys)
    assert 1.5 * budget <= taken.sum() <= 2.5 * budget
    # The scope's best by level, ties by posting key: every one is read.
    best = np.lexsort((keys, levels))[:budget]
    assert taken[best].all()


def test_a_term_within_the_target_is_read_whole_and_one_with_no_postings_not_at_all() -> None:
    stats, levels, _ = _skewed_split(100, 3)
    scope = postings.merged(stats)
    assert scope is not None
    assert postings.term_read(7, scope, 100) == TermRead(7, None, None)
    assert postings.term_read(7, TermStats(0, ()), 10) is None
    # The target ends where τ ends: the whole level, no key.
    stats_ = TermStats(3, ((0, 0, 4), (5, 4, 2), (9, 6, 10)))
    assert postings.term_read(7, stats_, 6) == TermRead(7, 5, None)
    # Half of τ's postings: half the keys.
    assert postings.term_read(7, stats_, 5) == TermRead(7, 5, 1 << 63)


def test_the_estimate_is_exact_at_each_kept_level_and_the_dense_curve_is_the_same() -> None:
    rng = np.random.default_rng(5)
    for _ in range(50):
        lv = rng.integers(0, LEVELS, int(rng.integers(1, 5000))).tolist()
        crossings = _crossings(lv)
        counts = np.cumsum(np.bincount(lv, minlength=LEVELS))
        for level, before, n in crossings:
            assert postings.through(crossings, level) == before + n == counts[level]
            assert postings.through(crossings, level - 1) == before
            assert before == (counts[level - 1] if level else 0)
        dense = postings._dense(crossings)
        assert dense == pytest.approx([postings.through(crossings, x) for x in range(LEVELS)])
        # Between two kept levels the counts differ by less than twice, so is the estimate.
        assert (dense <= counts * 2).all() and (dense * 2 >= counts).all()


def test_merging_sums_the_slices_and_keeps_one_slice_as_it_is() -> None:
    one = TermStats(4, ((3, 0, 2), (9, 2, 5)))
    assert postings.merged([one]) == one
    assert postings.merged([]) is None
    # A slice whose postings all ended, or whose count is a delta not yet corrected, adds
    # no chunk and no level.
    assert postings.merged([one, TermStats(-2, ())]) == one
    two = postings.merged([one, one])
    assert two is not None and two.chunks == 8
    assert postings.through(two.crossings, 3) == pytest.approx(4)
    assert postings.through(two.crossings, 9) == pytest.approx(14)
    assert postings.through(two.crossings, LEVELS - 1) == pytest.approx(14)


def test_a_term_above_the_cap_draws_no_candidates_and_still_counts_in_the_idfs() -> None:
    common, rare = postings.term_id("common"), postings.term_id("rare")
    scope = ScopeStats(
        1000,
        200_000,
        {
            common: TermStats(101, ((0, 0, 50_000),)),
            rare: TermStats(100, ((0, 0, 50_000),)),
        },
    )
    plan = postings.plan(
        scope, [common, rare, rare], 1.0, budget=100, margin=2.0, cap=0.1, widen_max=10.0
    )
    assert [r.term for r in plan.reads] == [rare]
    assert set(plan.summed.idfs) == {common, rare}
    assert plan.summed.n == 1000 and plan.summed.avgdl == 200.0
    (read,) = plan.reads
    assert read.level == 0 and read.key == int(200 / 50_000 * _KEYS)


def test_a_reader_of_a_share_widens_its_read_up_to_the_most() -> None:
    def widen(share: float | None) -> float:
        return postings.widening(share, most=10.0)

    assert [widen(s) for s in (1.0, 0.5, 0.25, 0.1, 0.05, 0.0, None)] == pytest.approx(
        [1.0, 2.0, 4.0, 10.0, 10.0, 10.0, 10.0]
    )
    t = postings.term_id("alpha")
    scope = ScopeStats(100, 1000, {t: TermStats(5, ((0, 0, 1 << 40),))})

    def key(share: float) -> int:
        (r,) = postings.plan(
            scope, [t], share, budget=1000, margin=2.0, cap=1.0, widen_max=10.0
        ).reads
        assert r.key is not None
        return r.key

    assert key(0.25) / key(1.0) == pytest.approx(4.0, rel=1e-6)
    assert key(0.01) / key(1.0) == pytest.approx(10.0, rel=1e-6)


def test_the_leg_reads_each_term_whole_to_a_level_or_to_a_key_and_only_readable_groups() -> None:
    reads = [TermRead(7, 3, 1 << 63), TermRead(8, 1015, None), TermRead(9, None, None)]
    readable = postings_store.readable_groups({1: [0, 4], 2: [1]})
    sql, params = postings_store.leg_sql(
        5, [1, 2], reads, {7: 1.5, 8: 0.5, 9: 2.0, 10: 0.1}, 200.0, readable, 200
    )
    assert "ns_id IN {ns_ids:Array(UInt64)}" in sql
    assert (
        "(term = {t0:UInt64} AND (level < {l0:UInt16} OR (level = {l0:UInt16} "
        "AND doc_key8 < {k0:UInt64})))"
    ) in sql
    assert "(term = {t1:UInt64} AND level <= {l1:UInt16})" in sql
    assert "(term = {t2:UInt64})" in sql
    assert (params["l0"], params["k0"], params["l1"]) == (3, 1 << 63, 1015)
    assert "k1" not in params and "l2" not in params
    assert params["ns_ids"] == [1, 2] and params["terms"] == [7, 8, 9, 10]
    assert (params["rn0"], params["rg0"], params["rn1"], params["rg1"]) == (1, [0, 4], 2, [1])
    assert "(0)" in postings_store.leg_sql(5, [1], [], {}, 0.0, readable, 10)[0]


def test_the_plan_reads_its_settings_when_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    t = postings.term_id("alpha")
    scope = ScopeStats(100, 1000, {t: TermStats(5, ((0, 0, 1 << 40),))})
    s = content_bm25.settings
    monkeypatch.setattr(s, "knowledge_content_lexical_postings_per_term", 1000)
    monkeypatch.setattr(s, "knowledge_content_lexical_read_margin", 2.0)
    monkeypatch.setattr(s, "knowledge_content_lexical_df_share_cap", 0.1)
    monkeypatch.setattr(s, "knowledge_content_lexical_widen_max", 10.0)

    def key(share: float) -> int:
        (r,) = content_bm25.lexical_plan(scope, [t], share).reads
        assert r.key is not None
        return r.key

    full = key(1.0)
    assert full == int(2000 / (1 << 40) * _KEYS)
    monkeypatch.setattr(s, "knowledge_content_lexical_widen_max", 2.0)
    assert key(0.1) / full == pytest.approx(2.0, rel=1e-6)
    monkeypatch.setattr(s, "knowledge_content_lexical_read_margin", 1.0)
    assert key(1.0) / full == pytest.approx(0.5, rel=1e-6)
    monkeypatch.setattr(s, "knowledge_content_lexical_df_share_cap", 0.01)
    assert content_bm25.lexical_plan(scope, [t], 1.0).reads == ()
    monkeypatch.setattr(s, "knowledge_content_lexical_candidates", 50)
    plan = content_bm25.lexical_plan(scope, [t], 1.0)
    _, params = content_bm25.leg_statement(9, [1], plan, postings_store.readable_groups({1: [0]}))
    assert params["keep"] == 50


def test_a_scopes_slices_are_each_namespace_on_each_of_its_shards() -> None:
    entries: Any = [
        SimpleNamespace(ns_id=4, shard_ids=lambda: (2, 1)),
        SimpleNamespace(ns_id=3, shard_ids=lambda: (1,)),
    ]
    assert content_bm25.slices(entries) == [(3, 1), (4, 1), (4, 2)]


# -- the refresh --------------------------------------------------------------------------


class Shard:
    """A content shard: its `term_df` rows, its `term_changes` by hour and its `placement`
    rows, answering the refresh's statements."""

    def __init__(self) -> None:
        # (org_id, ns_id, term, level, chunks, postings)
        self.term_df: list[tuple[int, int, int, int, int, int]] = []
        # partition -> {(org_id, ns_id, term)}; every hour here has settled
        self.changes: dict[str, set[tuple[int, int, int]]] = {}
        self.placement: dict[tuple[int, int], content_placement.Placed] = {}
        self.reads: list[str] = []
        self.dropped: list[str] = []
        self.fail_drop = False

    def place(self, org: str, org_id: int, ns_id: int, state: str = "active") -> None:
        self.placement[org_id, ns_id] = content_placement.Placed(
            org_id, ns_id, 1, state, 0, org, f"ns{ns_id}"
        )

    def count(self, hour: str, org_id: int, ns_id: int, rows: dict[tuple[int, int], int]) -> None:
        """A writer's delta: (term, level) -> chunks, a posting each, and its corpus row."""
        for (term, level), n in rows.items():
            self.term_df.append((org_id, ns_id, term, level, n, n))
            self.changes.setdefault(hour, set()).add((org_id, ns_id, term))
        self.term_df.append((org_id, ns_id, CORPUS_TERM, 0, sum(rows.values()), 0))
        self.changes[hour].add((org_id, ns_id, CORPUS_TERM))

    def _stats(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for ns in p["ns_ids"]:
            for term in p["terms"]:
                rows = [
                    r for r in self.term_df if r[:3] == (p["org_id"], ns, term)
                ]  # summed by level, as `STATS_SQL`
                if not rows:
                    continue
                by_level: Counter[int] = Counter()
                for r in rows:
                    by_level[r[3]] += r[5]
                levels = [lv for lv, n in by_level.items() for _ in range(max(n, 0))]
                out.append(
                    {
                        "ns_id": ns,
                        "term": term,
                        "chunks": sum(r[4] for r in rows),
                        "postings": sum(r[5] for r in rows),
                        "crossings": list(_crossings(levels)) if levels else [],
                    }
                )
        return out

    async def query_all(self, sql: str, params: dict[str, Any] | None = None) -> list[Any]:
        p = params or {}
        if sql == store._HOURS:
            self.reads.append("hours")
            return [{"partition": h, "start": h} for h in sorted(self.changes)]
        if sql == store._NAMESPACES:
            return [
                {"org_id": o, "ns_id": n}
                for o, n in sorted({(o, n) for o, n, _ in self.changes[p["partition"]]})
            ]
        if sql == store._TERMS:
            found = sorted(
                t
                for o, n, t in self.changes[p["partition"]]
                if (o, n) == (p["org_id"], p["ns_id"]) and t > p["after"]
            )
            return [{"term": t} for t in found[: p["page"]]]
        if sql == postings_store.STATS_SQL:
            self.reads.append("term_df")
            return self._stats(p)
        if sql == content_placement._ROWS:
            return [
                row.as_row()
                for (o, n), row in self.placement.items()
                if o == p["org_id"] and n in p["ns_ids"]
            ]
        raise AssertionError(sql)

    async def execute(self, sql: str, params: dict[str, Any] | None = None) -> None:
        assert sql == store._DROP and params
        if self.fail_drop:
            raise RuntimeError("the shard went away")
        self.changes.pop(params["partition"])
        self.dropped.append(params["partition"])


class Cell:
    """The cell's `loom.content_term_stats`: the latest row of each key, in write order."""

    def __init__(self) -> None:
        self.rows: dict[tuple[int, int, int, int], dict[str, Any]] = {}
        self.written: list[tuple[int, int]] = []
        self.reads = 0
        self.clock = 1_000

    async def insert(self, table: str, rows: list[dict[str, Any]], *a: Any, **k: Any) -> None:
        assert table == store.TABLE
        for r in rows:
            self.clock += 1
            self.rows[r["org_id"], r["term"], r["ns_id"], r["shard"]] = {
                **r,
                "refreshed": self.clock,
            }
            self.written.append((r["ns_id"], r["term"]))

    async def query_all(self, sql: str, params: dict[str, Any], **kwargs: Any) -> list[Any]:
        assert sql == store._SCOPE
        self.reads += 1
        data = kwargs["external_data"].files[0].data.decode()
        slices = {tuple(int(x) for x in line.split("\t")) for line in data.splitlines()}
        return [
            {**r, "refreshed_ms": r["refreshed"]}
            for (org_id, term, ns_id, shard), r in self.rows.items()
            if org_id == params["org_id"] and term in params["terms"] and (ns_id, shard) in slices
        ]

    def counts(self) -> dict[tuple[int, int], tuple[int, int, list[Any]]]:
        return {
            (ns_id, term): (r["chunks"], r["postings"], r["crossings"])
            for (_, term, ns_id, _), r in self.rows.items()
        }


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    shard, cell = Shard(), Cell()
    refused: list[str] = []

    async def client(shard_id: int) -> Shard:
        assert shard_id == 1
        return shard

    async def work_refused() -> list[str]:
        return refused

    async def registry() -> Any:
        return SimpleNamespace(shards={1: None})

    monkeypatch.setattr(content_directory, "client", client)
    monkeypatch.setattr(content_directory, "registry", registry)
    monkeypatch.setattr(org_registry, "work_refused", work_refused)
    monkeypatch.setattr(org_registry, "takes_work", lambda org, r: org not in (r or ()))
    monkeypatch.setattr(ch, "get_client", lambda: cell)
    content_bm25.reset_cache()
    yield SimpleNamespace(shard=shard, cell=cell, refused=refused)
    content_bm25.reset_cache()


A, B, C = (postings.term_id(w) for w in ("alpha", "beta", "gamma"))


async def _pass() -> tuple[content_term_stats.Result, pass_context.PassContext]:
    ctx = pass_context.begin("content_term_stats")
    try:
        return await content_term_stats.refresh(), ctx
    finally:
        pass_context.clear()


async def test_the_refresh_copies_an_hours_terms_then_the_corpus_row_and_drops_the_hour(
    world: SimpleNamespace,
) -> None:
    shard, cell = world.shard, world.cell
    shard.place("org-a", 5, 1)
    shard.count("h1", 5, 1, {(A, 3): 2, (B, 40): 1})
    result = await content_term_stats.refresh()
    assert result.as_dict() == {"hours": 1, "namespaces": 1, "rows": 3, "held": 0}
    assert cell.written == [(1, min(A, B)), (1, max(A, B)), (1, CORPUS_TERM)]
    assert cell.counts() == {
        (1, A): (2, 2, [(3, 0, 2)]),
        (1, B): (1, 1, [(40, 0, 1)]),
        (1, CORPUS_TERM): (3, 0, []),
    }
    row = cell.rows[5, A, 1, 1]
    assert (row["org"], row["namespace"], row["shard"]) == ("org-a", "ns1", 1)
    assert shard.dropped == ["h1"]
    # Nothing settled: nothing written.
    again, ctx = await _pass()
    assert again.hours == 0 and ctx.idle and len(cell.written) == 3


async def test_the_refresh_is_idempotent_and_picks_up_a_delta(world: SimpleNamespace) -> None:
    shard, cell = world.shard, world.cell
    shard.place("org-a", 5, 1)
    shard.count("h1", 5, 1, {(A, 3): 2, (B, 40): 1, (C, 7): 1})
    shard.fail_drop = True
    await content_term_stats.refresh()
    first = cell.counts()
    # The hour stayed: the next pass writes the same rows again, then drops it.
    shard.fail_drop = False
    await content_term_stats.refresh()
    assert cell.counts() == first and shard.dropped == ["h1"]
    # A later hour's delta: alpha gains a better posting, gamma's only one ends.
    shard.count("h2", 5, 1, {(A, 0): 1})
    shard.count("h2", 5, 1, {(C, 7): -1})
    stamp = cell.rows[5, CORPUS_TERM, 1, 1]["refreshed"]
    result = await content_term_stats.refresh()
    assert result.rows == 3
    counts = cell.counts()
    assert counts[1, A] == (3, 3, [(0, 0, 1), (3, 1, 2)])
    assert counts[1, C] == (0, 0, [])
    assert counts[1, B] == first[1, B]
    assert cell.rows[5, CORPUS_TERM, 1, 1]["refreshed"] > stamp


async def test_the_refresh_pages_through_an_hours_terms(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(content_term_stats, "PAGE", 2)
    shard, cell = world.shard, world.cell
    shard.place("org-a", 5, 1)
    terms = [postings.term_id(f"w{i}") for i in range(5)]
    shard.count("h1", 5, 1, {(t, 9): 1 for t in terms})
    await content_term_stats.refresh()
    assert cell.written == [(1, t) for t in sorted(terms)] + [(1, CORPUS_TERM)]
    assert shard.reads.count("term_df") == 4


async def test_the_refresh_writes_only_active_namespaces_and_holds_an_orgs_that_takes_no_work(
    world: SimpleNamespace,
) -> None:
    shard, cell = world.shard, world.cell
    shard.place("org-a", 5, 1)
    shard.place("org-a", 5, 2, state="dropping")
    shard.place("", 5, 3)  # an org's deletion cleared its names
    shard.place("org-b", 6, 1)
    for org_id, ns_id in ((5, 1), (5, 2), (5, 3), (6, 1)):
        shard.count("h1", org_id, ns_id, {(A, 3): 1})
    world.refused.append("org-b")
    result = await content_term_stats.refresh()
    assert {(r["org_id"], r["ns_id"]) for r in cell.rows.values()} == {(5, 1)}
    assert result.held == 1 and shard.dropped == []
    world.refused.clear()
    result = await content_term_stats.refresh()
    assert {(r["org_id"], r["ns_id"]) for r in cell.rows.values()} == {(5, 1), (6, 1)}
    assert shard.dropped == ["h1"]


async def test_a_failing_shard_is_noted_and_the_pass_goes_on(world: SimpleNamespace) -> None:
    world.shard.place("org-a", 5, 1)
    world.shard.count("h1", 5, 1, {(A, 3): 1})
    world.shard.fail_drop = True
    _, ctx = await _pass()
    assert [what for what, *_ in ctx.failures] == ["content shard 1"]
    assert not ctx.idle


# -- the pod cache ------------------------------------------------------------------------


async def test_a_scope_reads_the_rollup_once_and_its_entry_only_at_the_stamp_it_read(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard, cell = world.shard, world.cell
    clock = ManualClock(t=100.0)
    monkeypatch.setattr(content_bm25, "time", clock)
    monkeypatch.setattr(ttl_cache, "time", clock)
    monkeypatch.setattr(content_bm25.settings, "knowledge_bm25_corpus_ttl_s", 60.0)
    for ns_id in (1, 2):
        shard.place("org-a", 5, ns_id)
    shard.count("h1", 5, 1, {(A, 3): 2, (B, 9): 1})
    shard.count("h1", 5, 2, {(A, 5): 1})
    await content_term_stats.refresh()
    scope = [(1, 1), (2, 1)]

    first = await content_bm25.scope_stats(5, scope, [A])
    assert cell.reads == 1
    assert (first.chunks, first.terms[A].chunks) == (4, 3)
    assert await content_bm25.scope_stats(5, list(reversed(scope)), [A]) == first
    assert cell.reads == 1
    # A term the entry lacks reads the rollup; at the same stamp the entry keeps alpha.
    both = await content_bm25.scope_stats(5, scope, [A, B])
    assert cell.reads == 2 and both.terms[B].chunks == 1
    clock.advance(30)
    assert (await content_bm25.scope_stats(5, scope, [B])).terms[B].chunks == 1
    assert cell.reads == 2

    # A refresh moves namespace 2's stamp: the entry still serves within its time.
    shard.count("h2", 5, 2, {(A, 5): 4})
    await content_term_stats.refresh()
    assert (await content_bm25.scope_stats(5, scope, [A])).terms[A].chunks == 3
    assert cell.reads == 2
    # Past it, the read finds another stamp and replaces the entry: beta, read at the old
    # stamp, is read again.
    clock.advance(31)
    assert (await content_bm25.scope_stats(5, scope, [A])).terms[A].chunks == 7
    assert cell.reads == 3
    await content_bm25.scope_stats(5, scope, [B])
    assert cell.reads == 4
    # A narrower scope is an entry of its own.
    assert (await content_bm25.scope_stats(5, [(1, 1)], [A])).terms[A].chunks == 2
    assert cell.reads == 5
