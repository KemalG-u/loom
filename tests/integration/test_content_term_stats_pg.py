"""The term statistics on the test's own stores (LOOM_PG_DSN, LOOM_CH_*), under the Postgres
authority (docs/architecture/content-shards.md#term-statistics): the refresh copies what
content shards' `term_df` changed to the cell's `loom.content_term_stats`, writes the same
rows when it reads an hour again and picks up a later delta; and a whole-org plan over
namespaces on two shards reads the rollup once and no shard's `term_df`."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest

from scripts.gates.testsupport.fault_gate import directory_cases
from server.core import ch, content_directory
from server.core.content_directory import Entry
from server.knowledge.app import content_bm25
from server.knowledge.domain import content_postings as postings
from server.knowledge.store import content_postings as store
from server.knowledge.store import content_term_stats as rollup
from server.settings import settings
from tests.integration import _content_documents as documents
from tests.integration._content_shards import Shards, own_shards, refresh_term_stats
from tests.integration._resources import ch_client_from_env, unique_org

pytestmark = pytest.mark.asyncio

_TEXT = ["alpha beta gamma", "beta gamma delta alpha", "gamma epsilon"]


@pytest.fixture
async def shards(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Shards]:
    async with own_shards(monkeypatch) as found:
        # The refresh writes, and the planner reads, the cell's term statistics.
        await ch.get_client().connect()
        content_bm25.reset_cache()
        try:
            yield found
        finally:
            content_bm25.reset_cache()
            await ch.get_client().disconnect()


async def _namespace(
    org: str, namespace: str, shard: int
) -> tuple[ch.ContentShardClient, documents.Ns, Entry]:
    """`namespace` of `org` placed on `shard`, with group 0 namespace-wide."""
    entry = await directory_cases.place(org, namespace, shard)
    c = await content_directory.client(shard)
    ns = documents.Ns(org, namespace, entry.org_id, entry.ns_id)
    await documents.group(c, ns, "", 0, wide=True)
    return c, ns, entry


async def _rollup(ns: documents.Ns, shard: int) -> dict[int, tuple[int, int, list[Any]]]:
    """The cell's rows of the namespace's slice on `shard`, by term."""
    rows = await ch.get_client().query_all(
        f"SELECT term, chunks, postings, crossings FROM {rollup.TABLE} FINAL "
        "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} AND shard = {shard:UInt64}",
        {"org_id": ns.org_id, "ns_id": ns.ns_id, "shard": shard},
    )
    return {
        int(r["term"]): (int(r["chunks"]), int(r["postings"]), [tuple(x) for x in r["crossings"]])
        for r in rows
    }


async def _shard_counts(
    c: ch.ContentShardClient, ns: documents.Ns, terms: list[int]
) -> dict[int, tuple[int, int, list[Any]]]:
    """The shard's `term_df` read of `terms` in the namespace (`STATS_SQL`), by term."""
    rows = await store.term_rows(c, ns.org_id, [ns.ns_id], terms)
    return {
        int(r["term"]): (int(r["chunks"]), int(r["postings"]), [tuple(x) for x in r["crossings"]])
        for r in rows
    }


async def _stamp(ns: documents.Ns, shard: int) -> int:
    rows = await ch.get_client().query_all(
        f"SELECT toUnixTimestamp64Milli(refreshed) AS at FROM {rollup.TABLE} FINAL "
        "WHERE org_id = {org_id:UInt64} AND term = 0 AND ns_id = {ns_id:UInt64} "
        "AND shard = {shard:UInt64}",
        {"org_id": ns.org_id, "ns_id": ns.ns_id, "shard": shard},
    )
    return int(rows[0]["at"])


async def test_the_refresh_copies_the_shards_counts_again_and_picks_up_a_delta(
    shards: Shards,
) -> None:
    shard = shards.pooled[0]
    c, ns, _ = await _namespace(unique_org("ts-refresh"), "docs", shard)
    first = await documents.write(c, ns, "a", _TEXT)
    terms = sorted({p.term for p in first})
    await refresh_term_stats([shard])
    copied = await _rollup(ns, shard)
    assert copied == await _shard_counts(c, ns, terms)
    assert copied[postings.CORPUS_TERM][:2] == (3, 9)
    stamp = await _stamp(ns, shard)

    # Nothing changed since: the next pass reads no hour and writes nothing.
    await refresh_term_stats([shard])
    assert await _rollup(ns, shard) == copied and await _stamp(ns, shard) == stamp
    # An hour read again writes the same rows.
    await c.execute(
        "INSERT INTO term_changes (org_id, ns_id, term, hour) "
        "SELECT org_id, ns_id, term, toDateTime('2000-01-01 00:00:00', 'UTC') FROM term_df "
        "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64}",
        {"org_id": ns.org_id, "ns_id": ns.ns_id},
    )
    await refresh_term_stats([shard])
    assert await _rollup(ns, shard) == copied
    assert await _stamp(ns, shard) > stamp

    # The document ends and another is written: an ended term counts zero.
    await documents.end(c, ns, "a", first)
    second = await documents.write(c, ns, "b", ["alpha zeta"])
    await refresh_term_stats([shard])
    now = await _rollup(ns, shard)
    terms = sorted({*terms, *(p.term for p in second)})
    assert now == await _shard_counts(c, ns, terms)
    gamma = postings.term_id("gamma")
    assert now[gamma] == (0, 0, [])
    assert now[postings.CORPUS_TERM][:2] == (1, 2)


async def test_a_whole_org_plan_reads_the_rollup_once_and_no_shards_term_df(
    shards: Shards, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every term of so small a scope is in more than a tenth of its chunks.
    monkeypatch.setattr(settings, "knowledge_content_lexical_df_share_cap", 1.0)
    org = unique_org("ts-plan")
    a, b = shards.pooled
    placed: list[tuple[ch.ContentShardClient, documents.Ns, Entry]] = [
        await _namespace(org, "one", a),
        await _namespace(org, "two", a),
        await _namespace(org, "three", b),
    ]
    for i, (c, ns, _) in enumerate(placed):
        await documents.write(c, ns, "doc", _TEXT[: i + 1])
    await refresh_term_stats([a, b])
    terms = content_bm25.query_terms("alpha gamma epsilon unseenword")
    entries = [entry for _, _, entry in placed]
    org_id = entries[0].org_id
    scope_slices = content_bm25.slices(entries)
    assert {shard for _, shard in scope_slices} == {a, b}

    tag = f"it-scope-{uuid.uuid4().hex[:12]}"
    with ch.query_tag(tag):
        scope = await content_bm25.scope_stats(org_id, scope_slices, terms)
        plan = content_bm25.lexical_plan(scope, terms, 1.0)
        # A second search of the scope is served from the process's entry.
        assert await content_bm25.scope_stats(org_id, scope_slices, terms) == scope
    # The scope's three documents: 1 + 2 + 3 chunks of 3, 4 and 2 words.
    assert (scope.chunks, scope.length) == (6, 3 + (3 + 4) + (3 + 4 + 2))
    assert {t: s.chunks for t, s in scope.terms.items()} == {
        postings.term_id("alpha"): 5,
        postings.term_id("gamma"): 6,
        postings.term_id("epsilon"): 1,
    }
    assert plan.summed.n == 6 and set(plan.summed.idfs) == set(terms)
    # Each held term is within the budget, so read whole on every shard.
    assert set(plan.reads) == {postings.TermRead(t, None, None) for t in scope.terms}

    client = ch_client_from_env()
    try:
        client.command("SYSTEM FLUSH LOGS")
        found = client.query(
            "SELECT query_kind, tables FROM system.query_log "
            "WHERE type = 'QueryFinish' AND splitByChar(' ', log_comment)[1] = {tag:String} "
            "AND event_date >= yesterday()",
            parameters={"tag": tag},
        ).result_rows
    finally:
        client.close()
    assert [(kind, rollup.TABLE in tables) for kind, tables in found] == [("Select", True)]
    shard_tables = {f"{db}.term_df" for db in shards.databases}
    assert not [t for _, tables in found for t in tables if t in shard_tables]
