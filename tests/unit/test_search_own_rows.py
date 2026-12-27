"""The caller's own rows of a set that carries items, under `own` (`per_item_scope.Rows`),
on the tables that copy `loom.memory`'s rows and name no writer: its search copies
(`loom.memory_embeddings`) and its chunks (`loom.memory_chunks`). A row there is the
caller's own when its live head in `loom.memory`, in the row's label set, is a row the
caller wrote (`label_scope.OWN_HEAD_COLUMNS`), so the ranked legs of `memory.search` that
an earlier release's client sends, which serve `own`, rank the caller's own labelled rows
and no other writer's. Each ranked leg renders that rule on the table it reads; a fetched
copy row, which names no writer, is never the caller's own; the term keeps the rows whose
head the caller wrote, on the production tables; a chunk, which the term matches on four
columns, is kept under shared scope only when its set is read on every writer's rows; and
the Postgres authority's heads a hit is checked against keep the caller's own by writer."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest

from server.core import label_scope, per_item_scope
from server.core.label_scope import LabelScope
from server.core.per_item_scope import Items, PerItemScope, Rows
from server.memory.api.models_search import MemorySearchInput
from server.memory.domain.search_types import SearchQuery
from tests.unit import clickhouse_local

ORG, NS, SHADOW = "acme", "eng", "eng~derived"
ME, OTHER = "sa:x", "sa:w"
# A set of entries alone, one that carries items, and one a collection limit refuses.
PLAIN, ITEMS, CLAMPED = 11, 12, 13
EMBEDDINGS, CHUNKS = label_scope.EMBEDDINGS_TABLE, label_scope.CHUNKS_TABLE
# The caller reads set 11 and set 12, whose items its per-item check admits.
SCOPE = LabelScope(
    targets=(NS,),
    org=ORG,
    shadows={SHADOW: (PLAIN, ITEMS)},
    per_item={SHADOW: frozenset({ITEMS})},
    own_actor=ME,
)
# What an earlier release's client's `memory.search` serves (`client_build`).
EARLIER = PerItemScope(Items.ADMITTED, Rows.OWN, own_actor=ME)
# The live heads of the shadow's sets the reader reads on its own rows, which it wrote.
HEADS = (
    "(SELECT {head} FROM loom.memory FINAL WHERE org = {{ls_org:String}}"
    " AND namespace = {{ls_s0:String}} AND actor = {{ls_o:String}}"
    " AND label_set_id IN {{ls_l0_k:Array(UInt64)}} AND tombstoned_at IS NULL)"
)
COPY_HEADS = HEADS.format(head="agent, user_id, session_id, memory_key, label_set_id")
CHUNK_HEADS = HEADS.format(head="agent, if(user_id = '', '-', user_id), memory_key, label_set_id")


def _copy_term(a: str) -> str:
    return f"({a}agent, {a}user_id, {a}session_id, {a}memory_key, {a}label_set_id) IN {COPY_HEADS}"


def _chunk_term(a: str) -> str:
    return (
        f"({a}agent, if({a}user_id = '', '-', {a}user_id), {a}parent_memory_key,"
        f" {a}label_set_id) IN {CHUNK_HEADS}"
    )


def _render(scope: LabelScope = SCOPE, **kw: Any) -> tuple[str, dict[str, Any]]:
    params: dict[str, Any] = {}
    return label_scope.namespaces_sql(scope, params, **kw), params


def _own_bound(params: dict[str, Any]) -> tuple[Any, ...]:
    return params["ls_l0"], params["ls_l0_k"], params["ls_o"], params["ls_org"]


@pytest.mark.parametrize(
    ("table", "term"),
    [(EMBEDDINGS, _copy_term("e.")), (CHUNKS, _chunk_term("e."))],
    ids=["copies", "chunks"],
)
def test_own_reads_a_copy_tables_rows_whose_head_the_reader_wrote(table: str, term: str) -> None:
    """Fails when `own` on a table that copies `loom.memory`'s rows reads none of the
    reader's own rows of a set that carries items, or reads one by anything but its head:
    another writer's, or a deleted one's."""
    sql, params = _render(per_item=Rows.OWN, alias="e", table=table)
    assert sql == (
        "(e.namespace = {ls_t0:String} OR (e.namespace = {ls_s0:String}"
        " AND (e.label_set_id IN {ls_l0:Array(UInt64)}"
        f" OR (e.label_set_id IN {{ls_l0_k:Array(UInt64)}} AND {term}))))"
    )
    assert _own_bound(params) == ([PLAIN], [ITEMS], ME, ORG)
    # No write's clause: a copy names no writer to revise or delete by.
    assert "ls_w0" not in params


@pytest.mark.parametrize("table", [EMBEDDINGS, CHUNKS])
def test_own_on_a_copy_table_reads_as_none_with_no_writer(table: str) -> None:
    unbound = LabelScope(
        targets=SCOPE.targets, org=ORG, shadows=SCOPE.shadows, per_item=SCOPE.per_item
    )
    assert _render(unbound, per_item=Rows.OWN, table=table) == _render(unbound, per_item=Rows.NONE)


def test_a_write_takes_no_writer_clause_on_a_copy_table() -> None:
    """Fails when a write's writer lets in shadow rows of a table that names no writer."""
    sql, params = _render(per_item=Rows.NONE, own_actor=ME, table=EMBEDDINGS)
    assert sql == _render(per_item=Rows.NONE)[0] and params["ls_l0"] == [PLAIN]


def test_the_names_of_a_copy_tables_read_hold_the_shadow_its_own_rows_are_in() -> None:
    """Fails when a read that prunes by the names alone (a head test's PREWHERE, a key
    set, the graph gate) leaves out the shadow the reader's own rows are in."""
    only_items = LabelScope(
        targets=(NS,), org=ORG, shadows={SHADOW: (ITEMS,)}, per_item=SCOPE.per_item, own_actor=ME
    )
    with per_item_scope.bound(EARLIER):
        for table in (EMBEDDINGS, CHUNKS):
            keys: dict[str, Any] = {}
            label_scope.key_sql(only_items, keys, table=table)
            assert keys["lk_n"] == [NS, SHADOW], table
            assert label_scope.read_names(only_items, table=table) == [NS, SHADOW], table
        # A table that neither names its writer nor copies rows that do reads none of them.
        assert label_scope.read_names(only_items) == [NS]
        assert label_scope.read_names(only_items, table="loom.documents") == [NS]


def test_a_set_a_limit_refuses_is_read_on_a_copy_tables_own_rows() -> None:
    clamped = LabelScope(
        targets=(NS,),
        org=ORG,
        shadows={SHADOW: (PLAIN,)},
        own_only={SHADOW: frozenset({CLAMPED})},
        own_actor=ME,
    )
    sql, params = _render(clamped, alias="e", table=EMBEDDINGS)
    assert f"(e.label_set_id IN {{ls_l0_k:Array(UInt64)}} AND {_copy_term('e.')})" in sql
    assert _own_bound(params) == ([PLAIN], [CLAMPED], ME, ORG)
    assert label_scope.reads_shadows(clamped, [NS], table=CHUNKS) == [SHADOW]
    # Under `none` no set read on the reader's own rows is read.
    assert "ls_l0_k" not in _render(clamped, per_item=Rows.NONE, table=EMBEDDINGS)[1]


def test_a_fetched_copy_row_is_never_the_readers_own() -> None:
    """Fails when `admits` keeps a fetched copy row of a set that carries items under
    `own`: the row names no writer, so no fetched copy can show it is the reader's."""
    row = {"namespace": SHADOW, "reach_removed": [], "actor": ME}
    with per_item_scope.bound(EARLIER):
        for table in (EMBEDDINGS, CHUNKS):
            assert not label_scope.admits({**row, "label_set_id": ITEMS}, SCOPE, table=table)
            assert label_scope.admits({**row, "label_set_id": PLAIN}, SCOPE, table=table)
        assert label_scope.admits(
            {**row, "label_set_id": ITEMS}, SCOPE, table=label_scope.MEMORY_TABLE
        )


# --- each ranked leg ----------------------------------------------------------------


@pytest.fixture
def earlier() -> Iterator[None]:
    """A read under what an earlier release's client's search serves."""
    with per_item_scope.bound(EARLIER):
        yield


def _q(**kw: Any) -> SearchQuery:
    base: dict[str, Any] = {
        "org": ORG,
        "namespace": NS,
        "scope": "private",
        "agent": "a",
        "embedding_model": "m",
        "query_vec": [0.1, 0.2],
        "top_k": 5,
        "query_text": "list price",
        "label": SCOPE,
    }
    return SearchQuery(**(base | kw))


def _input() -> MemorySearchInput:
    return MemorySearchInput(org=ORG, namespace=NS, query="list price")


def _fact_leg() -> tuple[str, dict[str, Any]]:
    from server.memory.domain.search_sql import _build_where

    where, params = _build_where(_q())
    return " AND ".join(where), params


def _anchor_pool() -> tuple[str, dict[str, Any]]:
    from server.memory.app.search.sql import _anchor_pool_where

    params: dict[str, Any] = {}
    return " AND ".join(_anchor_pool_where(_input(), params, SCOPE)), params


def _key_match() -> tuple[str, dict[str, Any]]:
    from server.memory.app.search.sql import _key_match_where

    params: dict[str, Any] = {}
    return " AND ".join(_key_match_where(_input(), params, SCOPE)), params


def _digest_descent() -> tuple[str, dict[str, Any]]:
    from server.memory.app.search.sql import _digest_descent_where

    params: dict[str, Any] = {}
    return " AND ".join(_digest_descent_where(_input(), params, SCOPE)), params


def _chunk_identity() -> tuple[str, dict[str, Any]]:
    from server.memory.app.retrieval.chunks import _chunk_identity_pred

    params: dict[str, Any] = {}
    return _chunk_identity_pred(_q(), params), params


def _chunk_parents() -> tuple[str, dict[str, Any]]:
    """The parent state a chunk is served by, over the parent's search copies."""
    from server.memory.app.retrieval.chunks import _chunk_parent_state

    params: dict[str, Any] = {}
    return " AND ".join(_chunk_parent_state(_q(), params).state), params


@pytest.mark.parametrize(
    ("render", "term"),
    [
        pytest.param(_fact_leg, _copy_term("e."), id="fact leg"),
        pytest.param(_anchor_pool, _copy_term("e."), id="anchor pool"),
        pytest.param(_key_match, _copy_term("e."), id="key match"),
        pytest.param(_digest_descent, _copy_term(""), id="digest descent"),
        pytest.param(_chunk_identity, _chunk_term("c."), id="chunk leg"),
        pytest.param(_chunk_parents, _copy_term(""), id="chunk parents"),
    ],
)
def test_each_ranked_leg_reads_the_readers_own_rows_by_their_heads(
    earlier: None, render: Any, term: str
) -> None:
    """Fails when a ranked leg reads none of the reader's own rows of a set that carries
    items under `own`, or reads another writer's."""
    sql, params = render()
    assert term in sql
    assert _own_bound(params) == ([PLAIN], [ITEMS], ME, ORG)


def test_the_reads_of_memory_rows_beside_the_legs_test_the_writer(earlier: None) -> None:
    """Fails when the parent heads a chunk is served by, or the facts a found fact
    replaced, are read without the reader's own rows of a set that carries items."""
    from server.memory.app.retrieval.chunks import _chunk_parent_state
    from server.memory.domain.search_sql import names_key_sql

    params: dict[str, Any] = {}
    heads = " AND ".join(_chunk_parent_state(_q(), params).head_state)
    assert "(label_set_id IN {ls_l0_k:Array(UInt64)} AND actor = {ls_o:String})" in heads
    keys: dict[str, Any] = {}
    names_key_sql(_q(), keys, alias="", table=label_scope.MEMORY_TABLE)
    assert keys["lk_n"] == [NS, SHADOW]


async def test_the_side_reads_of_a_search_read_the_readers_own_rows(
    earlier: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the read of the found rows' tags, entities or usage counters leaves out
    the reader's own rows of a set that carries items: a tag filter would drop the row a
    leg found, and its boost and usage would be lost."""
    from types import SimpleNamespace

    from server.memory.app.search import payload, ranking
    from server.memory.app.search_tag_filter import read_row_tags

    statements: list[tuple[str, dict[str, Any]]] = []

    class _CH:
        async def query_all(self, sql: str, params: dict[str, Any], **_: Any) -> list[Any]:
            statements.append((sql, params))
            return []

    async def scope_of(_org: str, targets: Any) -> LabelScope:
        assert list(targets) == [NS]
        return SCOPE

    monkeypatch.setattr(label_scope, "scope", scope_of)
    monkeypatch.setattr("server.memory.app.search_tag_filter.get_client", lambda: _CH())
    monkeypatch.setattr(ranking, "get_client", lambda: _CH())
    await read_row_tags(ORG, [NS], ["k"])
    input = MemorySearchInput(org=ORG, namespace=NS, query="list price", mention_boost=0.5)
    hit = SimpleNamespace(memory_key="k", entities=None)
    ctx = SimpleNamespace(input=input, all_hits=[hit], namespaces=[NS], actual_work={})
    await ranking._apply_mention_boost(ctx)  # type: ignore[arg-type]
    await payload._usage_rows(_CH(), ORG, [NS], ["k"], {})  # type: ignore[arg-type]
    tags, entities, usage = statements
    for sql, params in (tags, entities):
        assert "FROM loom.memory_embeddings FINAL" in sql and _copy_term("") in sql
        assert _own_bound(params) == ([PLAIN], [ITEMS], ME, ORG)
    sql, params = usage
    assert "(label_set_id IN {ls_l0_k:Array(UInt64)} AND actor = {ls_o:String})" in sql
    assert (params["ls_l0_k"], params["ls_o"]) == ([ITEMS], ME)


# --- on the production tables -------------------------------------------------------

_AT = datetime(2026, 10, 1, 10)


def _head(key: str, actor: str, label: int = ITEMS, **kw: Any) -> dict[str, Any]:
    return {
        "org": ORG,
        "namespace": SHADOW,
        "agent": "a",
        "user_id": "u1",
        "session_id": "s1",
        "memory_key": key,
        "memory_type": "semantic",
        "value": key,
        "version": 1,
        "created_at": _AT,
        "tombstoned_at": None,
        "label_set_id": label,
        "actor": actor,
    } | kw


def _copy(head: dict[str, Any]) -> dict[str, Any]:
    cols = ("org", "namespace", "agent", "user_id", "session_id", "memory_key", "version")
    return {c: head[c] for c in cols} | {
        "scope": "private",
        "embedding_model": "m",
        "embedding_dim": 2,
        "label_set_id": head["label_set_id"],
        "created_at": _AT,
    }


def _chunk(head: dict[str, Any], user: str) -> dict[str, Any]:
    return {
        "org": ORG,
        "namespace": head["namespace"],
        "agent": "a",
        "user_id": user,
        "session_id": f"memory.set:{head['memory_key']}",
        "chunk_index": 0,
        # the passage of one value: each writer's value of a key cuts its own
        "content_sha256": f"{head['memory_key']}{head['actor']}".ljust(64, "0"),
        "content": f"a passage of {head['memory_key']}",
        "embedding_model": "m",
        "embedding_dim": 2,
        "parent_memory_key": head["memory_key"],
        "created_at": _AT,
        "label_set_id": head["label_set_id"],
    }


# The heads: the reader's own row of set 12; another writer's; the reader's row another
# writer revised; the reader's row deleted, whose copy a failed delete left live; the
# reader's row stored with '' for no user, whose chunk is stored with '-'; another
# writer's row of set 11; a row of the namespace; the reader's row and another writer's
# of one key in two sessions, whose chunks share the key's chunk session; and the
# reader's short revision of another writer's long row, whose chunk that value left.
_REVISED = _head("revised", ME)
_EARLIER = _head("stale", OTHER)
_HEADS = [
    _head("mine", ME),
    _head("theirs", OTHER),
    _REVISED,
    _head("revised", OTHER, version=2),
    _head("gone", ME, tombstoned_at=_AT),
    _head("unnamed", ME, user_id=""),
    _head("shared", OTHER, PLAIN),
    _head("plain", OTHER, 0, namespace=NS),
    _head("split", ME),
    _head("split", OTHER, session_id="s2"),
    _EARLIER,
    _head("stale", ME, version=2),
]
_COPIES = [_copy(h) for h in _HEADS if h not in (_REVISED, _EARLIER)]
_CHUNKS = [
    _chunk(h, h["user_id"] or "-") for h in _HEADS if h is not _REVISED and h["value"] != "stale"
] + [_chunk(_EARLIER, "u1")]


def _insert(table: str, rows: list[dict[str, Any]]) -> str:
    cols = ", ".join(rows[0])
    data = "\n".join(json.dumps(r, default=str) for r in rows)
    return f"INSERT INTO {table} ({cols}) SELECT {cols} FROM format(JSONEachRow, $${data}$$)"


@pytest.mark.skipif(clickhouse_local.CLICKHOUSE is None, reason="needs clickhouse-local")
@pytest.mark.parametrize(
    ("table", "key", "kept"),
    [
        (EMBEDDINGS, "memory_key", ["mine", "plain", "shared", "split", "stale", "unnamed"]),
        # a chunk names no session and no value: another writer's chunk of the reader's key
        # in another session, and the chunk an earlier value of the reader's head left, match
        (
            CHUNKS,
            "parent_memory_key",
            ["mine", "plain", "shared", "split", "split", "stale", "unnamed"],
        ),
    ],
    ids=["copies", "chunks"],
)
def test_the_own_term_keeps_the_rows_whose_live_head_the_reader_wrote(
    table: str, key: str, kept: list[str]
) -> None:
    """Fails when the statement serves a copy or a chunk of a set that carries items whose
    live head another writer wrote, or of a deleted head, or leaves out one of the
    reader's own, under either spelling of no user. The chunk term matches a chunk to its
    head on its agent, user, parent key and set, so it keeps another writer's chunk of a
    key the reader wrote in another session, and the chunk another writer's earlier value
    left under the reader's revision: a read that serves chunks keeps those by the row
    whose value cuts them (`test_shared_scope_serves_no_set_chunk_read_on_own_rows`)."""
    with per_item_scope.bound(EARLIER):
        sql, params = _render(table=table)
    rows = clickhouse_local.run(
        [
            clickhouse_local.ddl("memory"),
            clickhouse_local.ddl_less_vector_codec("memory_embeddings"),
            clickhouse_local.ddl_less_vector_codec("memory_chunks"),
            _insert("loom.memory", _HEADS),
            _insert(EMBEDDINGS, _COPIES),
            _insert(CHUNKS, _CHUNKS),
        ],
        f"SELECT {key} AS k FROM {table} FINAL WHERE org = 'acme' AND {sql} ORDER BY k",
        params,
    )
    assert [r["k"] for r in rows] == kept


def test_postgres_renders_own_on_a_copy_table_as_none() -> None:
    """Fails when Postgres, which holds no copy of a row, renders an own-row term on a
    copy table: it names no writer field to test."""
    args: list[Any] = []
    sql = label_scope.pg_namespaces(
        SCOPE, label_scope.binder(args), table=EMBEDDINGS, per_item=Rows.OWN
    )
    assert [ITEMS] not in args and ME not in args and "->>''" not in sql


# --- the reads that tell a chunk's row ------------------------------------------------


def _set_chunk(key: str, label: int) -> Any:
    from server.memory.domain.search_types import SearchHit

    return SearchHit(
        memory_key=f"chunk:memory.set:{key}:0",
        memory_type="episodic",
        content_excerpt=f"a passage of {key}",
        distance=0.2,
        rank_score=0.8,
        source="chunk",
        parent_memory_key=key,
        identity=("a", "u1", f"memory.set:{key}"),
        row_namespace=SHADOW,
        label=(label, (), ()),
    )


@pytest.mark.parametrize(
    ("rows", "scope", "dropped"),
    [
        (EARLIER, SCOPE, {"mine"}),
        (PerItemScope(Items.ADMITTED, Rows.ADMITTED, own_actor=ME), SCOPE, set()),
        # a set a collection limit refuses is read on the reader's own rows under any mode
        (
            PerItemScope(Items.ADMITTED, Rows.ADMITTED, own_actor=ME),
            LabelScope(
                targets=(NS,),
                org=ORG,
                shadows={SHADOW: (PLAIN,)},
                own_only={SHADOW: frozenset({ITEMS})},
                own_actor=ME,
            ),
            {"mine"},
        ),
    ],
    ids=["own", "admitted", "limit"],
)
async def test_shared_scope_serves_no_set_chunk_read_on_own_rows(
    monkeypatch: pytest.MonkeyPatch, rows: PerItemScope, scope: LabelScope, dropped: set[str]
) -> None:
    """Fails when a shared-scope search, which reads no row to tell whose value cut a
    chunk, serves a set chunk of a set read on the reader's own rows alone: the term let
    it in by the reader's head at its agent, user, key and set, which another writer's
    chunk of the key shares. A chunk of a set read on every writer's rows folds as before."""
    from types import SimpleNamespace

    from server.memory.app.retrieval import pool

    async def no_backfill(_ch: Any, _q: Any, hits: Any) -> Any:
        return hits

    monkeypatch.setattr(pool, "_recency_backfill", no_backfill)
    hits = [_set_chunk("mine", ITEMS), _set_chunk("shared", PLAIN)]
    q = SimpleNamespace(
        scope="shared",
        namespace=NS,
        label=scope,
        top_k=5,
        recency_intent=False,
        recency_pool_weight=0.0,
        chunk_max_share=None,
    )
    with per_item_scope.bound(rows):
        out = await pool._finish_pool(None, hits, q)  # type: ignore[arg-type]
    assert {h.memory_key for h in out} == {"mine", "shared"} - dropped
    assert all(h.source == "fact" for h in out)


_ROW = ("n", "a", "u1", "s1", "k")


def _pg_reads() -> list[Any]:
    from server.identity.domain.read_scope import WHOLE_NAMESPACE
    from server.memory.domain.search_types import RowKey
    from server.memory.store import pg_memory

    row = RowKey(SHADOW, *_ROW[1:])
    return [
        pytest.param(
            lambda: pg_memory.superseded_heads(ORG, [row], scope=WHOLE_NAMESPACE),
            id="superseded_heads",
        ),
        pytest.param(
            lambda: pg_memory.chunk_heads(ORG, [(SHADOW, "a", "u1", "k")]), id="chunk_heads"
        ),
        pytest.param(
            lambda: pg_memory.parent_heads(ORG, NS, [("a", "u1", "s1", "k")], ["k"]),
            id="parent_heads",
        ),
        pytest.param(lambda: pg_memory.usage_rows(ORG, [NS], ["k"]), id="usage_rows"),
        pytest.param(
            lambda: pg_memory.live_versions(ORG, [(SHADOW, "a", "u1", "s1", "k", "", 1, "")]),
            id="live_versions",
        ),
        pytest.param(
            lambda: pg_memory.duplicate_status(ORG, [row], scope=WHOLE_NAMESPACE),
            id="duplicate_status",
        ),
    ]


@pytest.mark.parametrize("read", _pg_reads())
async def test_the_postgres_heads_a_hit_is_checked_against_keep_the_readers_own(
    earlier: None, monkeypatch: pytest.MonkeyPatch, read: Any
) -> None:
    """Fails when a head read the Postgres authority checks a search hit against renders
    `own` without the writer: the caller's own heads of a set that carries items would
    read as gone, and their hits would be dropped."""
    from server.core import pg

    statements: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(sql: str, *args: Any) -> list[Any]:
        statements.append((sql, args))
        return []

    async def scope_of(_org: str, targets: Any) -> LabelScope:
        assert set(targets) == {NS}
        return SCOPE

    monkeypatch.setattr(pg, "fetch", fetch)
    monkeypatch.setattr(label_scope, "scope", scope_of)
    await read()
    sql, args = statements[0]
    term = re.search(
        r"\(c\.namespace = (\$\d+)::text AND \(c\.row->>'label_set_id'\)::numeric"
        r" = ANY\((\$\d+)::numeric\[\]\) AND c\.row->>'actor' = (\$\d+)::text\)",
        sql,
    )
    assert term is not None, sql
    shadow, sets, actor = (args[int(n[1:]) - 1] for n in term.groups())
    assert (shadow, sets, actor) == (SHADOW, [ITEMS], ME)
