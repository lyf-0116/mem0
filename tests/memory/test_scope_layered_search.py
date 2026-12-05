"""Regression tests for scope-aware layered retrieval.

Covers the failure modes where session-scoped (run) and long-term (user) memories
were collapsed into a single AND-filtered query:

- long-term memories written with only ``user_id`` became unrecallable once a
  ``run_id`` was also supplied (AND of plain keys);
- relaxing the filter to ``user_id`` only leaked temporary run agreements into
  other runs and other users;
- every layer shared one fixed over-fetch multiplier instead of per-layer quotas;
- reranking reordered by ``rerank_score`` while the returned ``score`` kept the
  stale hybrid score;
- results carried no layer attribution, forcing downstream to infer the layer from
  the presence of ``run_id`` in the payload;
- repeated identical queries were non-deterministic because equal scores had no
  stable tie-break.
"""

from types import SimpleNamespace

import pytest

from mem0.memory.main import Memory, _infer_memory_scope, _resolve_scope_layers


def _build_memory(mocker):
    from tests.memory.test_main import _build_memory_instance

    memory = _build_memory_instance(mocker, Memory)
    entity_store = mocker.MagicMock()
    entity_store.search.return_value = []
    memory._entity_store = entity_store
    memory.vector_store.keyword_search.return_value = None
    return memory


def _mem(mem_id, payload, score):
    return SimpleNamespace(id=mem_id, payload=payload, score=score)


# ---------------------------------------------------------------------------
# scope planning helpers
# ---------------------------------------------------------------------------


def test_resolve_scope_layers_splits_run_and_user():
    layers = _resolve_scope_layers({"user_id": "u1", "run_id": "r1"})
    assert [layer["name"] for layer in layers] == ["run", "user"]
    assert layers[0]["filters"] == {"user_id": "u1", "run_id": "r1"}
    assert layers[1]["filters"] == {"user_id": "u1"}
    assert all("run_id" not in layer["filters"] for layer in layers[1:])


def test_resolve_scope_layers_user_only_is_single_layer():
    layers = _resolve_scope_layers({"user_id": "u1"})
    assert len(layers) == 1
    assert layers[0]["name"] == "user"
    assert layers[0]["filters"] == {"user_id": "u1"}


def test_resolve_scope_layers_preserves_freeform_metadata_filter_per_layer():
    layers = _resolve_scope_layers({"user_id": "u1", "run_id": "r1", "topic": "shipping"})
    for layer in layers:
        assert layer["filters"]["topic"] == "shipping"


def test_infer_memory_scope_prefers_explicit_label_then_identity_keys():
    assert _infer_memory_scope({"memory_scope": "run", "run_id": "r1"}) == "run"
    assert _infer_memory_scope({"run_id": "r1", "user_id": "u1"}) == "run"
    assert _infer_memory_scope({"user_id": "u1"}) == "user"
    assert _infer_memory_scope({"agent_id": "a1"}) == "agent"
    assert _infer_memory_scope({}) == "global"


# ---------------------------------------------------------------------------
# layered retrieval: AND collapse and cross-run leak
# ---------------------------------------------------------------------------


def test_run_query_recalls_both_run_and_long_term_user_memories(mocker):
    """A run-scoped search must still surface user-only long-term memories."""
    memory = _build_memory(mocker)

    run_memory = _mem(
        "m-run",
        {"data": "this order ships by air freight", "user_id": "u1", "run_id": "r1", "hash": "h1"},
        0.9,
    )
    user_memory = _mem(
        "m-user",
        {"data": "customer prefers vegetarian meals", "user_id": "u1", "hash": "h2"},
        0.8,
    )

    def fake_search(query, vectors, top_k, filters):
        if filters.get("run_id") == "r1":
            return [run_memory]
        return [user_memory]

    memory.vector_store.search.side_effect = fake_search

    results = memory._search_vector_store(
        "meal preference and shipping", filters={"user_id": "u1", "run_id": "r1"}, limit=10
    )
    ids = {item["id"] for item in results}
    assert ids == {"m-run", "m-user"}

    queried_filters = [call.kwargs["filters"] for call in memory.vector_store.search.call_args_list]
    assert any(f == {"user_id": "u1", "run_id": "r1"} for f in queried_filters)
    assert any(f == {"user_id": "u1"} for f in queried_filters)


def test_run_layer_does_not_leak_into_other_run_or_other_user(mocker):
    """Temporary agreements from run r1 / user u1 must not surface for r2 / u2."""
    memory = _build_memory(mocker)
    memory.vector_store.search.return_value = []

    memory._search_vector_store("q", filters={"user_id": "u2", "run_id": "r2"}, limit=10)

    for call in memory.vector_store.search.call_args_list:
        filters = call.kwargs["filters"]
        assert filters.get("user_id") == "u2"
        if "run_id" in filters:
            assert filters["run_id"] == "r2"
    assert all("r1" not in str(call.kwargs["filters"]) for call in memory.vector_store.search.call_args_list)


def test_each_result_is_attributed_to_its_layer(mocker):
    memory = _build_memory(mocker)

    run_memory = _mem("m-run", {"data": "air freight this order", "user_id": "u1", "run_id": "r1", "hash": "h1"}, 0.9)
    user_memory = _mem("m-user", {"data": "vegetarian preference", "user_id": "u1", "hash": "h2"}, 0.8)

    def fake_search(query, vectors, top_k, filters):
        return [run_memory] if "run_id" in filters else [user_memory]

    memory.vector_store.search.side_effect = fake_search

    results = memory._search_vector_store("q", filters={"user_id": "u1", "run_id": "r1"}, limit=10)
    by_id = {item["id"]: item for item in results}
    assert by_id["m-run"]["memory_scope"] == "run"
    assert by_id["m-user"]["memory_scope"] == "user"
    assert "run_id" not in by_id["m-user"]


def test_repeated_identical_queries_are_stable(mocker):
    """Tied scores must break deterministically so the same query returns the same order."""
    memory = _build_memory(mocker)

    payloads = [
        _mem("b", {"data": "second inserted", "user_id": "u1", "hash": "hb"}, 0.8),
        _mem("a", {"data": "first inserted", "user_id": "u1", "hash": "ha"}, 0.8),
    ]
    memory.vector_store.search.return_value = list(payloads)

    first = memory._search_vector_store("same query", filters={"user_id": "u1"}, limit=10)
    second = memory._search_vector_store("same query", filters={"user_id": "u1"}, limit=10)

    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert [item["id"] for item in first] == ["a", "b"]


def test_per_layer_overfetch_uses_layer_quota_not_single_multiplier(mocker):
    memory = _build_memory(mocker)
    memory.vector_store.search.return_value = []

    memory._search_vector_store("q", filters={"user_id": "u1", "run_id": "r1"}, limit=5)

    top_ks = [call.kwargs["top_k"] for call in memory.vector_store.search.call_args_list]
    assert len(top_ks) == 2
    assert all(isinstance(value, int) and value >= 5 for value in top_ks)


# ---------------------------------------------------------------------------
# rerank score alignment
# ---------------------------------------------------------------------------


def test_rerank_realigns_returned_score_with_rerank_score(mocker):
    memory = _build_memory(mocker)

    weak_hybrid = _mem("m1", {"data": "alpha", "user_id": "u1", "hash": "h1"}, 0.95)
    strong_hybrid = _mem("m2", {"data": "beta", "user_id": "u1", "hash": "h2"}, 0.30)
    memory.vector_store.search.return_value = [weak_hybrid, strong_hybrid]

    def fake_rerank(query, documents, top_k):
        reranked = []
        for doc, relevance in zip(documents, (0.4, 0.9)):
            new_doc = doc.copy()
            new_doc["rerank_score"] = relevance
            reranked.append(new_doc)
        reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return reranked

    memory.reranker = mocker.MagicMock()
    memory.reranker.rerank.side_effect = fake_rerank

    out = memory.search("q", filters={"user_id": "u1"}, rerank=True)
    results = out["results"]

    assert [item["id"] for item in results] == ["m2", "m1"]
    assert results[0]["id"] == "m2"
    assert results[0]["score"] == results[0]["rerank_score"] == 0.9
    assert results[1]["score"] == results[1]["rerank_score"] == 0.4


def test_without_rerank_hybrid_score_is_retained(mocker):
    memory = _build_memory(mocker)
    memory.vector_store.search.return_value = [_mem("m1", {"data": "alpha", "user_id": "u1", "hash": "h1"}, 0.9)]
    memory.reranker = mocker.MagicMock()

    out = memory.search("q", filters={"user_id": "u1"}, rerank=False)
    assert memory.reranker.rerank.called is False
    item = out["results"][0]
    assert "rerank_score" not in item
    assert isinstance(item["score"], float)


# ---------------------------------------------------------------------------
# metadata field separation
# ---------------------------------------------------------------------------


def test_reserved_scope_field_is_not_treated_as_freeform_metadata(mocker):
    memory = _build_memory(mocker)
    memory.vector_store.search.return_value = [
        _mem(
            "m1",
            {
                "data": "alpha",
                "user_id": "u1",
                "memory_scope": "user",
                "category": "shipping",
                "hash": "h1",
            },
            0.9,
        )
    ]

    results = memory._search_vector_store("q", filters={"user_id": "u1"}, limit=10)
    item = results[0]
    assert item["memory_scope"] == "user"
    assert item["metadata"] == {"category": "shipping"}
    assert "memory_scope" not in item["metadata"]


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({"agent_id": "a1", "run_id": "r1"}, ["run", "agent"]),
        ({"agent_id": "a1"}, ["agent"]),
        ({"run_id": "r1"}, ["run"]),
    ],
)
def test_resolve_scope_layers_agent_and_run(filters, expected):
    layers = _resolve_scope_layers(filters)
    assert [layer["name"] for layer in layers] == expected


# ---------------------------------------------------------------------------
# write path: scope is derived and cannot be forged through metadata
# ---------------------------------------------------------------------------


def test_create_memory_derives_scope_from_identity(mocker):
    memory = _build_memory(mocker)
    memory._create_memory(
        "air freight this order", {"air freight this order": [0.1]}, metadata={"user_id": "u1", "run_id": "r1"}
    )
    run_payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert run_payload["memory_scope"] == "run"

    memory._create_memory("vegetarian preference", {"vegetarian preference": [0.2]}, metadata={"user_id": "u1"})
    user_payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert user_payload["memory_scope"] == "user"


def test_create_memory_caller_cannot_forge_scope(mocker):
    from mem0.memory.main import _build_filters_and_metadata

    memory = _build_memory(mocker)
    # Caller tries to escalate a user-scoped write into a run/global layer via metadata.
    processed_metadata, _ = _build_filters_and_metadata(
        user_id="u1",
        input_metadata={"category": "shipping", "memory_scope": "run"},
    )
    assert "memory_scope" not in processed_metadata

    memory._create_memory("prefers window seat", {"prefers window seat": [0.3]}, metadata=processed_metadata)
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert payload["memory_scope"] == "user"
    assert payload["category"] == "shipping"
