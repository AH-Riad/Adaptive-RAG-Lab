import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.dense_benchmark_index import DenseBenchmarkIndex
from src.evaluation.metrics import RetrievalMetrics
from src.retrievers.benchmark_hybrid_retriever import BenchmarkHybridRetriever
from src.retrievers.score_fusion import ReciprocalRankFusion


def _make_index(tmp_path, embeddings, document_ids):
    embeddings_path = tmp_path / "embeddings.npy"
    metadata_path = tmp_path / "metadata.pkl"
    np.save(embeddings_path, np.asarray(embeddings, dtype=np.float32))
    with metadata_path.open("wb") as file:
        pickle.dump({"document_ids": document_ids}, file)
    return DenseBenchmarkIndex(str(embeddings_path), str(metadata_path)).load()


def test_dense_index_uses_cosine_similarity_for_unnormalized_documents(tmp_path):
    index = _make_index(
        tmp_path,
        [[10.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
        ["long_x", "unit_y", "diagonal", "zero"],
    )
    results = index.search([1.0, 1.0], top_k=4)
    scores = {row["document_id"]: row["score"] for row in results}
    assert scores["diagonal"] == pytest.approx(1.0)
    assert scores["long_x"] == pytest.approx(1.0 / np.sqrt(2.0))
    assert scores["unit_y"] == pytest.approx(1.0 / np.sqrt(2.0))
    assert scores["zero"] == 0.0


def test_dense_index_rejects_zero_or_nonfinite_query(tmp_path):
    index = _make_index(tmp_path, [[1.0, 0.0]], ["doc"])
    with pytest.raises(ValueError, match="cannot be zero"):
        index.search([0.0, 0.0], top_k=1)
    with pytest.raises(ValueError, match="finite"):
        index.search([float("nan"), 1.0], top_k=1)


def test_rrf_uses_ranks_not_raw_score_magnitudes_and_is_deterministic():
    fusion = ReciprocalRankFusion(rank_constant=60)
    results = fusion.fuse(
        dense_ranked_ids=["A", "B", "C"],
        bm25_ranked_ids=["C", "B", "D"],
        dense_scores={"A": 1000.0, "B": 0.01, "C": 0.02},
        bm25_scores={"C": 0.01, "B": 900.0, "D": 0.02},
    )
    assert [row.chunk_id for row in results] == ["C", "B", "A", "D"]
    assert results[0].hybrid_score == pytest.approx(1 / 63 + 1 / 61)
    assert results[0].fusion_method == "rrf"
    assert results[0].dense_rank == 3
    assert results[0].bm25_rank == 1


def test_rrf_rejects_invalid_rank_constant():
    with pytest.raises(ValueError, match="positive integer"):
        ReciprocalRankFusion(rank_constant=0)


class _FakeRetriever:
    def __init__(self, rows):
        self.rows = rows
        self.top_k = len(rows)

    def retrieve(self, query):
        chunks = [
            SimpleNamespace(
                chunk_id=chunk_id,
                text=f"text {chunk_id}",
                score=score,
                metadata={},
            )
            for chunk_id, score in self.rows[:self.top_k]
        ]
        return SimpleNamespace(retrieved_chunks=chunks)


def test_benchmark_hybrid_retriever_integrates_rrf_and_records_provenance():
    dense = _FakeRetriever([("A", 0.99), ("B", 0.10), ("C", 0.20)])
    bm25 = _FakeRetriever([("C", 1.00), ("B", 0.05), ("D", 0.30)])
    hybrid = BenchmarkHybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        top_k=4,
        fusion_method="rrf",
        rrf_k=60,
    )
    result = hybrid.retrieve("example query")
    assert [chunk.chunk_id for chunk in result.retrieved_chunks] == ["C", "B", "A", "D"]
    assert all(chunk.metadata["fusion_method"] == "rrf" for chunk in result.retrieved_chunks)
    assert all(chunk.metadata["score_type"] == "benchmark_hybrid_rrf" for chunk in result.retrieved_chunks)
    assert result.retrieved_chunks[0].metadata["dense_rank"] == 3
    assert result.retrieved_chunks[0].metadata["bm25_rank"] == 1


def test_benchmark_hybrid_retriever_preserves_weighted_compatibility_default():
    dense = _FakeRetriever([("A", 0.9), ("B", 0.2)])
    bm25 = _FakeRetriever([("B", 0.8), ("A", 0.1)])
    hybrid = BenchmarkHybridRetriever(dense, bm25, top_k=2)
    result = hybrid.retrieve("example query")
    assert hybrid.fusion_method == "weighted"
    assert all(chunk.metadata["fusion_method"] == "weighted" for chunk in result.retrieved_chunks)


def test_dense_index_resolves_top_k_boundary_ties_by_stable_index(tmp_path):
    index = _make_index(
        tmp_path,
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        ["doc-c", "doc-a", "doc-b", "doc-z"],
    )

    first = index.search([1.0, 0.0], top_k=2)
    second = index.search([1.0, 0.0], top_k=2)

    assert [row["document_id"] for row in first] == ["doc-a", "doc-b"]
    assert [row["document_id"] for row in second] == ["doc-a", "doc-b"]


def test_dense_index_rejects_duplicate_document_ids(tmp_path):
    embeddings_path = tmp_path / "embeddings.npy"
    metadata_path = tmp_path / "metadata.pkl"
    np.save(embeddings_path, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    with metadata_path.open("wb") as file:
        pickle.dump({"document_ids": ["duplicate", "duplicate"]}, file)

    with pytest.raises(ValueError, match="must be unique"):
        DenseBenchmarkIndex(str(embeddings_path), str(metadata_path)).load()


@pytest.mark.parametrize("invalid_k", [0, -1, 1.5, True, None])
def test_retrieval_metrics_reject_invalid_cutoffs(invalid_k):
    with pytest.raises(ValueError, match="positive integer"):
        RetrievalMetrics.precision_at_k(["d1"], ["d1"], invalid_k)
    with pytest.raises(ValueError, match="positive integer"):
        RetrievalMetrics.recall_at_k(["d1"], ["d1"], invalid_k)
    with pytest.raises(ValueError, match="positive integer"):
        RetrievalMetrics.reciprocal_rank_at_k(["d1"], ["d1"], invalid_k)
    with pytest.raises(ValueError, match="positive integer"):
        RetrievalMetrics.ndcg_at_k(["d1"], {"d1": 1}, invalid_k)


def test_retrieval_metrics_reject_duplicate_ranked_document_ids():
    duplicated = ["d1", "d1"]
    with pytest.raises(ValueError, match="duplicate document IDs"):
        RetrievalMetrics.precision_at_k(duplicated, ["d1"], 2)
    with pytest.raises(ValueError, match="duplicate document IDs"):
        RetrievalMetrics.recall_at_k(duplicated, ["d1"], 2)
    with pytest.raises(ValueError, match="duplicate document IDs"):
        RetrievalMetrics.reciprocal_rank_at_k(duplicated, ["d1"], 2)
    with pytest.raises(ValueError, match="duplicate document IDs"):
        RetrievalMetrics.ndcg_at_k(duplicated, {"d1": 1}, 2)


def test_rrf_rejects_boolean_rank_constant_and_duplicate_ids():
    with pytest.raises(ValueError, match="positive integer"):
        ReciprocalRankFusion(rank_constant=True)

    fusion = ReciprocalRankFusion(rank_constant=60)
    with pytest.raises(ValueError, match="duplicate document ID"):
        fusion.fuse(
            dense_ranked_ids=["A", "A"],
            bm25_ranked_ids=["B"],
        )


def test_benchmark_hybrid_restores_child_top_k():
    dense = _FakeRetriever([("A", 0.9), ("B", 0.8), ("C", 0.7)])
    bm25 = _FakeRetriever([("B", 0.9), ("D", 0.8), ("E", 0.7)])
    dense.top_k = 3
    bm25.top_k = 4

    hybrid = BenchmarkHybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        top_k=2,
        fusion_method="weighted",
    )
    result = hybrid.retrieve("example query")

    assert dense.top_k == 3
    assert bm25.top_k == 4
    assert len(result.retrieved_chunks) == 2


def test_benchmark_hybrid_restores_child_top_k_when_child_retrieval_fails():
    class RaisingRetriever:
        def __init__(self, top_k):
            self.top_k = top_k

        def retrieve(self, query):
            raise RuntimeError("synthetic retrieval failure")

    dense = _FakeRetriever([("A", 0.9)])
    dense.top_k = 7
    bm25 = RaisingRetriever(top_k=9)
    hybrid = BenchmarkHybridRetriever(dense, bm25, top_k=2)

    with pytest.raises(RuntimeError, match="synthetic retrieval failure"):
        hybrid.retrieve("example query")

    assert dense.top_k == 7
    assert bm25.top_k == 9
