from types import SimpleNamespace

import pytest

from src.evaluation.action_evaluator import ActionEvaluator
from src.evaluation.beir_benchmark_runner import BEIRBenchmarkRunner
from src.evaluation.metrics import RetrievalMetrics
from src.evaluation.topk_action_evaluator import TopKActionEvaluator


class FakeRetriever:
    def __init__(self, ranking, top_k=5):
        self.ranking = list(ranking)
        self.top_k = top_k
        self.requested_depths = []

    def retrieve(self, query):
        self.requested_depths.append(self.top_k)
        chunks = [
            SimpleNamespace(chunk_id=chunk_id)
            for chunk_id in self.ranking[:self.top_k]
        ]
        return SimpleNamespace(retrieved_chunks=chunks)


def _relevance():
    return {
        "d1": 3,
        "d2": 3,
        "d3": 2,
        "d4": 2,
        "d5": 1,
        "d6": 1,
        "d7": 1,
        "d8": 1,
        "d9": 1,
        "d10": 1,
    }


def test_precision_at_k_uses_k_as_denominator_for_short_lists():
    assert RetrievalMetrics.precision_at_k(
        ["d1"], ["d1", "d2", "d3"], 10
    ) == pytest.approx(0.1)


def test_strategy_actions_use_fixed_ndcg_at_10_and_preserve_state_depth():
    relevance = _relevance()
    ranking = list(relevance)
    retrievers = {
        name: FakeRetriever(ranking, top_k=7)
        for name in ("dense", "bm25", "hybrid")
    }
    evaluator = ActionEvaluator(retrievers)

    rows = evaluator.evaluate_strategy_actions(
        query="example",
        relevant_scores=relevance,
        query_type="factual",
        current_strategy="dense",
        top_k=3,
    )

    assert all(row["evaluation_cutoff"] == 10 for row in rows)
    assert all(row["retrieval_depth"] == 3 for row in rows)
    assert all(row["ndcg_at_10"] == pytest.approx(
        RetrievalMetrics.ndcg_at_k(ranking[:3], relevance, 10)
    ) for row in rows)
    assert all(row["utility"] == row["ndcg_at_10"] for row in rows)
    assert all(row["ndcg_at_k"] == pytest.approx(
        RetrievalMetrics.ndcg_at_k(ranking[:3], relevance, 3)
    ) for row in rows)
    assert all(retriever.top_k == 7 for retriever in retrievers.values())


def test_topk_actions_compare_all_depths_at_fixed_ndcg_10():
    relevance = _relevance()
    ranking = list(relevance)
    retriever = FakeRetriever(ranking, top_k=6)
    evaluator = TopKActionEvaluator(
        {"dense": retriever},
        candidate_top_k=(3, 5, 10),
        cost_weight=0.0,
    )

    rows = evaluator.evaluate_query(
        query="example",
        relevant_scores=relevance,
        current_strategy="dense",
        current_top_k=3,
    )

    assert [row["top_k"] for row in rows] == [3, 5, 10]
    assert all(row["evaluation_cutoff"] == 10 for row in rows)
    for row in rows:
        expected = RetrievalMetrics.ndcg_at_k(
            ranking[:row["top_k"]], relevance, 10
        )
        assert row["ndcg_at_10"] == pytest.approx(expected)
        assert row["utility"] == pytest.approx(expected)
    assert rows[0]["ndcg_at_k"] == pytest.approx(
        RetrievalMetrics.ndcg_at_k(ranking[:3], relevance, 3)
    )
    assert retriever.top_k == 6


def test_beir_runner_adds_at_10_and_preserves_at_5_metrics(tmp_path):
    relevance = _relevance()
    ranking = list(relevance)
    retriever = FakeRetriever(ranking, top_k=5)
    runner = BEIRBenchmarkRunner(
        queries={"q1": "example"},
        qrels={"q1": relevance},
        output_dir=tmp_path,
    )

    rows = runner.evaluate_retriever("dense", retriever)
    row = rows[0]

    assert retriever.top_k == 5
    assert retriever.requested_depths == [10]
    assert row["initial_top_k"] == 10
    assert row["final_top_k"] == 10
    assert row["primary_metric"] == "ndcg_at_10"
    assert row["primary_cutoff"] == 10
    for metric in (
        "precision_at_5", "recall_at_5", "mrr_at_5", "ndcg_at_5",
        "precision_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10",
    ):
        assert metric in row

    summary = runner.summarize(rows)["dense"]
    assert summary["primary_metric"] == "ndcg_at_10"
    assert summary["ndcg_at_10"] == pytest.approx(row["ndcg_at_10"])
    assert "ndcg_at_5" in summary


def test_beir_runner_rejects_nonpositive_fixed_baseline_depth(tmp_path):
    with pytest.raises(ValueError, match="positive integer"):
        BEIRBenchmarkRunner(
            queries={}, qrels={}, output_dir=tmp_path,
            fixed_baseline_top_k=0,
        )


def test_topk_evaluator_preserves_negative_recall_deltas():
    relevance = {"relevant": 1}

    class NonMonotonicRetriever:
        def __init__(self):
            self.top_k = 3

        def retrieve(self, query):
            if self.top_k == 3:
                ranking = ["relevant", "other-1", "other-2"]
            else:
                ranking = ["other-1", "other-2", "other-3", "other-4", "other-5"]
            return SimpleNamespace(
                retrieved_chunks=[
                    SimpleNamespace(chunk_id=chunk_id)
                    for chunk_id in ranking[:self.top_k]
                ]
            )

    retriever = NonMonotonicRetriever()
    evaluator = TopKActionEvaluator(
        {"dense": retriever},
        candidate_top_k=(3, 5),
        cost_weight=0.0,
    )
    rows = evaluator.evaluate_query(
        query="example",
        relevant_scores=relevance,
        current_strategy="dense",
        current_top_k=3,
    )

    expanded = next(row for row in rows if row["top_k"] == 5)
    assert expanded["incremental_recall"] == pytest.approx(-1.0)
    assert expanded["incremental_recall_at_10"] == pytest.approx(-1.0)
    assert retriever.top_k == 3
