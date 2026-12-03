import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.assessment.evidence_features import EvidenceFeatureExtractor
from src.assessment.evidence_target import (
    minimum_evidence_count,
    sufficient_evidence_label,
)
from src.evaluation.beir_benchmark_runner import BEIRBenchmarkRunner
from src.evaluation.evidence_calibration import EvidenceCalibrationAnalyzer
from src.evaluation.evidence_calibrator import EvidenceCalibrator
from src.retrievers.benchmark_hybrid_retriever import BenchmarkHybridRetriever


def _samples_and_labels(feature_names, n_groups=80):
    rng = np.random.default_rng(17)
    samples, labels, groups = [], [], []
    for group_index in range(n_groups):
        label = int(group_index >= n_groups // 2)
        for _ in range(3):
            row = {}
            for feature_index, name in enumerate(feature_names):
                if name == "signal":
                    row[name] = label + float(rng.normal(0, 0.15))
                else:
                    row[name] = float(rng.normal())
            samples.append(row)
            labels.append(label)
            groups.append(f"q{group_index}")
    return samples, labels, groups


def test_calibrator_uses_disjoint_query_groups_and_separate_dev_threshold(tmp_path):
    calibrator = EvidenceCalibrator(feature_names=["signal", "noise"])
    samples, labels, groups = _samples_and_labels(calibrator.feature_names)
    calibrator.fit(samples, labels, groups, random_state=19)

    # Fitting must not tune an operating threshold on its own training data.
    assert calibrator.threshold == pytest.approx(0.5)
    assert calibrator.threshold_selection_split is None
    assert calibrator.training_group_ids
    assert calibrator.calibration_group_ids
    assert calibrator.training_group_ids.isdisjoint(calibrator.calibration_group_ids)
    assert calibrator.training_metadata["split_method"] == "GroupShuffleSplit"
    assert calibrator.training_metadata["calibration_method"].startswith("Platt scaling")
    assert len(calibrator.training_metadata["training_query_group_sha256"]) == 64
    assert len(calibrator.training_metadata["calibration_query_group_sha256"]) == 64

    dev_samples, dev_labels, _ = _samples_and_labels(calibrator.feature_names, n_groups=30)
    threshold_report = calibrator.select_threshold(dev_samples, dev_labels, split="dev")
    probability_report = calibrator.probability_metrics(dev_samples, dev_labels)
    assert threshold_report["threshold"] == calibrator.threshold
    assert threshold_report["sample_count"] == len(dev_labels)
    assert 0.0 <= probability_report["brier_score"] <= 1.0
    assert probability_report["log_loss"] >= 0.0
    assert 0.0 <= probability_report["roc_auc"] <= 1.0
    assert "brier_skill_score" in probability_report

    artifact = tmp_path / "calibrator.json"
    calibrator.save(
        str(artifact),
        dataset="fiqa",
        split="train",
        version="v2",
        metadata={"threshold_selection_split": "dev"},
    )
    loaded = EvidenceCalibrator().load(str(artifact))
    assert loaded.threshold_selection_split == "dev"
    assert loaded.feature_names == ["signal", "noise"]
    assert loaded.predict_probability(dev_samples[0]) == pytest.approx(
        calibrator.predict_probability(dev_samples[0])
    )


def test_calibrator_rejects_insufficient_query_groups():
    calibrator = EvidenceCalibrator(feature_names=["signal"])
    samples, labels, _ = _samples_and_labels(calibrator.feature_names)
    with pytest.raises(ValueError, match="group_ids"):
        calibrator.fit(samples, labels, ["same"])


def test_calibrator_loads_legacy_v1_artifact(tmp_path):
    artifact = tmp_path / "legacy_v1.json"
    artifact.write_text(
        json.dumps({
            "dataset": "fiqa",
            "training_split": "dev",
            "version": "v1",
            "feature_names": ["legacy_feature"],
            "mean": [0.0],
            "scale": [1.0],
            "coefficients": [1.0],
            "intercept": 0.0,
            "threshold": 0.55,
        }),
        encoding="utf-8",
    )
    loaded = EvidenceCalibrator().load(str(artifact))
    assert loaded.threshold == pytest.approx(0.55)
    assert loaded.predict_probability({"legacy_feature": 1.0}) == pytest.approx(
        1.0 / (1.0 + np.exp(-1.0))
    )


def test_sufficient_evidence_target_matches_query_type_rule():
    qrels = {"rel1": 2, "rel2": 1, "zero_grade": 0}
    assert minimum_evidence_count("semantic") == 2
    assert minimum_evidence_count("comparison") == 2
    assert minimum_evidence_count("lexical") == 1
    assert sufficient_evidence_label(["rel1"], qrels, "semantic") == 0
    assert sufficient_evidence_label(["rel1", "rel2"], qrels, "semantic") == 1
    assert sufficient_evidence_label(["rel1", "rel1"], qrels, "semantic") == 0
    assert sufficient_evidence_label(["zero_grade"], qrels, "lexical") == 0


def test_feature_extractor_includes_depth_query_type_and_rank_overlap():
    context = SimpleNamespace(
        retrieval_result=SimpleNamespace(
            retrieved_chunks=[
                SimpleNamespace(score=0.8, metadata={"dense_rank": 1, "bm25_rank": 2}),
                SimpleNamespace(score=0.6, metadata={"dense_rank": 2, "bm25_rank": None}),
            ]
        ),
        retrieval_plan=SimpleNamespace(strategy=SimpleNamespace(value="hybrid"), top_k=8),
        query_analysis={"query_type": "comparison"},
    )
    features = EvidenceFeatureExtractor().extract(context)
    assert features["retrieval_depth"] == 8.0
    assert features["query_type_comparison"] == 1.0
    assert features["strategy_hybrid"] == 1.0
    assert features["dense_bm25_rank_overlap"] == pytest.approx(0.5)
    # The legacy scale-sensitive feature remains available only for old artifacts.
    assert "dense_bm25_agreement" in features


class _FakeRetriever:
    def __init__(self, rows):
        self.rows = rows
        self.top_k = len(rows)

    def retrieve(self, query):
        chunks = [
            SimpleNamespace(chunk_id=doc_id, text=doc_id, score=score, metadata={})
            for doc_id, score in self.rows[: self.top_k]
        ]
        return SimpleNamespace(retrieved_chunks=chunks)


def test_weighted_hybrid_records_rank_overlap_metadata():
    dense = _FakeRetriever([("A", 0.9), ("B", 0.8)])
    bm25 = _FakeRetriever([("B", 0.7), ("C", 0.6)])
    hybrid = BenchmarkHybridRetriever(dense, bm25, top_k=3)
    result = hybrid.retrieve("query")
    by_id = {chunk.chunk_id: chunk for chunk in result.retrieved_chunks}
    assert by_id["B"].metadata["dense_rank"] == 2
    assert by_id["B"].metadata["bm25_rank"] == 1
    assert by_id["A"].metadata["bm25_rank"] is None


def test_cached_hybrid_prefix_fusion_matches_runtime_retrieval():
    dense = _FakeRetriever([("A", 0.99), ("B", 0.80), ("C", 0.60), ("D", 0.40)])
    bm25 = _FakeRetriever([("C", 0.95), ("B", 0.70), ("E", 0.50), ("A", 0.30)])
    dense.top_k = 4
    bm25.top_k = 4
    dense_max = dense.retrieve("query")
    bm25_max = bm25.retrieve("query")

    for fusion_method in ("weighted", "rrf"):
        hybrid = BenchmarkHybridRetriever(
            dense, bm25, top_k=3, fusion_method=fusion_method
        )
        cached = hybrid.fuse_ranked_results(
            dense_max, bm25_max, top_k=3, query="query"
        )
        runtime = hybrid.retrieve("query")
        assert [chunk.chunk_id for chunk in cached.retrieved_chunks] == [
            chunk.chunk_id for chunk in runtime.retrieved_chunks
        ]
        assert [chunk.score for chunk in cached.retrieved_chunks] == pytest.approx(
            [chunk.score for chunk in runtime.retrieved_chunks]
        )


def test_beir_runner_records_qrels_defined_sufficient_evidence(tmp_path):
    query_id = "q1"
    runner = BEIRBenchmarkRunner(
        queries={query_id: "Compare two methods"},
        qrels={query_id: {"d1": 1, "d2": 1}},
        output_dir=tmp_path,
    )

    class FakeEngine:
        def run(self, context):
            context.query_analysis = {"query_type": "comparison"}
            context.retrieval_result = SimpleNamespace(
                retrieved_chunks=[SimpleNamespace(chunk_id="d1")]
            )
            context.decision_report = {
                "initial_strategy": "dense",
                "final_strategy": "dense",
                "initial_top_k": 3,
                "final_top_k": 3,
                "retrieval_attempts": 1,
            }
            context.evidence_result = SimpleNamespace(
                accepted=False,
                acceptance_mode="calibrated_sufficiency_probability",
            )
            return context

    result = runner.evaluate_d2rag(FakeEngine())[0]
    assert result["actual_sufficient_evidence"] == 0
    assert result["qrels_relevant_retrieved_count"] == 1
    assert result["required_evidence_count"] == 2
    assert result["acceptance_mode"] == "calibrated_sufficiency_probability"


def test_calibration_analyzer_prefers_v2_target(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps([
            {
                "system": "D2RAG",
                "evidence_confidence": 0.9,
                "accepted": True,
                "actual_sufficient_evidence": 0,
                "recall_at_5": 1.0,
            }
        ]),
        encoding="utf-8",
    )
    analyzer = EvidenceCalibrationAnalyzer(str(path))
    assert analyzer._actual_relevance(analyzer.results[0]) == 0
    report = analyzer.analyze()
    assert report["brier_score"] == pytest.approx(0.81)
    assert report["log_loss"] > 0.0
