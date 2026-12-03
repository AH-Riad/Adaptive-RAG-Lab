import json
from types import SimpleNamespace

import pytest

from src.adaptation.feedback_controller import FeedbackController
from src.adaptation.adaptive_retrieval_orchestrator import AdaptiveRetrievalOrchestrator
from src.assessment.evidence_assessor import EvidenceAssessor
from src.assessment.evidence_features import EvidenceFeatureExtractor
from src.assessment.evidence_result import EvidenceResult
from src.core.adaptive_context import AdaptiveContext
from src.core import RetrievedChunk
from src.evaluation.action_policy_builder_v7 import DiagnosisFirstActionPolicyBuilder
from src.planning.decision_types import RetrievalStrategy
from src.planning.retrieval_plan import RetrievalPlan
from src.retrievers.retrieval_result import RetrievalResult


def _write_v2_calibrator(path, threshold=0.42):
    feature_names = list(EvidenceFeatureExtractor.FEATURE_NAMES)
    count = len(feature_names)
    artifact = {
        "schema_version": 2,
        "dataset": "fiqa",
        "training_split": "train",
        "version": "v2",
        "feature_names": feature_names,
        "mean": [0.0] * count,
        "scale": [1.0] * count,
        "coefficients": [0.0] * count,
        "intercept": 0.0,
        "calibration_method": "Platt scaling on held-out query groups",
        "calibration_slope": 1.0,
        "calibration_intercept": 0.0,
        "threshold": threshold,
        "threshold_selection_split": "dev",
        "threshold_metrics": {"objective": "f1", "threshold": threshold},
        "training_metadata": {
            "split_method": "GroupShuffleSplit",
            "calibration_method": "Platt scaling on held-out query groups",
            "query_group_count": 10,
            "calibration_query_group_count": 3,
            "training_query_group_sha256": "a" * 64,
            "calibration_query_group_sha256": "b" * 64,
        },
        "metadata": {
            "query_grouping_key": "BEIR query_id",
            "threshold_selection_split": "dev",
        },
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return artifact


def _context(strategy="dense", query_type="semantic", scores=(0.1,)):
    context = AdaptiveContext(query="test query")
    context.query_analysis = {"query_type": query_type}
    context.retrieval_plan = RetrievalPlan(
        strategy=RetrievalStrategy(strategy),
        top_k=5,
        chunk_size=0,
        chunk_overlap=0,
    )
    context.retrieval_result = RetrievalResult(
        query="test query",
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=f"d{index}",
                text="document",
                score=float(score),
                metadata={},
            )
            for index, score in enumerate(scores)
        ],
    )
    return context


def test_v2_assessor_uses_development_selected_threshold_without_second_score_gate(tmp_path):
    artifact_path = tmp_path / "fiqa_train_evidence_calibrator_v2.json"
    _write_v2_calibrator(artifact_path, threshold=0.42)

    assessor = EvidenceAssessor(
        calibrated_model_path=str(artifact_path),
        require_calibrated_model=True,
    )
    context = _context(strategy="dense", scores=(0.10,))
    context = assessor.run(context)

    assert assessor.acceptance_threshold == pytest.approx(0.42)
    assert context.evidence_result.confidence == pytest.approx(0.5)
    # The qrels-trained classifier is the calibrated sufficiency gate. A
    # separate raw-score count gate would redefine the training target.
    assert context.evidence_result.relevant_count == 0
    assert context.evidence_result.accepted is True
    assert context.evidence_result.acceptance_mode == (
        "calibrated_sufficiency_probability"
    )
    assert assessor.calibrator_provenance["version"] == "v2"
    assert len(assessor.calibrator_sha256) == 64


def test_research_assessor_fails_fast_when_v2_artifact_is_missing(tmp_path):
    missing = tmp_path / "missing_v2.json"
    with pytest.raises(FileNotFoundError, match="Required evidence calibrator"):
        EvidenceAssessor(
            calibrated_model_path=str(missing),
            require_calibrated_model=True,
        )


def test_research_assessor_rejects_v1_artifact(tmp_path):
    artifact_path = tmp_path / "legacy.json"
    artifact = _write_v2_calibrator(artifact_path)
    artifact["version"] = "v1"
    artifact["training_split"] = "dev"
    artifact["schema_version"] = 1
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="fitted on FiQA train"):
        EvidenceAssessor(
            calibrated_model_path=str(artifact_path),
            require_calibrated_model=True,
        )


def test_heuristic_assessor_remains_backward_compatible():
    context = _context(query_type="semantic", scores=(0.95, 0.90))
    context = EvidenceAssessor().run(context)
    assert context.evidence_result.acceptance_mode == "heuristic_dual_gate"
    assert context.evidence_result.threshold == pytest.approx(0.55)


def test_evidence_result_serializes_acceptance_mode():
    result = EvidenceResult(
        accepted=False,
        confidence=0.2,
        average_score=0.2,
        coverage=0.0,
        retrieved_count=1,
        relevant_count=0,
        threshold=0.4,
        acceptance_mode="calibrated_sufficiency_probability",
    )
    assert result.to_dict()["acceptance_mode"] == (
        "calibrated_sufficiency_probability"
    )


def test_runtime_diagnosis_uses_rank_overlap_not_legacy_score_agreement(tmp_path):
    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}", encoding="utf-8")
    controller = FeedbackController(str(policy_path))

    context = _context(strategy="hybrid", query_type="technical", scores=(0.8, 0.7))
    context.evidence_result = SimpleNamespace(
        retrieved_count=5,
        coverage=0.9,
    )
    diagnosis, _ = controller._diagnose(
        context,
        {
            "dense_bm25_rank_overlap": 0.20,
            "dense_bm25_agreement": 0.99,
            "top1_score": 0.8,
            "top1_top2_gap": 0.1,
        },
        confidence=0.9,
    )
    assert diagnosis == "retrieval_disagreement"

    dense_context = _context(strategy="dense", query_type="technical", scores=(0.8, 0.7))
    dense_context.evidence_result = context.evidence_result
    dense_diagnosis, _ = controller._diagnose(
        dense_context,
        {
            "dense_bm25_rank_overlap": 0.0,
            "dense_bm25_agreement": 0.01,
            "top1_score": 0.8,
            "top1_top2_gap": 0.1,
        },
        confidence=0.9,
    )
    assert dense_diagnosis != "retrieval_disagreement"


def test_policy_builder_uses_same_rank_overlap_diagnosis():
    evidence = SimpleNamespace(retrieved_count=5, coverage=0.9)
    diagnosis, _ = DiagnosisFirstActionPolicyBuilder._diagnose(
        query_type="technical",
        strategy="hybrid",
        top_k=5,
        evidence=evidence,
        features={
            "dense_bm25_rank_overlap": 0.20,
            "dense_bm25_agreement": 0.99,
            "top1_score": 0.8,
            "top1_top2_gap": 0.1,
        },
        confidence=0.9,
    )
    assert diagnosis == "retrieval_disagreement"



def test_runtime_and_builder_use_scale_normalized_rank_gap(tmp_path):
    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}", encoding="utf-8")
    controller = FeedbackController(str(policy_path))
    evidence = SimpleNamespace(retrieved_count=5, coverage=0.01)

    def diagnose(gap, std):
        context = _context(strategy="dense", query_type="technical")
        context.evidence_result = evidence
        return controller._diagnose(
            context,
            {
                "dense_bm25_rank_overlap": 0.0,
                "top1_top2_gap": gap,
                "score_std": std,
            },
            confidence=0.8,
        )[0]

    assert diagnose(0.01, 0.05) == "ranking_uncertainty"
    assert diagnose(0.10, 0.50) == "ranking_uncertainty"

    builder_diagnoses = []
    for gap, std in ((0.01, 0.05), (0.10, 0.50)):
        diagnosis, _ = DiagnosisFirstActionPolicyBuilder._diagnose(
            query_type="technical",
            strategy="dense",
            top_k=5,
            evidence=evidence,
            features={
                "top1_top2_gap": gap,
                "score_std": std,
            },
            confidence=0.8,
        )
        builder_diagnoses.append(diagnosis)

    assert builder_diagnoses == [
        "ranking_uncertainty",
        "ranking_uncertainty",
    ]



def test_orchestrator_rejects_v7_policy_built_with_different_calibrator():
    assessor = SimpleNamespace(
        calibrator_sha256="a" * 64,
        calibrator_provenance={"version": "v2"},
    )
    controller = SimpleNamespace(
        policy={
            "evidence_calibrator": {
                "version": "v2",
                "sha256": "b" * 64,
            }
        }
    )

    with pytest.raises(RuntimeError, match="different evidence calibrator"):
        AdaptiveRetrievalOrchestrator(
            adaptive_retriever=None,
            evidence_assessor=assessor,
            feedback_controller=controller,
        )


def test_orchestrator_accepts_matching_v7_calibrator_provenance():
    digest = "a" * 64
    assessor = SimpleNamespace(
        calibrator_sha256=digest,
        calibrator_provenance={"version": "v2", "sha256": digest},
    )
    controller = SimpleNamespace(
        policy={
            "evidence_calibrator": {
                "version": "v2",
                "sha256": digest,
            }
        }
    )

    orchestrator = AdaptiveRetrievalOrchestrator(
        adaptive_retriever=None,
        evidence_assessor=assessor,
        feedback_controller=controller,
    )
    assert orchestrator.feedback_controller is controller
