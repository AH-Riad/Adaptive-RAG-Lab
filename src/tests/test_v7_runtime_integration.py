import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.adaptation.adaptive_retrieval_orchestrator import (
    AdaptiveRetrievalOrchestrator,
)
from src.adaptation.feedback_controller import FeedbackController


REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = (
    REPO_ROOT
    / "results"
    / "logs"
    / "fiqa_dev_action_policy_v7.json"
)


class FakeContext:
    def __init__(self):
        self.decision_report = {}
        self.events = []
        self.query_analysis = {}

    def add_event(self, event):
        self.events.append(event)


class FakeDecisionEngine:
    def run(self, context):
        context.retrieval_plan = SimpleNamespace(
            strategy=SimpleNamespace(value="dense"),
            top_k=5,
            policy_results={},
            decision_trace=[],
        )
        return context


class FakeRetriever:
    def __init__(self):
        self.top_k = 5

    def run(self, context):
        context.retrieval_result = SimpleNamespace(
            retrieved_chunks=[
                SimpleNamespace(chunk_id=f"doc-{index}")
                for index in range(5)
            ]
        )
        return context


class FakeEvidenceAssessor:
    def run(self, context):
        context.evidence_result = SimpleNamespace(
            confidence=0.90,
            accepted=True,
            retrieved_count=5,
        )
        return context


def test_default_orchestrator_loads_v7_and_records_provenance(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)

    orchestrator = AdaptiveRetrievalOrchestrator(
        adaptive_retriever=FakeRetriever(),
        decision_engine=FakeDecisionEngine(),
        evidence_assessor=FakeEvidenceAssessor(),
    )

    assert orchestrator.feedback_controller.policy_version == "v7"
    assert orchestrator.feedback_controller.policy_path == Path(
        "results/logs/fiqa_dev_action_policy_v7.json"
    )

    context = orchestrator.run(FakeContext())
    provenance = context.decision_report["feedback_policy"]

    assert provenance["controller_version"] == "v7"
    assert provenance["policy_version"] == "v7"
    assert Path(provenance["policy_path"].replace("\\", "/")) == Path(
        "results/logs/fiqa_dev_action_policy_v7.json"
    )
    assert len(provenance["policy_sha256"]) == 64
    assert context.decision_report["adaptive_retrieval_status"] == "accepted"


def test_v7_controller_rejects_legacy_policy(tmp_path):
    policy_path = tmp_path / "legacy_policy.json"
    policy_path.write_text(
        json.dumps({"version": "v5.1"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Policy version mismatch"):
        FeedbackController(
            str(policy_path),
            expected_policy_version="v7",
        )


def test_v7_controller_fails_if_policy_is_missing(tmp_path):
    policy_path = tmp_path / "missing_policy.json"

    with pytest.raises(FileNotFoundError, match="Required v7 policy"):
        FeedbackController(
            str(policy_path),
            expected_policy_version="v7",
        )


def test_v7_controller_rejects_incomplete_policy(tmp_path):
    payload = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    payload.pop("combined_backoff_diagnosis")
    policy_path = tmp_path / "incomplete_policy.json"
    policy_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required sections"):
        FeedbackController(
            str(policy_path),
            expected_policy_version="v7",
        )


def test_backoff_support_uses_selected_action_count():
    controller = FeedbackController(
        str(POLICY_PATH),
        expected_policy_version="v7",
    )
    record = {
        "samples": 300,
        "selected_action": "switch_to_hybrid",
        "candidates": {
            "switch_to_hybrid": {"count": 19},
        },
    }

    assert controller._record_is_supported(record, 20) is False

    record["candidates"]["switch_to_hybrid"]["count"] = 20
    assert controller._record_is_supported(record, 20) is True


def test_backoff_support_rejects_missing_selected_candidate():
    controller = FeedbackController(
        str(POLICY_PATH),
        expected_policy_version="v7",
    )
    record = {
        "samples": 300,
        "selected_action": "switch_to_hybrid",
        "candidates": {
            "keep": {"count": 300},
        },
    }

    assert controller._record_is_supported(record, 20) is False


def test_non_keep_action_requires_policy_eligibility():
    controller = FeedbackController(
        str(POLICY_PATH),
        expected_policy_version="v7",
    )
    record = {
        "selected_action": "switch_to_hybrid",
        "policy_eligible": False,
        "candidates": {
            "switch_to_hybrid": {
                "count": 12,
                "average_gain": 0.10,
                "average_utility": 0.50,
                "win_rate": 0.80,
                "harm_rate": 0.10,
            },
        },
    }

    assert controller._policy_candidate(
        (record, "exact"),
        current_strategy="dense",
        current_top_k=5,
    ) is None

    record["policy_eligible"] = True
    assert controller._policy_candidate(
        (record, "exact"),
        current_strategy="dense",
        current_top_k=5,
    ) is not None
