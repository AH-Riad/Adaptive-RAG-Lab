import hashlib
from pathlib import Path
from statistics import mean

from src.core.component import Component
from src.assessment.evidence_result import EvidenceResult
from src.assessment.evidence_features import EvidenceFeatureExtractor
from src.assessment.evidence_target import minimum_evidence_count
from src.evaluation.evidence_calibrator import EvidenceCalibrator


class EvidenceAssessor(Component):
    """Assess whether the current ranking is likely to contain sufficient evidence.

    With a validated v2 artifact, the development-selected probability threshold
    is the sole acceptance gate. The classifier is trained against the shared
    BEIR-qrels sufficiency target, so a second raw-score relevance gate would
    silently change that target at runtime.

    Without a calibrated artifact, the legacy heuristic dual gate remains
    available for local demos and backwards-compatible unit tests.
    """

    def __init__(
        self,
        relevance_threshold: float = 0.45,
        acceptance_threshold: float = 0.55,
        calibrated_model_path: str | None = None,
        require_calibrated_model: bool = False,
    ):
        if not 0.0 <= float(relevance_threshold) <= 1.0:
            raise ValueError("relevance_threshold must be within [0, 1].")
        if not 0.0 <= float(acceptance_threshold) <= 1.0:
            raise ValueError("acceptance_threshold must be within [0, 1].")

        self.relevance_threshold = float(relevance_threshold)
        self.acceptance_threshold = float(acceptance_threshold)
        self.feature_extractor = EvidenceFeatureExtractor()
        self.calibrator = None
        self.calibrated_threshold = None
        self.calibrator_path = (
            str(calibrated_model_path) if calibrated_model_path else None
        )
        self.calibrator_sha256 = None
        self.calibrator_provenance = {}
        self.require_calibrated_model = bool(require_calibrated_model)

        if self.require_calibrated_model and not self.calibrator_path:
            raise ValueError(
                "A calibrated_model_path is required when "
                "require_calibrated_model=True."
            )

        if self.calibrator_path:
            path = Path(self.calibrator_path)
            if not path.is_file():
                if self.require_calibrated_model:
                    raise FileNotFoundError(
                        f"Required evidence calibrator not found: {path}"
                    )
            else:
                self.calibrator = EvidenceCalibrator().load(str(path))
                if self.require_calibrated_model:
                    self._validate_research_calibrator()

                self.calibrated_threshold = float(self.calibrator.threshold)
                self.calibrator_sha256 = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                # A v2 artifact's threshold was selected on the development
                # split and is the frozen operating point for runtime use.
                if self.calibrator.version == "v2":
                    self.acceptance_threshold = self.calibrated_threshold

                self.calibrator_provenance = {
                    "path": path.as_posix(),
                    "sha256": self.calibrator_sha256,
                    "dataset": self.calibrator.dataset,
                    "training_split": self.calibrator.training_split,
                    "version": self.calibrator.version,
                    "schema_version": self.calibrator.schema_version,
                    "threshold": self.calibrated_threshold,
                    "threshold_selection_split": (
                        self.calibrator.threshold_selection_split
                    ),
                    "feature_names": list(self.calibrator.feature_names),
                }

    def _validate_research_calibrator(self):
        calibrator = self.calibrator
        if calibrator is None:
            raise RuntimeError("No evidence calibrator was loaded.")

        if calibrator.dataset != "fiqa":
            raise ValueError(
                "Research runtime requires a FiQA evidence calibrator."
            )
        if calibrator.training_split != "train":
            raise ValueError(
                "Research runtime requires a calibrator fitted on FiQA train."
            )
        if calibrator.version != "v2" or calibrator.schema_version != 2:
            raise ValueError(
                "Research runtime requires evidence calibrator artifact v2/schema 2."
            )
        if calibrator.threshold_selection_split != "dev":
            raise ValueError(
                "Evidence calibrator threshold must be selected on FiQA dev."
            )
        if calibrator.feature_names != EvidenceFeatureExtractor.FEATURE_NAMES:
            raise ValueError(
                "Evidence calibrator feature schema does not match runtime."
            )

        training = calibrator.training_metadata
        metadata = calibrator.artifact_metadata
        if training.get("split_method") != "GroupShuffleSplit":
            raise ValueError(
                "Evidence calibrator must use query-group-separated fitting."
            )
        if not str(training.get("calibration_method", "")).startswith(
            "Platt scaling"
        ):
            raise ValueError(
                "Evidence calibrator must use held-out query-group Platt scaling."
            )
        if int(training.get("query_group_count", 0)) < 1:
            raise ValueError("Evidence calibrator has no training query groups.")
        if int(training.get("calibration_query_group_count", 0)) < 1:
            raise ValueError("Evidence calibrator has no calibration query groups.")
        if (
            training.get("training_query_group_sha256")
            == training.get("calibration_query_group_sha256")
        ):
            raise ValueError(
                "Evidence calibrator training and calibration groups are not disjoint."
            )
        if metadata.get("query_grouping_key") != "BEIR query_id":
            raise ValueError(
                "Evidence calibrator must record BEIR query_id grouping."
            )
        if metadata.get("threshold_selection_split") != "dev":
            raise ValueError(
                "Evidence calibrator metadata does not confirm dev threshold selection."
            )

    def _minimum_evidence_count(self, context):
        query_analysis = getattr(context, "query_analysis", None) or {}
        query_type = query_analysis.get("query_type", "ambiguous")
        return minimum_evidence_count(query_type)

    def _calculate_heuristic_confidence(self, scores):
        top_scores = sorted(scores, reverse=True)[: min(3, len(scores))]
        top_evidence_score = mean(top_scores)
        relevant_count = sum(
            score >= self.relevance_threshold for score in scores
        )
        coverage = relevant_count / len(scores)
        return 0.60 * top_evidence_score + 0.40 * coverage

    def run(self, context):
        retrieval_result = context.retrieval_result
        if retrieval_result is None:
            raise RuntimeError(
                "Evidence assessment requires retrieval results."
            )

        chunks = retrieval_result.retrieved_chunks
        if not chunks:
            context.evidence_result = EvidenceResult(
                accepted=False,
                confidence=0.0,
                average_score=0.0,
                coverage=0.0,
                retrieved_count=0,
                relevant_count=0,
                threshold=self.acceptance_threshold,
                reasons=["No evidence was retrieved."],
                recommendations=[
                    "Increase Top-K.",
                    "Change retrieval strategy.",
                    "Rewrite the query.",
                ],
                acceptance_mode="no_evidence",
            )
            context.add_event("evidence_assessment_completed")
            return context

        scores = [float(chunk.score) for chunk in chunks]
        average_score = mean(scores)
        relevant_count = sum(
            score >= self.relevance_threshold for score in scores
        )
        retrieved_count = len(scores)
        coverage = relevant_count / retrieved_count

        features = self.feature_extractor.extract(context)

        if self.calibrator is not None:
            confidence = self.calibrator.predict_probability(features)
            if self.calibrator.version == "v2":
                acceptance_mode = "calibrated_sufficiency_probability"
                accepted = confidence >= self.acceptance_threshold
                evidence_count_passed = None
            else:
                # Preserve the historical v1 decision rule for explicit
                # legacy artifact use. Research runtime requires v2.
                acceptance_mode = "legacy_v1_calibrated_dual_gate"
                evidence_count_passed = (
                    relevant_count >= self._minimum_evidence_count(context)
                )
                accepted = (
                    confidence >= self.acceptance_threshold
                    and evidence_count_passed
                )
        else:
            confidence = self._calculate_heuristic_confidence(scores)
            acceptance_mode = "heuristic_dual_gate"
            evidence_count_passed = (
                relevant_count >= self._minimum_evidence_count(context)
            )
            accepted = (
                confidence >= self.acceptance_threshold
                and evidence_count_passed
            )

        reasons = []
        recommendations = []

        if accepted:
            reasons.append(
                "Evidence sufficiency probability passed the configured "
                f"{acceptance_mode} threshold ({self.acceptance_threshold:.4f})."
            )
        else:
            reasons.append(
                "Evidence did not satisfy the D²RAG acceptance criterion."
            )
            if confidence < self.acceptance_threshold:
                reasons.append(
                    "Evidence sufficiency probability was below the operating "
                    f"threshold ({self.acceptance_threshold:.4f})."
                )
                recommendations.append(
                    "Consider changing retrieval strategy or increasing Top-K."
                )
            if evidence_count_passed is False:
                reasons.append(
                    "The heuristic relevant-evidence count was below the "
                    "minimum required for this query type."
                )
                recommendations.append(
                    "Retrieve additional evidence appropriate for the query type."
                )
            if coverage < 0.50:
                recommendations.append(
                    "Inspect evidence coverage and consider another retrieval action."
                )

        context.evidence_result = EvidenceResult(
            accepted=accepted,
            confidence=confidence,
            average_score=average_score,
            coverage=coverage,
            retrieved_count=retrieved_count,
            relevant_count=relevant_count,
            threshold=self.acceptance_threshold,
            reasons=reasons,
            recommendations=recommendations,
            acceptance_mode=acceptance_mode,
        )
        context.add_event("evidence_assessment_completed")
        return context
