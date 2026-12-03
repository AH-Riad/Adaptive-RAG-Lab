"""Query-group-aware evidence probability model and operating threshold."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from src.assessment.evidence_features import EvidenceFeatureExtractor


class EvidenceCalibrator:
    ARTIFACT_SCHEMA_VERSION = 2

    def __init__(self, feature_names=None):
        self.feature_names = list(
            feature_names if feature_names is not None else EvidenceFeatureExtractor.FEATURE_NAMES
        )
        self.model = None
        self.mean = None
        self.scale = None
        self.calibration_slope = 1.0
        self.calibration_intercept = 0.0
        self.threshold = 0.5
        self.threshold_selection_split = None
        self.threshold_metrics = None
        self.training_metadata = {}
        self.artifact_metadata = {}
        self.dataset = None
        self.training_split = None
        self.version = None
        self.schema_version = None
        self.training_group_ids = set()
        self.calibration_group_ids = set()

    def _matrix(self, samples):
        if not samples:
            raise ValueError("Evidence calibration requires at least one sample.")
        try:
            matrix = np.asarray(
                [[sample[name] for name in self.feature_names] for sample in samples],
                dtype=np.float64,
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("Calibration samples are missing required features.") from exc
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError("Calibration feature matrix has an invalid shape.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Calibration features must contain only finite values.")
        return matrix

    @staticmethod
    def _labels(labels, expected_length):
        y = np.asarray(labels)
        if y.ndim != 1 or len(y) != expected_length:
            raise ValueError("Calibration labels must be a 1D array matching samples.")
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Evidence calibration labels must be binary (0 or 1).")
        y = y.astype(np.int32)
        if len(np.unique(y)) != 2:
            raise ValueError("Evidence calibration requires both target classes.")
        return y

    def fit(
        self,
        samples,
        labels,
        group_ids,
        calibration_fraction=0.20,
        random_state=42,
    ):
        """Fit on one group partition and Platt-calibrate on held-out groups.

        Samples generated from the same query must share a group ID. The held-out
        groups are never used to fit the base classifier.
        """
        X = self._matrix(samples)
        y = self._labels(labels, len(X))
        groups = np.asarray(group_ids, dtype=object)
        if groups.ndim != 1 or len(groups) != len(X):
            raise ValueError("group_ids must be a 1D array matching samples.")
        if any(group is None or str(group) == "" for group in groups):
            raise ValueError("group_ids must contain non-empty query identifiers.")
        unique_groups = np.unique(groups)
        if len(unique_groups) < 5:
            raise ValueError("At least five unique query groups are required for grouped calibration.")
        if not 0.05 <= float(calibration_fraction) <= 0.5:
            raise ValueError("calibration_fraction must be between 0.05 and 0.50.")

        splitter = GroupShuffleSplit(
            n_splits=100,
            test_size=float(calibration_fraction),
            random_state=int(random_state),
        )
        selected_split = None
        for train_indices, calibration_indices in splitter.split(X, y, groups):
            if (
                len(np.unique(y[train_indices])) == 2
                and len(np.unique(y[calibration_indices])) == 2
            ):
                selected_split = (train_indices, calibration_indices)
                break
        if selected_split is None:
            raise ValueError(
                "Could not create a query-group holdout containing both labels; "
                "inspect the query-level class distribution."
            )

        train_indices, calibration_indices = selected_split
        X_train, X_calibration = X[train_indices], X[calibration_indices]
        y_train, y_calibration = y[train_indices], y[calibration_indices]

        self.mean = X_train.mean(axis=0)
        self.scale = X_train.std(axis=0)
        self.scale[self.scale == 0.0] = 1.0
        X_train_scaled = (X_train - self.mean) / self.scale
        X_calibration_scaled = (X_calibration - self.mean) / self.scale

        # No class reweighting: class_weight='balanced' distorts the posterior
        # probabilities that this model is intended to estimate.
        self.model = LogisticRegression(
            max_iter=2000,
            class_weight=None,
            random_state=int(random_state),
        )
        self.model.fit(X_train_scaled, y_train)

        calibration_logits = self.model.decision_function(X_calibration_scaled).reshape(-1, 1)
        platt = LogisticRegression(
            C=1e6,
            max_iter=2000,
            class_weight=None,
            random_state=int(random_state),
        )
        platt.fit(calibration_logits, y_calibration)
        self.calibration_slope = float(platt.coef_[0, 0])
        self.calibration_intercept = float(platt.intercept_[0])

        self.threshold = 0.5
        self.threshold_selection_split = None
        self.threshold_metrics = None
        self.training_group_ids = set(groups[train_indices].tolist())
        self.calibration_group_ids = set(groups[calibration_indices].tolist())
        training_group_digest = hashlib.sha256(
            "\n".join(sorted(self.training_group_ids)).encode("utf-8")
        ).hexdigest()
        calibration_group_digest = hashlib.sha256(
            "\n".join(sorted(self.calibration_group_ids)).encode("utf-8")
        ).hexdigest()
        if self.training_group_ids & self.calibration_group_ids:
            raise RuntimeError("Query-group leakage detected in calibration split.")

        self.training_metadata = {
            "sample_count": int(len(train_indices)),
            "query_group_count": int(len(self.training_group_ids)),
            "positive_rate": float(np.mean(y_train)),
            "calibration_sample_count": int(len(calibration_indices)),
            "calibration_query_group_count": int(len(self.calibration_group_ids)),
            "training_query_group_sha256": training_group_digest,
            "calibration_query_group_sha256": calibration_group_digest,
            "calibration_positive_rate": float(np.mean(y_calibration)),
            "split_method": "GroupShuffleSplit",
            "calibration_method": "Platt scaling on held-out query groups",
            "random_state": int(random_state),
            "calibration_fraction": float(calibration_fraction),
        }
        return self

    def _raw_logits(self, samples):
        if self.model is None:
            raise RuntimeError("EvidenceCalibrator has not been fitted or loaded.")
        X = self._matrix(samples)
        X_scaled = (X - self.mean) / self.scale
        return self.model.decision_function(X_scaled)

    def predict_probability(self, features):
        logits = self._raw_logits([features])
        calibrated_logit = self.calibration_slope * float(logits[0]) + self.calibration_intercept
        calibrated_logit = float(np.clip(calibrated_logit, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-calibrated_logit)))

    def predict_probabilities(self, samples):
        logits = self._raw_logits(samples)
        calibrated_logits = np.clip(
            self.calibration_slope * logits + self.calibration_intercept,
            -60.0,
            60.0,
        )
        return 1.0 / (1.0 + np.exp(-calibrated_logits))

    def select_threshold(self, samples, labels, split="dev", objective="f1"):
        if objective != "f1":
            raise ValueError("Only the predeclared 'f1' threshold objective is supported.")
        probabilities = self.predict_probabilities(samples)
        y = self._labels(labels, len(probabilities))
        candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
        best = None
        for threshold in candidates:
            predictions = probabilities >= threshold
            tp = int(np.sum(predictions & (y == 1)))
            fp = int(np.sum(predictions & (y == 0)))
            fn = int(np.sum((~predictions) & (y == 1)))
            tn = int(np.sum((~predictions) & (y == 0)))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            candidate = (f1, precision, float(threshold), recall, tp, fp, tn, fn)
            if best is None or candidate[:3] > best[:3]:
                best = candidate

        f1, precision, threshold, recall, tp, fp, tn, fn = best
        self.threshold = threshold
        self.threshold_selection_split = str(split)
        self.threshold_metrics = {
            "objective": objective,
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "sample_count": int(len(y)),
            "positive_rate": float(np.mean(y)),
        }
        return dict(self.threshold_metrics)

    def probability_metrics(
        self, samples, labels, number_of_bins=10, baseline_probability=None
    ):
        if (
            isinstance(number_of_bins, bool)
            or not isinstance(number_of_bins, (int, np.integer))
            or number_of_bins < 1
        ):
            raise ValueError("number_of_bins must be a positive integer.")
        probabilities = np.clip(self.predict_probabilities(samples), 1e-12, 1.0 - 1e-12)
        y = self._labels(labels, len(probabilities))
        brier = float(np.mean((probabilities - y) ** 2))
        log_loss = float(-np.mean(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities)))
        baseline_probability = (
            float(np.mean(y))
            if baseline_probability is None
            else float(baseline_probability)
        )
        if not np.isfinite(baseline_probability) or not 0.0 <= baseline_probability <= 1.0:
            raise ValueError("baseline_probability must be finite and within [0, 1].")
        baseline_probability = float(np.clip(baseline_probability, 1e-12, 1.0 - 1e-12))
        baseline_brier = float(np.mean((baseline_probability - y) ** 2))
        baseline_log_loss = float(
            -np.mean(
                y * np.log(baseline_probability)
                + (1 - y) * np.log(1.0 - baseline_probability)
            )
        )
        ece = 0.0
        bins = []
        for index in range(int(number_of_bins)):
            lower = index / number_of_bins
            upper = (index + 1) / number_of_bins
            mask = (
                (probabilities >= lower)
                & ((probabilities <= upper) if index == number_of_bins - 1 else (probabilities < upper))
            )
            if not np.any(mask):
                continue
            mean_probability = float(np.mean(probabilities[mask]))
            observed_rate = float(np.mean(y[mask]))
            count = int(np.sum(mask))
            gap = abs(mean_probability - observed_rate)
            ece += (count / len(y)) * gap
            bins.append({
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_probability": mean_probability,
                "observed_positive_rate": observed_rate,
                "absolute_gap": gap,
            })
        return {
            "sample_count": int(len(y)),
            "positive_rate": float(np.mean(y)),
            "brier_score": brier,
            "log_loss": log_loss,
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "average_precision": float(average_precision_score(y, probabilities)),
            "baseline_probability": baseline_probability,
            "baseline_brier_score": baseline_brier,
            "brier_skill_score": (
                float(1.0 - brier / baseline_brier)
                if baseline_brier > 0.0
                else None
            ),
            "baseline_log_loss": baseline_log_loss,
            "expected_calibration_error": float(ece),
            "ece_binning": "equal_width",
            "number_of_bins": int(number_of_bins),
            "bins": bins,
        }

    def save(self, path: str, dataset: str, split: str, version: str, metadata=None):
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted calibrator.")
        artifact = {
            "schema_version": self.ARTIFACT_SCHEMA_VERSION,
            "dataset": dataset,
            "training_split": split,
            "version": version,
            "feature_names": self.feature_names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.model.coef_[0].tolist(),
            "intercept": float(self.model.intercept_[0]),
            "calibration_method": self.training_metadata.get("calibration_method", "unknown"),
            "calibration_slope": float(self.calibration_slope),
            "calibration_intercept": float(self.calibration_intercept),
            "threshold": float(self.threshold),
            "threshold_selection_split": self.threshold_selection_split,
            "threshold_metrics": self.threshold_metrics,
            "training_metadata": self.training_metadata,
            "metadata": metadata or {},
        }
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as file:
            json.dump(artifact, file, indent=2, sort_keys=True)

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as file:
            artifact = json.load(file)
        self.dataset = artifact.get("dataset")
        self.training_split = artifact.get("training_split")
        self.version = artifact.get("version")
        self.schema_version = artifact.get("schema_version")
        self.feature_names = list(artifact["feature_names"])
        self.mean = np.asarray(artifact["mean"], dtype=np.float64)
        self.scale = np.asarray(artifact["scale"], dtype=np.float64)
        coefficients = np.asarray(artifact["coefficients"], dtype=np.float64)
        intercept = float(artifact["intercept"])
        if self.mean.ndim != 1 or self.scale.shape != self.mean.shape or coefficients.shape != self.mean.shape:
            raise ValueError("Calibrator artifact feature dimensions are inconsistent.")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or not np.all(np.isfinite(coefficients)):
            raise ValueError("Calibrator artifact contains non-finite parameters.")
        if np.any(self.scale <= 0.0) or not np.isfinite(intercept):
            raise ValueError("Calibrator artifact contains invalid scaling or intercept parameters.")

        self.model = LogisticRegression()
        self.model.classes_ = np.asarray([0, 1])
        self.model.coef_ = coefficients.reshape(1, -1)
        self.model.intercept_ = np.asarray([intercept], dtype=np.float64)
        self.model.n_features_in_ = len(coefficients)
        self.model.n_iter_ = np.asarray([1], dtype=np.int32)
        self.calibration_slope = float(artifact.get("calibration_slope", 1.0))
        self.calibration_intercept = float(artifact.get("calibration_intercept", 0.0))
        if not np.isfinite(self.calibration_slope) or not np.isfinite(self.calibration_intercept):
            raise ValueError("Calibrator artifact contains invalid probability-calibration parameters.")
        self.threshold = float(artifact.get("threshold", 0.5))
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Calibrator artifact threshold must be within [0, 1].")
        self.threshold_selection_split = artifact.get("threshold_selection_split")
        self.threshold_metrics = artifact.get("threshold_metrics")
        self.training_metadata = artifact.get("training_metadata", {})
        self.artifact_metadata = artifact.get("metadata", {})
        return self
