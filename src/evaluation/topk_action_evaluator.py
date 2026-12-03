import math
from numbers import Integral, Real

from src.evaluation.metrics import RetrievalMetrics


class TopKActionEvaluator:

    EVALUATION_CUTOFF = RetrievalMetrics.PRIMARY_RANKING_CUTOFF

    def __init__(
        self,
        retrievers,
        candidate_top_k=(
            3,
            5,
            10,
            15
        ),
        cost_weight: float = 0.10
    ):

        candidate_values = tuple(candidate_top_k)
        if not candidate_values or any(
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
            for value in candidate_values
        ):
            raise ValueError(
                "candidate_top_k must contain positive integers."
            )
        if len(set(candidate_values)) != len(candidate_values):
            raise ValueError("candidate_top_k values must be unique.")
        if (
            isinstance(cost_weight, bool)
            or not isinstance(cost_weight, Real)
            or not math.isfinite(float(cost_weight))
            or cost_weight < 0
        ):
            raise ValueError(
                "cost_weight must be a finite non-negative number."
            )

        self.retrievers = retrievers
        self.candidate_top_k = tuple(
            sorted(int(value) for value in candidate_values)
        )
        self.cost_weight = float(cost_weight)

    def evaluate_query(
        self,
        query,
        relevant_scores,
        current_strategy,
        current_top_k=5
    ):

        if (
            isinstance(current_top_k, bool)
            or not isinstance(current_top_k, Integral)
            or current_top_k < 1
        ):
            raise ValueError("current_top_k must be a positive integer.")
        if current_strategy not in self.retrievers:
            raise ValueError("current_strategy is not configured.")

        retriever = self.retrievers[
            current_strategy
        ]

        original_top_k = getattr(
            retriever,
            "top_k",
            5
        )

        relevant_ids = list(
            relevant_scores.keys()
        )

        candidate_top_k = [
            top_k
            for top_k in self.candidate_top_k
            if top_k > current_top_k
        ]

        results = []

        try:

            retriever.top_k = (
                current_top_k
            )

            current_result = (
                retriever.retrieve(
                    query
                )
            )

            current_ids = [
                chunk.chunk_id
                for chunk in (
                    current_result.retrieved_chunks
                )
            ]

            current_recall = (
                RetrievalMetrics.recall_at_k(
                    current_ids,
                    relevant_ids,
                    current_top_k
                )
            )

            current_ndcg_at_k = (
                RetrievalMetrics.ndcg_at_k(
                    current_ids,
                    relevant_scores,
                    current_top_k
                )
            )
            current_recall_at_10 = RetrievalMetrics.recall_at_k(
                current_ids,
                relevant_ids,
                self.EVALUATION_CUTOFF
            )
            current_ndcg_at_10 = RetrievalMetrics.ndcg_at_k(
                current_ids,
                relevant_scores,
                self.EVALUATION_CUTOFF
            )
            current_mrr_at_10 = RetrievalMetrics.reciprocal_rank_at_k(
                current_ids,
                relevant_ids,
                self.EVALUATION_CUTOFF
            )
            current_precision_at_10 = RetrievalMetrics.precision_at_k(
                current_ids,
                relevant_ids,
                self.EVALUATION_CUTOFF
            )

            # The action objective uses the same fixed cutoff for every K.
            current_utility = current_ndcg_at_10

            results.append({
                "query": query,
                "strategy": current_strategy,
                "current_top_k": current_top_k,
                "top_k": current_top_k,
                "action": "keep",
                "evaluation_cutoff": self.EVALUATION_CUTOFF,
                "retrieval_depth": current_top_k,
                "recall_at_k": current_recall,
                "ndcg_at_k": current_ndcg_at_k,
                "precision_at_10": current_precision_at_10,
                "recall_at_10": current_recall_at_10,
                "mrr_at_10": current_mrr_at_10,
                "ndcg_at_10": current_ndcg_at_10,
                "incremental_recall": 0.0,
                "incremental_recall_at_10": 0.0,
                "additional_retrieval": 0,
                "cost_ratio": 1.0,
                "cost_penalty": 0.0,
                "utility": current_utility,
                "current_utility": current_utility,
                "utility_gain": 0.0
            })

            for top_k in candidate_top_k:

                retriever.top_k = top_k

                result = (
                    retriever.retrieve(
                        query
                    )
                )

                retrieved_ids = [
                    chunk.chunk_id
                    for chunk in (
                        result.retrieved_chunks
                    )
                ]

                recall = (
                    RetrievalMetrics.recall_at_k(
                        retrieved_ids,
                        relevant_ids,
                        top_k
                    )
                )

                ndcg_at_k = (
                    RetrievalMetrics.ndcg_at_k(
                        retrieved_ids,
                        relevant_scores,
                        top_k
                    )
                )
                recall_at_10 = RetrievalMetrics.recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    self.EVALUATION_CUTOFF
                )
                ndcg_at_10 = RetrievalMetrics.ndcg_at_k(
                    retrieved_ids,
                    relevant_scores,
                    self.EVALUATION_CUTOFF
                )
                mrr_at_10 = RetrievalMetrics.reciprocal_rank_at_k(
                    retrieved_ids,
                    relevant_ids,
                    self.EVALUATION_CUTOFF
                )
                precision_at_10 = RetrievalMetrics.precision_at_k(
                    retrieved_ids,
                    relevant_ids,
                    self.EVALUATION_CUTOFF
                )

                # Preserve signed deltas: negative values reveal regressions
                # and must not be hidden by clipping.
                incremental_recall = recall - current_recall
                incremental_recall_at_10 = recall_at_10 - current_recall_at_10

                cost_ratio = (
                    top_k
                    /
                    current_top_k
                )

                cost_penalty = (
                    self.cost_weight
                    *
                    max(
                        0.0,
                        cost_ratio - 1.0
                    )
                )

                utility = (
                    ndcg_at_10
                    -
                    cost_penalty
                )

                utility_gain = (
                    utility
                    -
                    current_utility
                )

                results.append({
                    "query": query,
                    "strategy": current_strategy,
                    "current_top_k": current_top_k,
                    "top_k": top_k,
                    "action": (
                        f"set_top_k_{top_k}"
                    ),
                    "evaluation_cutoff": self.EVALUATION_CUTOFF,
                    "retrieval_depth": top_k,
                    "recall_at_k": recall,
                    "ndcg_at_k": ndcg_at_k,
                    "precision_at_10": precision_at_10,
                    "recall_at_10": recall_at_10,
                    "mrr_at_10": mrr_at_10,
                    "ndcg_at_10": ndcg_at_10,
                    "incremental_recall": (
                        incremental_recall
                    ),
                    "incremental_recall_at_10": (
                        incremental_recall_at_10
                    ),
                    "additional_retrieval": (
                        top_k - current_top_k
                    ),
                    "cost_ratio": cost_ratio,
                    "cost_penalty": (
                        cost_penalty
                    ),
                    "utility": utility,
                    "current_utility": (
                        current_utility
                    ),
                    "utility_gain": (
                        utility_gain
                    )
                })

        finally:

            retriever.top_k = (
                original_top_k
            )

        return results