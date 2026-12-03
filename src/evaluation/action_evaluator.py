from numbers import Integral

from src.evaluation.metrics import RetrievalMetrics


class ActionEvaluator:

    STRATEGIES = [
        "dense",
        "bm25",
        "hybrid"
    ]

    EVALUATION_CUTOFF = RetrievalMetrics.PRIMARY_RANKING_CUTOFF

    def __init__(
        self,
        retrievers
    ):
        self.retrievers = retrievers

    def evaluate_strategy_actions(
        self,
        query,
        relevant_scores,
        query_type,
        current_strategy,
        top_k=5
    ):

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, Integral)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")
        if (
            current_strategy not in self.STRATEGIES
            or current_strategy not in self.retrievers
        ):
            raise ValueError("current_strategy must identify a configured retrieval strategy.")

        results = []

        relevant_ids = list(
            relevant_scores.keys()
        )

        for strategy in self.STRATEGIES:

            retriever = self.retrievers[
                strategy
            ]

            original_top_k = getattr(
                retriever,
                "top_k",
                5
            )

            try:
                retriever.top_k = top_k

                result = retriever.retrieve(
                    query
                )

            finally:
                retriever.top_k = (
                    original_top_k
                )

            retrieved_ids = [
                chunk.chunk_id
                for chunk in result.retrieved_chunks
            ]

            recall = (
                RetrievalMetrics.recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    top_k
                )
            )

            mrr = self._mrr_at_k(
                retrieved_ids,
                relevant_ids,
                top_k
            )

            # Preserve the historical state-depth metric for diagnostics.
            ndcg_at_k = RetrievalMetrics.ndcg_at_k(
                retrieved_ids,
                relevant_scores,
                top_k
            )

            # All strategy counterfactuals use the proposal's common cutoff.
            ndcg_at_10 = RetrievalMetrics.ndcg_at_k(
                retrieved_ids,
                relevant_scores,
                self.EVALUATION_CUTOFF
            )
            recall_at_10 = RetrievalMetrics.recall_at_k(
                retrieved_ids,
                relevant_ids,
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

            if strategy == current_strategy:

                action = "keep"

            else:

                action = (
                    f"switch_to_{strategy}"
                )

            results.append({
                "query": query,
                "query_type": query_type,
                "current_strategy": current_strategy,
                "candidate_strategy": strategy,
                "action": action,
                "top_k": top_k,
                "retrieval_depth": top_k,
                "evaluation_cutoff": self.EVALUATION_CUTOFF,
                "recall": recall,
                "mrr": mrr,
                "ndcg": ndcg_at_k,
                "ndcg_at_k": ndcg_at_k,
                "precision_at_10": precision_at_10,
                "recall_at_10": recall_at_10,
                "mrr_at_10": mrr_at_10,
                "ndcg_at_10": ndcg_at_10,
                "utility": ndcg_at_10
            })

        current_utility = next(
            item["utility"]
            for item in results
            if item["candidate_strategy"]
            == current_strategy
        )

        for item in results:

            item["current_utility"] = (
                current_utility
            )

            item["utility_gain"] = (
                item["utility"]
                -
                current_utility
            )

        return results

    @staticmethod
    def _mrr_at_k(
        retrieved_ids,
        relevant_ids,
        k
    ):

        relevant = set(
            relevant_ids
        )

        for rank, document_id in enumerate(
            retrieved_ids[:k],
            start=1
        ):

            if document_id in relevant:

                return 1.0 / rank

        return 0.0