import math
from numbers import Integral


class RetrievalMetrics:

    PRIMARY_RANKING_CUTOFF = 10

    @staticmethod
    def _validate_cutoff(k: int) -> None:
        if (
            isinstance(k, bool)
            or not isinstance(k, Integral)
            or k < 1
        ):
            raise ValueError("k must be a positive integer")

    @staticmethod
    def _validate_ranked_ids(retrieved_ids: list[str]) -> None:
        try:
            if len(retrieved_ids) != len(set(retrieved_ids)):
                raise ValueError(
                    "retrieved_ids must not contain duplicate document IDs"
                )
        except TypeError as exc:
            raise ValueError(
                "retrieved_ids must contain hashable document IDs"
            ) from exc

    @staticmethod
    def precision_at_k(
        retrieved_ids: list[str],
        relevant_ids: list[str],
        k: int
    ) -> float:

        RetrievalMetrics._validate_cutoff(k)
        RetrievalMetrics._validate_ranked_ids(retrieved_ids)
        retrieved = retrieved_ids[:k]

        if not retrieved:
            return 0.0

        relevant = set(
            relevant_ids
        )

        hits = sum(
            1
            for chunk_id in retrieved
            if chunk_id in relevant
        )

        # Precision@k uses k as its denominator even when fewer than k
        # documents are returned. Missing ranks count as non-relevant.
        return hits / k

    @staticmethod
    def recall_at_k(
        retrieved_ids: list[str],
        relevant_ids: list[str],
        k: int
    ) -> float:

        RetrievalMetrics._validate_cutoff(k)
        RetrievalMetrics._validate_ranked_ids(retrieved_ids)
        if not relevant_ids:
            return 0.0

        retrieved = retrieved_ids[:k]

        relevant = set(
            relevant_ids
        )

        hits = sum(
            1
            for chunk_id in retrieved
            if chunk_id in relevant
        )

        return hits / len(relevant)

    @staticmethod
    def reciprocal_rank_at_k(
        retrieved_ids: list[str],
        relevant_ids: list[str],
        k: int
    ) -> float:

        RetrievalMetrics._validate_cutoff(k)
        RetrievalMetrics._validate_ranked_ids(retrieved_ids)
        relevant = set(
            relevant_ids
        )

        retrieved = retrieved_ids[:k]

        for rank, chunk_id in enumerate(
            retrieved,
            start=1
        ):

            if chunk_id in relevant:

                return 1.0 / rank

        return 0.0

    @staticmethod
    def dcg_at_k(
        retrieved_ids: list[str],
        relevance_scores: dict[str, int],
        k: int
    ) -> float:

        RetrievalMetrics._validate_cutoff(k)
        RetrievalMetrics._validate_ranked_ids(retrieved_ids)
        retrieved = retrieved_ids[:k]

        score = 0.0

        for rank, chunk_id in enumerate(
            retrieved,
            start=1
        ):

            relevance = relevance_scores.get(
                chunk_id,
                0
            )

            score += (
                (2 ** relevance - 1)
                / math.log2(rank + 1)
            )

        return score

    @staticmethod
    def ndcg_at_k(
        retrieved_ids: list[str],
        relevance_scores: dict[str, int],
        k: int
    ) -> float:

        RetrievalMetrics._validate_cutoff(k)
        RetrievalMetrics._validate_ranked_ids(retrieved_ids)
        if not relevance_scores:
            return 0.0

        actual_dcg = (
            RetrievalMetrics.dcg_at_k(
                retrieved_ids,
                relevance_scores,
                k
            )
        )

        ideal_ids = sorted(
            relevance_scores,
            key=relevance_scores.get,
            reverse=True
        )

        ideal_dcg = (
            RetrievalMetrics.dcg_at_k(
                ideal_ids,
                relevance_scores,
                k
            )
        )

        if ideal_dcg == 0:
            return 0.0

        return actual_dcg / ideal_dcg