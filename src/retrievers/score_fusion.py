from dataclasses import dataclass
import math
from numbers import Integral, Real


@dataclass
class FusionScore:
    chunk_id: str
    dense_score: float
    bm25_score: float
    hybrid_score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fusion_method: str = "weighted"


class WeightedScoreFusion:
    """
    Combines normalized dense and BM25 scores.
    """

    def __init__(self, alpha: float = 0.7):

        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, Real)
            or not math.isfinite(float(alpha))
            or not 0.0 <= float(alpha) <= 1.0
        ):
            raise ValueError(
                "alpha must be a finite number between 0.0 and 1.0"
            )

        self.alpha = float(alpha)

    def combine(
        self,
        dense_score: float,
        bm25_score: float
    ) -> float:

        return (
            self.alpha * dense_score
            +
            (1.0 - self.alpha) * bm25_score
        )

    def fuse(
        self,
        dense_scores: dict[str, float],
        bm25_scores: dict[str, float]
    ) -> list[FusionScore]:

        chunk_ids = set(dense_scores) | set(bm25_scores)
        if any(
            not isinstance(chunk_id, str) or not chunk_id
            for chunk_id in chunk_ids
        ):
            raise ValueError("Fusion document IDs must be non-empty strings.")

        results = []

        for chunk_id in chunk_ids:

            dense_score = dense_scores.get(
                chunk_id,
                0.0
            )

            bm25_score = bm25_scores.get(
                chunk_id,
                0.0
            )

            if (
                not math.isfinite(float(dense_score))
                or not math.isfinite(float(bm25_score))
            ):
                raise ValueError("Fusion input scores must be finite.")

            hybrid_score = self.combine(
                dense_score,
                bm25_score
            )

            results.append(
                FusionScore(
                    chunk_id=chunk_id,
                    dense_score=dense_score,
                    bm25_score=bm25_score,
                    hybrid_score=hybrid_score
                )
            )

        results.sort(
            key=lambda result: (
                -result.hybrid_score,
                result.chunk_id
            )
        )

        return results

class ReciprocalRankFusion:
    """Fuse ranked result lists using reciprocal-rank contributions."""

    def __init__(self, rank_constant: int = 60):
        if (
            isinstance(rank_constant, bool)
            or not isinstance(rank_constant, Integral)
            or rank_constant < 1
        ):
            raise ValueError("rank_constant must be a positive integer.")
        self.rank_constant = int(rank_constant)

    @staticmethod
    def _first_ranks(ranked_ids):
        ranks = {}
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("RRF document IDs must be non-empty strings.")
            if chunk_id in ranks:
                raise ValueError(
                    "RRF input ranking contains duplicate document ID: "
                    f"{chunk_id!r}"
                )
            ranks[chunk_id] = rank
        return ranks

    def fuse(
        self,
        dense_ranked_ids,
        bm25_ranked_ids,
        dense_scores=None,
        bm25_scores=None,
    ) -> list[FusionScore]:
        dense_scores = {} if dense_scores is None else dense_scores
        bm25_scores = {} if bm25_scores is None else bm25_scores
        dense_ranks = self._first_ranks(dense_ranked_ids)
        bm25_ranks = self._first_ranks(bm25_ranked_ids)
        chunk_ids = set(dense_ranks) | set(bm25_ranks)
        for score_map in (dense_scores, bm25_scores):
            for chunk_id, score in score_map.items():
                if not isinstance(chunk_id, str) or not chunk_id:
                    raise ValueError(
                        "RRF score-map IDs must be non-empty strings."
                    )
                if not math.isfinite(float(score)):
                    raise ValueError("RRF input scores must be finite.")

        results = []
        for chunk_id in chunk_ids:
            dense_rank = dense_ranks.get(chunk_id)
            bm25_rank = bm25_ranks.get(chunk_id)
            rrf_score = 0.0
            if dense_rank is not None:
                rrf_score += 1.0 / (self.rank_constant + dense_rank)
            if bm25_rank is not None:
                rrf_score += 1.0 / (self.rank_constant + bm25_rank)
            results.append(FusionScore(
                chunk_id=chunk_id,
                dense_score=float(dense_scores.get(chunk_id, 0.0)),
                bm25_score=float(bm25_scores.get(chunk_id, 0.0)),
                hybrid_score=rrf_score,
                dense_rank=dense_rank,
                bm25_rank=bm25_rank,
                fusion_method="rrf",
            ))

        results.sort(
            key=lambda result: (-result.hybrid_score, result.chunk_id)
        )
        return results
