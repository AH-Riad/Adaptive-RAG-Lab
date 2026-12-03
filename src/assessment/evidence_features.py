import math


class EvidenceFeatureExtractor:
    """Extract retrieval-only features used by evidence calibration.

    ``dense_bm25_agreement`` is retained for loading historical v1 artifacts.
    New v2 artifacts use rank overlap instead because dense cosine scores and
    query-normalized BM25 scores are not directly comparable.
    """

    LEGACY_FEATURE_NAMES = [
        "top1_score",
        "top3_mean",
        "top5_mean",
        "score_std",
        "top1_top2_gap",
        "top1_top5_gap",
        "retrieved_count",
        "strategy_dense",
        "strategy_bm25",
        "strategy_hybrid",
        "dense_bm25_agreement",
    ]

    FEATURE_NAMES = [
        "top1_score",
        "top3_mean",
        "top5_mean",
        "score_std",
        "top1_top2_gap",
        "top1_top5_gap",
        "retrieved_count",
        "retrieval_depth",
        "strategy_dense",
        "strategy_bm25",
        "strategy_hybrid",
        "query_type_lexical",
        "query_type_semantic",
        "query_type_comparison",
        "query_type_ambiguous",
        "query_type_technical",
        "query_type_multi_hop",
        "dense_bm25_rank_overlap",
    ]

    def extract(self, context):
        result = context.retrieval_result
        chunks = result.retrieved_chunks if result is not None else []
        scores = [float(chunk.score) for chunk in chunks]
        sorted_scores = sorted(scores, reverse=True)

        plan = getattr(context, "retrieval_plan", None)
        strategy = plan.strategy.value if plan is not None else ""
        retrieval_depth = float(
            getattr(plan, "top_k", len(chunks)) if plan is not None else len(chunks)
        )

        query_analysis = getattr(context, "query_analysis", None) or {}
        query_type = query_analysis.get("query_type", "ambiguous")

        top1 = sorted_scores[0] if sorted_scores else 0.0
        top2 = sorted_scores[1] if len(sorted_scores) > 1 else top1
        top5_scores = sorted_scores[:5]
        top3_mean = (
            sum(sorted_scores[:3]) / min(3, len(sorted_scores))
            if sorted_scores else 0.0
        )
        top5_mean = (
            sum(top5_scores) / len(top5_scores)
            if top5_scores else 0.0
        )
        mean_score = sum(scores) / len(scores) if scores else 0.0
        variance = (
            sum((score - mean_score) ** 2 for score in scores) / len(scores)
            if scores else 0.0
        )

        features = {
            "top1_score": top1,
            "top3_mean": top3_mean,
            "top5_mean": top5_mean,
            "score_std": math.sqrt(variance),
            "top1_top2_gap": top1 - top2,
            "top1_top5_gap": top1 - top5_scores[-1] if top5_scores else 0.0,
            "retrieved_count": float(len(scores)),
            "retrieval_depth": retrieval_depth,
            "strategy_dense": float(strategy == "dense"),
            "strategy_bm25": float(strategy == "bm25"),
            "strategy_hybrid": float(strategy == "hybrid"),
            "query_type_lexical": float(query_type == "lexical"),
            "query_type_semantic": float(query_type == "semantic"),
            "query_type_comparison": float(query_type == "comparison"),
            "query_type_ambiguous": float(query_type == "ambiguous"),
            "query_type_technical": float(query_type == "technical"),
            "query_type_multi_hop": float(query_type == "multi_hop"),
            "dense_bm25_rank_overlap": self._dense_bm25_rank_overlap(chunks),
            # Historical feature retained solely for backward compatibility.
            "dense_bm25_agreement": self._dense_bm25_agreement(chunks),
        }
        return features

    @staticmethod
    def _dense_bm25_rank_overlap(chunks):
        if not chunks:
            return 0.0
        both_ranked = sum(
            chunk.metadata.get("dense_rank") is not None
            and chunk.metadata.get("bm25_rank") is not None
            for chunk in chunks
        )
        return float(both_ranked / len(chunks))

    @staticmethod
    def _dense_bm25_agreement(chunks):
        """Legacy, scale-sensitive feature retained for v1 artifact loading."""
        agreements = []
        for chunk in chunks:
            metadata = chunk.metadata
            if "dense_score" in metadata and "bm25_score" in metadata:
                difference = abs(
                    float(metadata["dense_score"]) - float(metadata["bm25_score"])
                )
                agreements.append(1.0 / (1.0 + difference))
        return sum(agreements) / len(agreements) if agreements else 0.0
