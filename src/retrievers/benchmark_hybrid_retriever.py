from numbers import Integral

from src.core import RetrievedChunk
from src.retrievers.base_retriever import BaseRetriever
from src.retrievers.retrieval_result import RetrievalResult
from src.retrievers.score_fusion import (
    ReciprocalRankFusion,
    WeightedScoreFusion,
)


class BenchmarkHybridRetriever(BaseRetriever):

    def __init__(
        self,
        dense_retriever,
        bm25_retriever,
        top_k: int = 5,
        alpha: float = 0.7,
        fusion_method: str = "weighted",
        rrf_k: int = 60
    ):
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, Integral)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.top_k = int(top_k)

        if fusion_method not in {"weighted", "rrf"}:
            raise ValueError(
                "fusion_method must be 'weighted' or 'rrf'."
            )

        self.fusion_method = fusion_method

        self.fusion = WeightedScoreFusion(
            alpha=alpha
        )

        self.rrf_fusion = ReciprocalRankFusion(
            rank_constant=rrf_k
        )

    @staticmethod
    def _chunks_by_id(chunks, source):
        indexed = {}

        for chunk in chunks:
            if chunk.chunk_id in indexed:
                raise ValueError(
                    f"{source} retriever returned duplicate chunk ID: "
                    f"{chunk.chunk_id!r}"
                )

            indexed[chunk.chunk_id] = chunk

        return indexed

    def retrieve(
        self,
        query: str
    ) -> RetrievalResult:

        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, Integral)
            or self.top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        # Preserve child retriever configuration.
        original_top_k = {}

        try:
            for retriever in (
                self.dense_retriever,
                self.bm25_retriever
            ):
                if hasattr(retriever, "top_k"):
                    original_top_k.setdefault(
                        id(retriever),
                        (retriever, retriever.top_k),
                    )

                    retriever.top_k = int(self.top_k)

            dense_result = self.dense_retriever.retrieve(query)
            bm25_result = self.bm25_retriever.retrieve(query)

        finally:
            for retriever, previous_top_k in original_top_k.values():
                retriever.top_k = previous_top_k

        # Runtime and cached evaluation share exactly the same fusion path.
        return self.fuse_ranked_results(
            dense_result=dense_result,
            bm25_result=bm25_result,
            top_k=int(self.top_k),
            query=query,
        )

    def fuse_ranked_results(
        self,
        dense_result: RetrievalResult,
        bm25_result: RetrievalResult,
        top_k: int,
        query: str | None = None,
    ) -> RetrievalResult:
        """
        Fuse precomputed ranked lists using their first top_k items.

        Allows evaluation to reuse maximum-depth retrieval results
        without repeating embedding or index searches.
        """

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, Integral)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        limit = int(top_k)

        dense_ranked = dense_result.retrieved_chunks[:limit]
        bm25_ranked = bm25_result.retrieved_chunks[:limit]

        dense_chunks = self._chunks_by_id(
            dense_ranked,
            source="dense",
        )

        bm25_chunks = self._chunks_by_id(
            bm25_ranked,
            source="BM25",
        )

        dense_scores = {
            chunk_id: chunk.score
            for chunk_id, chunk in dense_chunks.items()
        }

        bm25_scores = {
            chunk_id: chunk.score
            for chunk_id, chunk in bm25_chunks.items()
        }

        # Explicit source ranks are needed for evidence features.
        dense_rank_by_id = {
            chunk.chunk_id: rank
            for rank, chunk in enumerate(dense_ranked, start=1)
        }

        bm25_rank_by_id = {
            chunk.chunk_id: rank
            for rank, chunk in enumerate(bm25_ranked, start=1)
        }

        if self.fusion_method == "rrf":

            fused = self.rrf_fusion.fuse(
                dense_ranked_ids=[
                    chunk.chunk_id for chunk in dense_ranked
                ],
                bm25_ranked_ids=[
                    chunk.chunk_id for chunk in bm25_ranked
                ],
                dense_scores=dense_scores,
                bm25_scores=bm25_scores,
            )

        else:

            fused = self.fusion.fuse(
                dense_scores=dense_scores,
                bm25_scores=bm25_scores,
            )

        fused = [
            row
            for row in fused
            if row.hybrid_score > 0.0
        ][:limit]

        retrieved_chunks = []

        for row in fused:

            if row.chunk_id in dense_chunks:
                base_chunk = dense_chunks[row.chunk_id]
            else:
                base_chunk = bm25_chunks[row.chunk_id]

            metadata = dict(base_chunk.metadata)

            metadata.update({
                "dense_score": row.dense_score,
                "bm25_score": row.bm25_score,
                "hybrid_score": row.hybrid_score,

                "dense_rank": dense_rank_by_id.get(
                    row.chunk_id
                ),

                "bm25_rank": bm25_rank_by_id.get(
                    row.chunk_id
                ),

                "fusion_method": self.fusion_method,

                "score_type": (
                    "benchmark_hybrid_rrf"
                    if self.fusion_method == "rrf"
                    else "benchmark_hybrid_weighted"
                ),
            })

            if self.fusion_method == "rrf":

                metadata["rrf_k"] = (
                    self.rrf_fusion.rank_constant
                )

            else:

                metadata["fusion_alpha"] = (
                    self.fusion.alpha
                )

            retrieved_chunks.append(
                RetrievedChunk(
                    chunk_id=row.chunk_id,
                    text=base_chunk.text,
                    score=row.hybrid_score,
                    metadata=metadata,
                )
            )

        return RetrievalResult(
            query=(
                query
                if query is not None
                else getattr(dense_result, "query", "")
            ),
            retrieved_chunks=retrieved_chunks,
        )
