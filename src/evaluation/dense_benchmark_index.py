from pathlib import Path

import numpy as np


class DenseBenchmarkIndex:

    def __init__(
        self,
        embeddings_path: str,
        metadata_path: str
    ):
        self.embeddings_path = Path(
            embeddings_path
        )

        self.metadata_path = Path(
            metadata_path
        )

        self.embeddings = None
        self.metadata = None
        self.document_ids = None
        self.document_id_array = None
        self.document_norms = None

    def load(self):

        if not self.embeddings_path.exists():

            raise FileNotFoundError(
                f"Embeddings not found: "
                f"{self.embeddings_path}"
            )

        if not self.metadata_path.exists():

            raise FileNotFoundError(
                f"Metadata not found: "
                f"{self.metadata_path}"
            )

        self.embeddings = np.load(
            self.embeddings_path,
            mmap_mode="r"
        )

        if (
            self.embeddings.ndim != 2
            or self.embeddings.shape[1] == 0
        ):
            raise ValueError(
                "Embeddings must be a non-empty 2D matrix."
            )

        import pickle

        with self.metadata_path.open(
            "rb"
        ) as file:

            self.metadata = pickle.load(
                file
            )

        if (
            not isinstance(self.metadata, dict)
            or "document_ids" not in self.metadata
        ):
            raise ValueError("Dense metadata must contain a document_ids list.")

        self.document_ids = list(self.metadata["document_ids"])

        if len(self.document_ids) != self.embeddings.shape[0]:
            raise ValueError(
                "Embedding rows and document IDs are not aligned."
            )

        if len(self.document_ids) == 0:
            raise ValueError(
                "The dense index must contain at least one document."
            )

        if any(
            not isinstance(document_id, str) or not document_id
            for document_id in self.document_ids
        ):
            raise ValueError("Dense document IDs must be non-empty strings.")

        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("Dense document IDs must be unique.")

        self.document_id_array = np.asarray(self.document_ids, dtype=str)

        # Keep the document matrix memory-mapped; store one norm per row.
        self.document_norms = np.linalg.norm(
            self.embeddings,
            axis=1
        ).astype(np.float32, copy=False)

        if not np.all(np.isfinite(self.document_norms)):
            raise ValueError(
                "Document embeddings contain non-finite values."
            )

        return self

    def search(
        self,
        query_embedding,
        top_k: int = 5
    ):

        if self.embeddings is None or self.document_norms is None:

            raise RuntimeError(
                "Index has not been loaded."
            )

        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or top_k < 1
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_vector.ndim != 1:

            raise ValueError(
                "Query embedding must be 1-dimensional."
            )

        if (
            query_vector.shape[0]
            != self.embeddings.shape[1]
        ):

            raise ValueError(
                "Query embedding dimension does "
                "not match the index."
            )

        if not np.all(np.isfinite(query_vector)):
            raise ValueError(
                "Query embedding must contain only finite values."
            )

        query_norm = np.linalg.norm(
            query_vector
        )

        if query_norm == 0:

            raise ValueError(
                "Query embedding cannot be zero."
            )

        query_vector = (
            query_vector
            / query_norm
        )

        dot_products = np.asarray(
            self.embeddings @ query_vector,
            dtype=np.float32
        )

        # The query is unit-normalised above; divide each dot product by
        # its document norm to obtain true cosine similarity.
        scores = np.zeros_like(dot_products)
        np.divide(
            dot_products,
            self.document_norms,
            out=scores,
            where=self.document_norms > 0
        )

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                "Cosine similarity calculation produced non-finite scores."
            )

        top_k = min(int(top_k), len(self.document_ids))

        # argpartition identifies the K-th score efficiently, but its choice
        # among tied boundary items is unspecified. Resolve ties by document
        # ID so the selected Top-K is stable even if index row order changes.
        partition = np.argpartition(-scores, top_k - 1)[:top_k]
        cutoff_score = float(np.min(scores[partition]))
        above_cutoff = np.flatnonzero(scores > cutoff_score)
        tied_at_cutoff = np.flatnonzero(scores == cutoff_score)
        tie_order = np.argsort(
            self.document_id_array[tied_at_cutoff],
            kind="stable",
        )
        remaining = top_k - len(above_cutoff)
        selected = np.concatenate(
            (above_cutoff, tied_at_cutoff[tie_order[:remaining]])
        )
        indices = selected[
            np.lexsort(
                (self.document_id_array[selected], -scores[selected])
            )
        ]

        results = []

        for index in indices:

            index = int(index)

            results.append(
                {
                    "document_id":
                        self.document_ids[index],

                    "score":
                        float(scores[index]),

                    "index":
                        index
                }
            )

        return results