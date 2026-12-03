from src.evaluation.beir_loader import (
    BEIRDataset
)

from src.evaluation.benchmark_corpus import (
    BenchmarkCorpus
)

from src.evaluation.dense_benchmark_index import (
    DenseBenchmarkIndex
)

from src.evaluation.bm25s_benchmark_index import (
    BM25SBenchmarkIndex
)

from src.embeddings.sentence_transformer_embedding import (
    SentenceTransformerEmbedding
)

from src.retrievers.benchmark_dense_retriever import (
    BenchmarkDenseRetriever
)

from src.retrievers.benchmark_bm25s_retriever import (
    BenchmarkBM25SRetriever
)

from src.retrievers.benchmark_hybrid_retriever import (
    BenchmarkHybridRetriever
)

from src.retrievers.adaptive_retriever import (
    AdaptiveRetriever
)

from src.analyzer.query_analyzer import (
    QueryAnalyzer
)

from src.adaptation.adaptive_retrieval_orchestrator import (
    AdaptiveRetrievalOrchestrator
)

from src.adaptation.d2rag_engine import (
    D2RAGEngine
)

from src.evaluation.beir_benchmark_runner import (
    BEIRBenchmarkRunner
)


def main():

    print("=" * 60)
    print("D²RAG FULL FIQA TEST")
    print("=" * 60)

    dataset = BEIRDataset(
        name="fiqa"
    )

    corpus, queries, qrels = (
        dataset.load(
            split="test"
        )
    )

    benchmark_corpus = BenchmarkCorpus(
        dataset_name="fiqa",
        corpus=corpus
    )

    documents = (
        benchmark_corpus.to_documents()
    )

    documents_by_id = {
        document.id: document
        for document in documents
    }

    print(
        "Corpus:",
        len(documents)
    )

    print(
        "Test queries:",
        len(queries)
    )

    dense_index = DenseBenchmarkIndex(
        embeddings_path=(
            "datasets/processed/"
            "fiqa_all-MiniLM-L6-v2_embeddings.npy"
        ),
        metadata_path=(
            "datasets/processed/"
            "fiqa_all-MiniLM-L6-v2_embedding_metadata.pkl"
        )
    )

    dense_index.load()

    bm25s_index = BM25SBenchmarkIndex(
        dataset_name="fiqa"
    )

    bm25s_index.load()

    embedding_model = (
        SentenceTransformerEmbedding()
    )

    dense = BenchmarkDenseRetriever(
        index=dense_index,
        documents_by_id=documents_by_id,
        embedding_model=embedding_model,
        top_k=5
    )

    bm25s = BenchmarkBM25SRetriever(
        index=bm25s_index,
        documents_by_id=documents_by_id,
        top_k=5
    )

    hybrid = BenchmarkHybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25s,
        top_k=5,
        alpha=0.7
    )

    adaptive_retriever = AdaptiveRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25s,
        hybrid_retriever=hybrid
    )

    orchestrator = (
        AdaptiveRetrievalOrchestrator(
            adaptive_retriever=adaptive_retriever,
            max_retries=2
        )
    )

    d2rag = D2RAGEngine(
        query_analyzer=QueryAnalyzer(),
        adaptive_retrieval_orchestrator=orchestrator
    )

    query_ids = list(queries.keys())
    if not query_ids:
        raise RuntimeError("FiQA test split contains no queries.")
    if set(query_ids) != set(qrels):
        missing_qrels = set(query_ids) - set(qrels)
        missing_queries = set(qrels) - set(query_ids)
        raise RuntimeError(
            "FiQA test query/qrels mismatch: "
            f"{len(missing_qrels)} queries without qrels, "
            f"{len(missing_queries)} qrels without queries."
        )

    runner_10 = BEIRBenchmarkRunner(
        queries=queries,
        qrels=qrels,
        fixed_baseline_top_k=10,
    )
    runner_15 = BEIRBenchmarkRunner(
        queries=queries,
        qrels=qrels,
        fixed_baseline_top_k=15,
    )

    print("\nRunning fixed baselines at K=10...")
    dense_10_results = runner_10.evaluate_retriever(
        name="Dense@10",
        retriever=dense,
        query_ids=query_ids,
    )
    bm25_10_results = runner_10.evaluate_retriever(
        name="BM25S@10",
        retriever=bm25s,
        query_ids=query_ids,
    )
    hybrid_10_results = runner_10.evaluate_retriever(
        name="Hybrid@10",
        retriever=hybrid,
        query_ids=query_ids,
    )

    print("\nRunning fixed baselines at K=15...")
    dense_15_results = runner_15.evaluate_retriever(
        name="Dense@15",
        retriever=dense,
        query_ids=query_ids,
    )
    bm25_15_results = runner_15.evaluate_retriever(
        name="BM25S@15",
        retriever=bm25s,
        query_ids=query_ids,
    )
    hybrid_15_results = runner_15.evaluate_retriever(
        name="Hybrid@15",
        retriever=hybrid,
        query_ids=query_ids,
    )

    print("\nRunning D2RAG with the frozen V7 policy...")
    d2rag_results = runner_10.evaluate_d2rag(
        engine=d2rag,
        query_ids=query_ids,
    )

    results = (
        dense_10_results
        + bm25_10_results
        + hybrid_10_results
        + dense_15_results
        + bm25_15_results
        + hybrid_15_results
        + d2rag_results
    )

    summary = runner_10.summarize(
        results
    )

    print("\n" + "=" * 60)
    print("FIQA V7 TEST RESULTS: FIXED K=10/K=15 VS ADAPTIVE D2RAG")
    print("=" * 60)

    for system, values in (
        summary.items()
    ):

        print(
            f"\n{system}"
        )

        print(
            "Precision@5:",
            round(
                values["precision_at_5"],
                4
            )
        )

        print(
            "Recall@5:",
            round(
                values["recall_at_5"],
                4
            )
        )

        print(
            "MRR@5:",
            round(
                values["mrr_at_5"],
                4
            )
        )

        print(
            "nDCG@5:",
            round(
                values["ndcg_at_5"],
                4
            )
        )

        print(
            "Precision@10:",
            round(values["precision_at_10"], 4)
        )
        print(
            "Recall@10:",
            round(values["recall_at_10"], 4)
        )
        print(
            "MRR@10:",
            round(values["mrr_at_10"], 4)
        )
        print(
            "nDCG@10 (primary):",
            round(values["ndcg_at_10"], 4)
        )

    path = runner_10.save(
        results,
        filename="fiqa_v7_test_results_k10_k15.json"
    )

    print(
        "\nResults saved to:"
    )

    print(
        path
    )

    print("\n" + "=" * 60)
    print(
        "D²RAG FULL FIQA TEST COMPLETED"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()