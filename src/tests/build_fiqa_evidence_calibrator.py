"""Build the v2 FiQA evidence calibrator without query-level leakage.

Training protocol:
- Fit the base classifier on FiQA train query groups.
- Fit Platt probability calibration on a disjoint query-group holdout from train.
- Select the operating threshold on FiQA dev.
- Never load or inspect FiQA test while fitting this artifact.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from src.core.adaptive_context import AdaptiveContext
from src.evaluation.beir_loader import BEIRDataset
from src.evaluation.benchmark_corpus import BenchmarkCorpus
from src.evaluation.dense_benchmark_index import DenseBenchmarkIndex
from src.evaluation.bm25s_benchmark_index import BM25SBenchmarkIndex
from src.embeddings.sentence_transformer_embedding import SentenceTransformerEmbedding
from src.retrievers.benchmark_dense_retriever import BenchmarkDenseRetriever
from src.retrievers.benchmark_bm25s_retriever import BenchmarkBM25SRetriever
from src.retrievers.benchmark_hybrid_retriever import BenchmarkHybridRetriever
from src.retrievers.retrieval_result import RetrievalResult
from src.planning.decision_types import RetrievalStrategy
from src.planning.retrieval_plan import RetrievalPlan
from src.analyzer.query_analyzer import QueryAnalyzer
from src.assessment.evidence_features import EvidenceFeatureExtractor
from src.assessment.evidence_target import sufficient_evidence_label
from src.evaluation.evidence_calibrator import EvidenceCalibrator


DATASET_NAME = "fiqa"
STRATEGIES = ("dense", "bm25", "hybrid")
TOP_K_VALUES = (3, 5, 8, 10, 15)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CALIBRATOR_PATH = Path("results/logs/fiqa_train_evidence_calibrator_v2.json")
REPORT_PATH = Path("results/logs/fiqa_evidence_calibration_report_v2.json")
LABEL_DEFINITION = (
    "At least the query-type-specific minimum number of retrieved documents "
    "has a strictly positive BEIR qrels relevance grade at the evaluated Top-K. "
    "The minimum is two for comparison, multi_hop, and semantic queries; one otherwise."
)


def build_retrievers(corpus):
    documents = BenchmarkCorpus(
        dataset_name=DATASET_NAME,
        corpus=corpus,
    ).to_documents()
    documents_by_id = {document.id: document for document in documents}

    dense_index = DenseBenchmarkIndex(
        embeddings_path=(
            "datasets/processed/"
            "fiqa_all-MiniLM-L6-v2_embeddings.npy"
        ),
        metadata_path=(
            "datasets/processed/"
            "fiqa_all-MiniLM-L6-v2_embedding_metadata.pkl"
        ),
    ).load()
    bm25_index = BM25SBenchmarkIndex(dataset_name=DATASET_NAME).load()
    embedding_model = SentenceTransformerEmbedding(
        model_name=EMBEDDING_MODEL_NAME
    )

    dense = BenchmarkDenseRetriever(
        index=dense_index,
        documents_by_id=documents_by_id,
        embedding_model=embedding_model,
        top_k=5,
    )
    bm25 = BenchmarkBM25SRetriever(
        index=bm25_index,
        documents_by_id=documents_by_id,
        top_k=5,
    )
    hybrid = BenchmarkHybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        top_k=5,
        alpha=0.7,
        fusion_method="weighted",
    )
    return {"dense": dense, "bm25": bm25, "hybrid": hybrid}, len(documents)


def collect_samples(queries, qrels, retrievers, split_name):
    analyzer = QueryAnalyzer()
    feature_extractor = EvidenceFeatureExtractor()
    samples, labels, group_ids = [], [], []
    positive_count = 0

    dense = retrievers["dense"]
    bm25 = retrievers["bm25"]
    hybrid = retrievers["hybrid"]
    maximum_top_k = max(TOP_K_VALUES)

    for query_number, (query_id, query) in enumerate(queries.items(), start=1):
        query_type = analyzer.analyze(query).get("query_type", "ambiguous")
        relevance_scores = qrels.get(query_id, {})

        # Retrieve each base ranking once at max-K. All smaller dense/BM25
        # counterfactuals are exact prefixes. Hybrid uses the same fusion
        # method as runtime but fuses the corresponding K-prefix of each list.
        dense_original_top_k = dense.top_k
        bm25_original_top_k = bm25.top_k
        try:
            dense.top_k = maximum_top_k
            bm25.top_k = maximum_top_k
            dense_max_result = dense.retrieve(query)
            bm25_max_result = bm25.retrieve(query)
        finally:
            dense.top_k = dense_original_top_k
            bm25.top_k = bm25_original_top_k

        for top_k in TOP_K_VALUES:
            results_by_strategy = {
                "dense": RetrievalResult(
                    query=query,
                    retrieved_chunks=dense_max_result.retrieved_chunks[:top_k],
                ),
                "bm25": RetrievalResult(
                    query=query,
                    retrieved_chunks=bm25_max_result.retrieved_chunks[:top_k],
                ),
                "hybrid": hybrid.fuse_ranked_results(
                    dense_result=dense_max_result,
                    bm25_result=bm25_max_result,
                    top_k=top_k,
                    query=query,
                ),
            }

            for strategy_name in STRATEGIES:
                result = results_by_strategy[strategy_name]
                context = AdaptiveContext(query=query)
                context.query_analysis = {"query_type": query_type}
                context.retrieval_plan = RetrievalPlan(
                    strategy=RetrievalStrategy(strategy_name),
                    top_k=top_k,
                    chunk_size=0,
                    chunk_overlap=0,
                )
                context.retrieval_result = result
                features = feature_extractor.extract(context)
                retrieved_ids = [chunk.chunk_id for chunk in result.retrieved_chunks]
                label = sufficient_evidence_label(
                    retrieved_ids,
                    relevance_scores,
                    query_type,
                )
                samples.append(features)
                labels.append(label)
                group_ids.append(str(query_id))
                positive_count += label

        if query_number % 100 == 0:
            print(f"[{split_name}] processed {query_number}/{len(queries)} queries")

    summary = {
        "split": split_name,
        "query_count": len(queries),
        "unique_query_groups": len(set(group_ids)),
        "sample_count": len(samples),
        "positive_samples": int(positive_count),
        "negative_samples": int(len(labels) - positive_count),
        "positive_rate": float(np.mean(labels)) if labels else 0.0,
        "strategies": list(STRATEGIES),
        "top_k_values": list(TOP_K_VALUES),
        "base_retrieval_calls_per_query": 2,
        "hybrid_fusions_per_query": len(TOP_K_VALUES),
    }
    return samples, labels, group_ids, summary


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_data_manifest():
    candidates = [
        Path("datasets/external/fiqa/corpus.jsonl"),
        Path("datasets/external/fiqa/queries.jsonl"),
        Path("datasets/external/fiqa/qrels/train.tsv"),
        Path("datasets/external/fiqa/qrels/dev.tsv"),
        Path("datasets/processed/fiqa_all-MiniLM-L6-v2_embeddings.npy"),
        Path("datasets/processed/fiqa_all-MiniLM-L6-v2_embedding_metadata.pkl"),
        Path("datasets/processed/fiqa_bm25s_metadata.pkl"),
    ]
    bm25_index_dir = Path("datasets/processed/fiqa_bm25s_index")
    if bm25_index_dir.exists():
        candidates.extend(sorted(path for path in bm25_index_dir.rglob("*") if path.is_file()))
    manifest = []
    for path in candidates:
        if path.is_file():
            manifest.append({
                "path": path.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    return manifest


def package_versions():
    packages = ("numpy", "scikit-learn", "bm25s", "sentence-transformers", "beir")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions

def main():
    print("=" * 68)
    print("FIQA V2 EVIDENCE CALIBRATOR — TRAIN / GROUP HOLDOUT / DEV")
    print("=" * 68)

    dataset = BEIRDataset(name=DATASET_NAME)
    train_corpus, train_queries, train_qrels = dataset.load(split="train")
    if set(train_queries) != set(train_qrels):
        raise ValueError("FiQA train queries and qrels query IDs are not aligned.")
    retrievers, corpus_size = build_retrievers(train_corpus)
    print(f"Corpus documents: {corpus_size}")

    train_samples, train_labels, train_groups, train_summary = collect_samples(
        train_queries, train_qrels, retrievers, "train"
    )

    # Reload only the official dev queries/qrels; the retrieval indexes remain fixed.
    _, dev_queries, dev_qrels = dataset.load(split="dev")
    if set(dev_queries) != set(dev_qrels):
        raise ValueError("FiQA dev queries and qrels query IDs are not aligned.")
    query_overlap = set(train_queries) & set(dev_queries)
    if query_overlap:
        raise ValueError(
            f"FiQA train/dev query leakage detected: {len(query_overlap)} overlapping IDs."
        )
    dev_samples, dev_labels, dev_groups, dev_summary = collect_samples(
        dev_queries, dev_qrels, retrievers, "dev"
    )

    calibrator = EvidenceCalibrator()
    calibrator.fit(
        samples=train_samples,
        labels=train_labels,
        group_ids=train_groups,
        calibration_fraction=0.20,
        random_state=42,
    )
    threshold_metrics = calibrator.select_threshold(
        samples=dev_samples,
        labels=dev_labels,
        split="dev",
        objective="f1",
    )
    dev_probability_metrics = calibrator.probability_metrics(
        dev_samples,
        dev_labels,
        number_of_bins=10,
        baseline_probability=float(np.mean(train_labels)),
    )

    artifact_metadata = {
        "label_definition": LABEL_DEFINITION,
        "threshold_objective": "maximum dev F1; ties prefer precision then higher threshold",
        "threshold_selection_split": "dev",
        "probability_calibration_split": "query-group holdout from train",
        "strategies": list(STRATEGIES),
        "top_k_values": list(TOP_K_VALUES),
        "hybrid_fusion_method": "weighted (matches current benchmark runtime configuration)",
        "query_grouping_key": "BEIR query_id",
        "base_model": {
            "class": "sklearn.linear_model.LogisticRegression",
            "max_iter": 2000,
            "class_weight": None,
            "random_state": 42,
        },
        "platt_model": {
            "class": "sklearn.linear_model.LogisticRegression",
            "C": 1e6,
            "max_iter": 2000,
            "class_weight": None,
            "random_state": 42,
        },
        "embedding_model": f"sentence-transformers/{EMBEDDING_MODEL_NAME}",
        "package_versions": package_versions(),
        "data_manifest": build_data_manifest(),
    }
    calibrator.save(
        path=str(CALIBRATOR_PATH),
        dataset=DATASET_NAME,
        split="train",
        version="v2",
        metadata=artifact_metadata,
    )

    artifact_sha256 = hashlib.sha256(CALIBRATOR_PATH.read_bytes()).hexdigest()
    report = {
        "dataset": DATASET_NAME,
        "artifact_version": "v2",
        "artifact_path": str(CALIBRATOR_PATH),
        "artifact_sha256": artifact_sha256,
        "training": train_summary,
        "development": dev_summary,
        "grouped_fit": calibrator.training_metadata,
        "threshold_selection": threshold_metrics,
        "development_probability_metrics": dev_probability_metrics,
        "label_definition": LABEL_DEFINITION,
        "train_dev_query_overlap_count": len(query_overlap),
        "test_split_used": False,
        "package_versions": package_versions(),
        "data_manifest": artifact_metadata["data_manifest"],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print("\nTraining summary:", json.dumps(train_summary, indent=2))
    print("\nDevelopment summary:", json.dumps(dev_summary, indent=2))
    print("\nGrouped fit:", json.dumps(calibrator.training_metadata, indent=2))
    print("\nDev threshold:", json.dumps(threshold_metrics, indent=2))
    print("\nDev probability metrics:", json.dumps(dev_probability_metrics, indent=2))
    print(f"\nCalibrator saved: {CALIBRATOR_PATH}")
    print(f"Report saved: {REPORT_PATH}")
    print(f"Artifact SHA-256: {artifact_sha256}")


if __name__ == "__main__":
    main()
