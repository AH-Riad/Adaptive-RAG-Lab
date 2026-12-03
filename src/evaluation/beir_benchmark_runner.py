import json
from pathlib import Path

from src.core.adaptive_context import AdaptiveContext
from src.evaluation.metrics import RetrievalMetrics
from src.assessment.evidence_target import (
    minimum_evidence_count,
    sufficient_evidence_label,
)


class BEIRBenchmarkRunner:

    PRIMARY_CUTOFF = RetrievalMetrics.PRIMARY_RANKING_CUTOFF

    def __init__(
        self,
        queries,
        qrels,
        output_dir="results",
        fixed_baseline_top_k=10,
    ):

        if not isinstance(fixed_baseline_top_k, int) or fixed_baseline_top_k < 1:
            raise ValueError("fixed_baseline_top_k must be a positive integer")

        self.queries = queries
        self.qrels = qrels
        self.fixed_baseline_top_k = fixed_baseline_top_k

        self.output_dir = Path(
            output_dir
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        (
            self.output_dir / "logs"
        ).mkdir(
            parents=True,
            exist_ok=True
        )

        (
            self.output_dir / "tables"
        ).mkdir(
            parents=True,
            exist_ok=True
        )

    def _metrics(
        self,
        retrieved_ids,
        relevant_scores
    ):

        relevant_ids = list(
            relevant_scores.keys()
        )

        precision_at_5 = RetrievalMetrics.precision_at_k(
            retrieved_ids, relevant_ids, 5
        )
        recall_at_5 = RetrievalMetrics.recall_at_k(
            retrieved_ids, relevant_ids, 5
        )
        mrr_at_5 = RetrievalMetrics.reciprocal_rank_at_k(
            retrieved_ids, relevant_ids, 5
        )
        ndcg_at_5 = RetrievalMetrics.ndcg_at_k(
            retrieved_ids, relevant_scores, 5
        )

        precision_at_10 = RetrievalMetrics.precision_at_k(
            retrieved_ids, relevant_ids, self.PRIMARY_CUTOFF
        )
        recall_at_10 = RetrievalMetrics.recall_at_k(
            retrieved_ids, relevant_ids, self.PRIMARY_CUTOFF
        )
        mrr_at_10 = RetrievalMetrics.reciprocal_rank_at_k(
            retrieved_ids, relevant_ids, self.PRIMARY_CUTOFF
        )
        ndcg_at_10 = RetrievalMetrics.ndcg_at_k(
            retrieved_ids, relevant_scores, self.PRIMARY_CUTOFF
        )

        return {
            "precision_at_5": precision_at_5,
            "recall_at_5": recall_at_5,
            "mrr_at_5": mrr_at_5,
            "ndcg_at_5": ndcg_at_5,
            "precision_at_10": precision_at_10,
            "recall_at_10": recall_at_10,
            "mrr_at_10": mrr_at_10,
            "ndcg_at_10": ndcg_at_10,
            "primary_metric": "ndcg_at_10",
            "primary_cutoff": self.PRIMARY_CUTOFF,
        }

    def evaluate_retriever(
        self,
        name,
        retriever,
        query_ids=None
    ):

        if query_ids is None:

            query_ids = list(
                self.queries.keys()
            )

        results = []

        for query_id in query_ids:

            query = self.queries[
                query_id
            ]

            original_top_k = getattr(retriever, "top_k", None)
            baseline_top_k = None
            try:
                if original_top_k is not None:
                    retriever.top_k = self.fixed_baseline_top_k
                    baseline_top_k = self.fixed_baseline_top_k

                result = retriever.retrieve(query)
            finally:
                if original_top_k is not None:
                    retriever.top_k = original_top_k

            retrieved_ids = [
                chunk.chunk_id
                for chunk
                in result.retrieved_chunks
            ]

            metrics = self._metrics(
                retrieved_ids,
                self.qrels.get(
                    query_id,
                    {}
                )
            )

            results.append({
                "system": name,
                "query_id": query_id,
                "query": query,
                **metrics,

                "initial_strategy":
                    name.lower(),

                "final_strategy":
                    name.lower(),

                "initial_top_k": baseline_top_k,

                "final_top_k": baseline_top_k,

                "planner_confidence":
                    1.0,

                "evidence_confidence":
                    None,

                "accepted":
                    None,

                "attempts":
                    1,

                "status":
                    "fixed_baseline",

                "strategy_changes":
                    0
            })

        return results

    def evaluate_d2rag(
        self,
        engine,
        query_ids=None
    ):

        if query_ids is None:

            query_ids = list(
                self.queries.keys()
            )

        results = []

        for query_id in query_ids:

            query = self.queries[
                query_id
            ]

            context = AdaptiveContext(
                query=query
            )

            context = engine.run(
                context
            )

            retrieved_ids = [
                chunk.chunk_id
                for chunk
                in context.retrieval_result.retrieved_chunks
            ]

            metrics = self._metrics(
                retrieved_ids,
                self.qrels.get(
                    query_id,
                    {}
                )
            )

            report = (
                context.decision_report
            )

            evidence = (
                context.evidence_result
            )
            query_analysis = getattr(context, "query_analysis", None) or {}
            query_type = query_analysis.get("query_type", "ambiguous")
            relevance_scores = self.qrels.get(query_id, {})
            actual_sufficient_evidence = sufficient_evidence_label(
                retrieved_ids, relevance_scores, query_type
            )
            qrels_relevant_retrieved_count = len(
                set(retrieved_ids)
                & {
                    document_id
                    for document_id, grade in relevance_scores.items()
                    if float(grade) > 0.0
                }
            )
            required_evidence_count = minimum_evidence_count(query_type)

            transitions = (
                report.get(
                    "strategy_transitions",
                    []
                )
            )

            results.append({
                "system": "D2RAG",

                "query_id": query_id,

                "query": query,

                **metrics,

                "initial_strategy":
                    report.get(
                        "initial_strategy",
                        ""
                    ),

                "final_strategy":
                    report.get(
                        "final_strategy",
                        ""
                    ),

                "initial_top_k":
                    report.get(
                        "initial_top_k",
                        0
                    ),

                "final_top_k":
                    report.get(
                        "final_top_k",
                        0
                    ),

                "planner_confidence":
                    report.get(
                        "initial_planner_confidence",
                        0.0
                    ),

                "evidence_confidence":
                    report.get(
                        "final_evidence_confidence",
                        0.0
                    ),

                "accepted":
                    evidence.accepted
                    if evidence is not None
                    else False,

                "actual_sufficient_evidence": actual_sufficient_evidence,
                "qrels_relevant_retrieved_count": qrels_relevant_retrieved_count,
                "required_evidence_count": required_evidence_count,
                "acceptance_mode": (
                    getattr(evidence, "acceptance_mode", "unknown")
                    if evidence is not None
                    else "unknown"
                ),

                "evidence_calibrator": report.get(
                    "evidence_calibrator",
                    {},
                ),

                "attempts":
                    report.get(
                        "retrieval_attempts",
                        1
                    ),

                "status":
                    report.get(
                        "adaptive_retrieval_status",
                        "unknown"
                    ),

                "strategy_changes":
                    len(transitions)
            })

        return results

    def summarize(
        self,
        results
    ):

        systems = {}

        for result in results:

            systems.setdefault(
                result["system"],
                []
            ).append(result)

        summary = {}

        metric_keys = (
            "precision_at_5",
            "recall_at_5",
            "mrr_at_5",
            "ndcg_at_5",
            "precision_at_10",
            "recall_at_10",
            "mrr_at_10",
            "ndcg_at_10",
        )

        for system, rows in (
            systems.items()
        ):

            count = len(rows)
            if count == 0:
                continue

            summary[system] = {
                "queries": count,
                **{
                    metric: sum(row[metric] for row in rows) / count
                    for metric in metric_keys
                },
                "primary_metric": "ndcg_at_10",
                "primary_cutoff": self.PRIMARY_CUTOFF,
            }

        return summary

    def save(
        self,
        results,
        filename="fiqa_benchmark_results.json"
    ):

        path = (
            self.output_dir
            / "logs"
            / filename
        )

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=2
            )

        return path