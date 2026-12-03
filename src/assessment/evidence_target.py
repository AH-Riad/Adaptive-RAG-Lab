"""Shared ground-truth definition for evidence sufficiency."""

from __future__ import annotations


TWO_EVIDENCE_QUERY_TYPES = frozenset({"comparison", "multi_hop", "semantic"})


def minimum_evidence_count(query_type: str) -> int:
    """Return the minimum qrels-relevant document count for a query type."""
    return 2 if query_type in TWO_EVIDENCE_QUERY_TYPES else 1


def sufficient_evidence_label(retrieved_ids, relevance_scores, query_type: str) -> int:
    """Label whether a retrieved ranking contains sufficient qrels evidence.

    A document is relevant when its BEIR qrels grade is strictly positive.
    Duplicate retrieved IDs count only once.
    """
    relevant_ids = {
        document_id
        for document_id, grade in (relevance_scores or {}).items()
        if float(grade) > 0.0
    }
    retrieved_relevant_count = len(set(retrieved_ids) & relevant_ids)
    return int(retrieved_relevant_count >= minimum_evidence_count(query_type))
