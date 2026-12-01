"""FRAG-SED: Fragment-Level Selective LLM Verification for Streaming Social Event Detection."""

from frag_sed.algorithm import (
    CleanConstraintDSU,
    deterministic_spherical_2means,
    run_frag_sed,
)
from frag_sed.llm_client import BudgetedLLMClient, build_frag_select_prompt
from frag_sed.reranker import (
    DEFAULT_RERANKER_MODEL,
    EVENT_INSTRUCT,
    MINIMAL_INSTRUCT,
    PairScoreCache,
    Qwen3RerankerClient,
    Qwen3RerankerScorer,
    make_frag_anonymized_prompt_builder,
    parse_frag_prompt,
)
from frag_sed.summary import ClusterSummary, build_cluster_summaries

__all__ = [
    "BudgetedLLMClient",
    "CleanConstraintDSU",
    "ClusterSummary",
    "DEFAULT_RERANKER_MODEL",
    "EVENT_INSTRUCT",
    "MINIMAL_INSTRUCT",
    "PairScoreCache",
    "Qwen3RerankerClient",
    "Qwen3RerankerScorer",
    "build_cluster_summaries",
    "build_frag_select_prompt",
    "deterministic_spherical_2means",
    "make_frag_anonymized_prompt_builder",
    "parse_frag_prompt",
    "run_frag_sed",
]
