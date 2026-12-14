"""A small snusemo-style semantic operator system (BKMS1 Assignment 3)."""
from .query_plan import QueryIntent, QueryParseError, FacilityRequirement, SemanticRequirement
from .domain import (
    PARK_FIELDS,
    ParsedQuery,
    QueryParser,
    SemParkFeatureExtract,
    SemSuitabilityFilter,
    build_baseline1_keyword,
    build_baseline2_unoptimized,
    build_baseline_rag,
    build_optimized,
    build_semantic_condition,
)
from .eval import field_accuracy, precision_at_k, precision_recall_f1, ranking_metrics, recall_at_k
from .llm import TRACKER, CallRecord, CostTracker, FatalLLMError, LLMClient, LLMResponse, parallel_map
from .ops_relational import (
    GroupAgg,
    KeywordExtract,
    KeywordFilter,
    ScoreRank,
    SpatialJoin,
    SQLFilter,
    haversine_m,
)
from .ops_semantic import Field, RAGFilter, SemAgg, SemExtract, SemFilter, check_columns, p_true_from_logprobs
from .pipeline import Operator, Pipeline, PipelineResult, StepResult
from .sample_data import BenchmarkDataset, load_tables, make_sample_dataset

__all__ = [
    "BenchmarkDataset", "CallRecord", "CostTracker", "FatalLLMError", "Field",
    "GroupAgg", "KeywordExtract", "KeywordFilter", "LLMClient", "LLMResponse",
    "Operator", "PARK_FIELDS", "ParsedQuery", "Pipeline", "PipelineResult",
    "QueryIntent", "QueryParseError", "FacilityRequirement", "SemanticRequirement",
    "QueryParser", "RAGFilter", "SQLFilter", "ScoreRank", "SemAgg", "SemExtract", "SemFilter",
    "SemParkFeatureExtract", "SemSuitabilityFilter", "SpatialJoin", "StepResult",
    "TRACKER", "build_baseline1_keyword", "build_baseline2_unoptimized",
    "build_baseline_rag", "build_optimized", "build_semantic_condition", "check_columns", "field_accuracy", "haversine_m",
    "load_tables", "make_sample_dataset", "p_true_from_logprobs", "parallel_map",
    "precision_at_k", "precision_recall_f1", "ranking_metrics", "recall_at_k",
]
