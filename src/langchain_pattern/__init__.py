"""langchain-pattern: explainable pattern finding over unstructured text."""

from langchain_pattern.allocate import Allocation, allocate, compute_allocation
from langchain_pattern.checkpoint import CheckpointStore
from langchain_pattern.compare import acompare, compare, explain_pair, explain_pairs
from langchain_pattern.config import PatternConfig
from langchain_pattern.explain import FaithfulnessReport, aexplain, check_report
from langchain_pattern.llm import CallCounter, StructuredOutputError
from langchain_pattern.loaders import load_pdf
from langchain_pattern.pipeline import PatternFinder
from langchain_pattern.profiling import ProfilingResult, aprofile_items, evidence_found
from langchain_pattern.schema_gen import agenerate_schema
from langchain_pattern.segment import (
    asegment_documents,
    clean_text,
    items_from_records,
    segment_documents,
)
from langchain_pattern.types import (
    PatternResult,
    FeatureSpec,
    Item,
    ItemProfile,
    PairExplanation,
    RunStats,
    Schema,
    normalize_feature_name,
)

__version__ = "0.1.0"

__all__ = [
    "Allocation",
    "CallCounter",
    "CheckpointStore",
    "FaithfulnessReport",
    "PatternFinder",
    "aexplain",
    "check_report",
    "ProfilingResult",
    "StructuredOutputError",
    "acompare",
    "agenerate_schema",
    "compare",
    "explain_pair",
    "explain_pairs",
    "allocate",
    "aprofile_items",
    "compute_allocation",
    "evidence_found",
    "PatternConfig",
    "PatternResult",
    "FeatureSpec",
    "Item",
    "ItemProfile",
    "PairExplanation",
    "RunStats",
    "Schema",
    "asegment_documents",
    "clean_text",
    "items_from_records",
    "load_pdf",
    "normalize_feature_name",
    "segment_documents",
]