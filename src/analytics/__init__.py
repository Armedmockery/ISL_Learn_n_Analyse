"""Analytics and data integration package for Member 4's Dashboard."""

from src.analytics.composition_metrics import (
    CompositionAuditSummary,
    audit_composition_tests,
    classify_composition_error,
    parse_expected_number,
    summarize_logged_compositions,
)
from src.analytics.dataset_metrics import (
    DatasetExplorerSummary,
    NumbersDatasetSummary,
    filter_dataset_manifest,
    load_dataset_explorer_summary,
    load_dataset_manifest,
    load_numbers_dataset_summary,
)
from src.analytics.learning_metrics import (
    LearningAnalyticsSummary,
    compute_learning_analytics,
    normalize_learning_events,
)
from src.analytics.model_metrics import (
    ModelEvaluationSummary,
    extract_confusion_pairs,
    extract_per_class_metrics,
    load_model_evaluation_summary,
)

__all__ = [
    "CompositionAuditSummary",
    "DatasetExplorerSummary",
    "LearningAnalyticsSummary",
    "ModelEvaluationSummary",
    "NumbersDatasetSummary",
    "audit_composition_tests",
    "classify_composition_error",
    "compute_learning_analytics",
    "extract_confusion_pairs",
    "extract_per_class_metrics",
    "filter_dataset_manifest",
    "load_dataset_explorer_summary",
    "load_dataset_manifest",
    "load_model_evaluation_summary",
    "load_numbers_dataset_summary",
    "normalize_learning_events",
    "parse_expected_number",
    "summarize_logged_compositions",
]
