"""Evaluation helpers implementing schema- and data-level metrics."""

from __future__ import annotations

import base64
import io
import math
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity

matplotlib.use("Agg")

try:  # pragma: no cover
    from .pipeline_common import SchemaExtractor, SchemaPreprocessor, _load_dataset
except ImportError:  # pragma: no cover
    from pipeline_common import SchemaExtractor, SchemaPreprocessor, _load_dataset  # type: ignore


def _clean_metric(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return float(value)


def _load_dataframe_from_text(payload: str, template_name: str) -> pd.DataFrame:
    if not payload.strip():
        raise ValueError("Integrated dataset is empty and cannot be evaluated.")
    return _load_dataset(payload.encode("utf-8"), template_name)


def _extract_normalized_schema(df: pd.DataFrame) -> Dict[str, Any]:
    extractor = SchemaExtractor()
    preprocessor = SchemaPreprocessor()
    return preprocessor.normalize_schema(extractor.extract(df))


def _compute_schema_metrics(
    field_mappings: Iterable[Dict[str, Any]], integrated_df: pd.DataFrame, gt_df: pd.DataFrame
) -> Dict[str, float]:
    integrated_schema = _extract_normalized_schema(integrated_df)
    gt_schema = _extract_normalized_schema(gt_df)

    gt_lookup = {info.normalized_name: original for original, info in gt_schema.items()}
    matches: set[tuple[str, str]] = set()
    for src_name, src_info in integrated_schema.items():
        tgt_name = gt_lookup.get(src_info.normalized_name)
        if tgt_name:
            matches.add((src_name, tgt_name))

    true_positive = len(matches)
    precision = true_positive / len(integrated_schema) if integrated_schema else 0.0
    recall = true_positive / len(gt_schema) if gt_schema else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _compute_data_metrics(gt_df: pd.DataFrame, integrated_df: pd.DataFrame) -> Dict[str, float]:
    return evaluate_dataset_quality(gt_df, integrated_df)


def _split_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numeric_cols]
    return numeric_cols, categorical_cols


def _find_id_column(gt_df: pd.DataFrame, integrated_df: pd.DataFrame) -> str | None:
    candidates = []
    for col in gt_df.columns:
        col_lower = col.lower()
        if col_lower == "id" or col_lower.endswith("_id"):
            if col in integrated_df.columns or col_lower in {c.lower() for c in integrated_df.columns}:
                candidates.append(col)
    return candidates[0] if candidates else None


def _align_rows(gt_df: pd.DataFrame, integrated_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    id_col = _find_id_column(gt_df, integrated_df)
    if id_col:
        int_col = next((col for col in integrated_df.columns if col.lower() == id_col.lower()), id_col)
        gt_indexed = gt_df.set_index(id_col)
        int_indexed = integrated_df.set_index(int_col)
        common_ids = gt_indexed.index.intersection(int_indexed.index)
        gt_aligned = gt_indexed.loc[common_ids].reset_index()
        integrated_aligned = int_indexed.loc[common_ids].reset_index()
        identifiers = [str(idx) for idx in common_ids]
        return gt_aligned, integrated_aligned, identifiers

    max_len = min(len(gt_df), len(integrated_df))
    identifiers = [str(idx) for idx in range(max_len)]
    return gt_df.head(max_len).reset_index(drop=True), integrated_df.head(max_len).reset_index(drop=True), identifiers


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _classification_metrics(
    gt_df: pd.DataFrame, integrated_df: pd.DataFrame, categorical_cols: List[str]
) -> tuple[float | None, float | None, Dict[str, Any], list[float]]:
    accuracies: list[float] = []
    f1_scores: list[float] = []
    confusion_details: Dict[str, Any] = {}
    semantic_scores: list[float] = []

    for col in categorical_cols:
        gt_col = gt_df[col]
        int_col = integrated_df[col] if col in integrated_df.columns else integrated_df.get(col)
        if int_col is None:
            continue
        mask = gt_col.notna() & pd.Series(int_col).notna()
        if not mask.any():
            continue
        gt_values = gt_col[mask].astype(str)
        pred_values = pd.Series(int_col)[mask].astype(str)

        accuracies.append(accuracy_score(gt_values, pred_values))
        f1_scores.append(f1_score(gt_values, pred_values, average="macro", zero_division=0))

        labels = sorted(set(gt_values.unique()).union(set(pred_values.unique())))
        matrix = confusion_matrix(gt_values, pred_values, labels=labels)
        confusion_details[col] = {
            "labels": labels,
            "matrix": matrix.tolist(),
        }

        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
        combined = list(gt_values) + list(pred_values)
        tfidf = vectorizer.fit_transform(combined)
        gt_vecs = tfidf[: len(gt_values)]
        pred_vecs = tfidf[len(gt_values) :]
        similarities = cosine_similarity(gt_vecs, pred_vecs).diagonal()
        if similarities.size:
            semantic_scores.extend(similarities.tolist())

    accuracy = float(np.mean(accuracies)) if accuracies else None
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else None
    semantic_similarity = float(np.mean(semantic_scores)) if semantic_scores else None
    return accuracy, macro_f1, confusion_details, semantic_scores


def _numeric_similarity_metrics(gt_df: pd.DataFrame, integrated_df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols, _ = _split_columns(gt_df)

    scores: list[float] = []
    rmse_per_column: Dict[str, float] = {}
    score_per_column: Dict[str, float] = {}

    for col in numeric_cols:
        if col not in integrated_df.columns:
            continue

        gt_col = _to_numeric(gt_df[col])
        int_col = _to_numeric(integrated_df[col])

        gt_notna = gt_col.notna()
        if not gt_notna.any():
            continue

        mask = gt_notna & pd.Series(int_col).notna()
        coverage = float(mask.sum()) / float(gt_notna.sum())

        if mask.any():
            gt_vals = gt_col[mask]
            int_vals = pd.Series(int_col)[mask]
            diff = gt_vals - int_vals
            rmse = float(np.sqrt(np.mean(np.square(diff))))

            scale = float(np.std(gt_vals))
            if not math.isfinite(scale) or scale == 0:
                scale = float(np.mean(np.abs(gt_vals)))
            if not math.isfinite(scale) or scale == 0:
                scale = 1.0

            normalized_error = rmse / scale
            base_score = 1.0 / (1.0 + normalized_error)
            score = float(max(0.0, min(1.0, base_score)))
        else:
            rmse = float("inf")
            score = 0.0

        score *= coverage

        scores.append(score)
        rmse_per_column[col] = rmse
        score_per_column[col] = score

    numeric_similarity = float(np.mean(scores)) if scores else None

    return {
        "numeric_similarity": numeric_similarity,
        "rmse_per_column": rmse_per_column,
        "score_per_column": score_per_column,
    }


def _render_metric_chart(title: str, metrics: list[tuple[str, float]]):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [label for label, _ in metrics]
    values = [value for _, value in metrics]
    bars = ax.bar(labels, values, color="#00bcd4")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(title, pad=18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", rotation=30)
    ax.set_xticklabels(labels, ha="right")

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom")

    fig.subplots_adjust(bottom=0.28)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200)
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


def build_aggregated_evaluation_charts(payload: Dict[str, Any]) -> Dict[str, Any]:
    aggregated = payload.get("aggregated") if isinstance(payload, dict) else None
    aggregated = aggregated if aggregated is not None else payload

    if not isinstance(aggregated, dict):
        raise ValueError("Aggregated evaluation payload must be a JSON object.")

    schema_metrics_raw = aggregated.get("schema_metrics") or {}
    data_metrics_raw = aggregated.get("data_metrics") or {}

    schema_pairs: list[tuple[str, float]] = []
    data_pairs: list[tuple[str, float]] = []

    def _collect(target: list[tuple[str, float]], source: Dict[str, Any], keys: list[tuple[str, str]]):
        for key, label in keys:
            value = source.get(key)
            if isinstance(value, (float, int)) and not math.isnan(value):
                target.append((label, float(value)))

    _collect(
        schema_pairs,
        schema_metrics_raw,
        [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
        ],
    )

    _collect(
        data_pairs,
        data_metrics_raw,
        [
            ("overall_quality", "Data-level score"),
            ("category_accuracy", "Category accuracy"),
            ("macro_f1", "Macro-F1"),
            ("semantic_similarity", "Semantic similarity"),
            ("numeric_similarity", "Numeric similarity"),
        ],
    )

    schema_chart = _render_metric_chart("Schema-level metrics", schema_pairs) if schema_pairs else None
    data_chart = _render_metric_chart("Data-level metrics", data_pairs) if data_pairs else None

    return {
        "datasets_evaluated": aggregated.get("datasetsEvaluated")
        or aggregated.get("datasets_evaluated")
        or 0,
        "schema_metrics": {label: value for label, value in schema_pairs},
        "data_metrics": {label: value for label, value in data_pairs},
        "schema_chart": schema_chart,
        "data_chart": data_chart,
    }


def evaluate_dataset_quality(df_gt: pd.DataFrame, df_synth: pd.DataFrame, use_pca: bool = True) -> Dict[str, Any]:
    """Compute data-level metrics for integrated and ground-truth datasets."""

    aligned_gt, aligned_int, _identifiers = _align_rows(df_gt, df_synth)
    _, categorical_cols = _split_columns(aligned_gt)

    category_accuracy, macro_f1, confusion_details, semantic_scores = _classification_metrics(
        aligned_gt, aligned_int, categorical_cols
    )
    semantic_similarity = float(np.mean(semantic_scores)) if semantic_scores else None

    numeric_stats = _numeric_similarity_metrics(aligned_gt, aligned_int)

    expected_components = ["category_accuracy", "numeric_similarity", "semantic_similarity"]
    metric_values = {
        "category_accuracy": category_accuracy,
        "numeric_similarity": numeric_stats.get("numeric_similarity"),
        "semantic_similarity": semantic_similarity,
    }

    components: list[float] = []
    missing_metrics: list[str] = []
    for key in expected_components:
        value = metric_values.get(key)
        if value is None:
            components.append(0.0)
            missing_metrics.append(key)
        else:
            components.append(float(value))

    overall_quality = float(np.mean(components)) if components else 0.0

    return {
        "overall_quality": overall_quality,
        "category_accuracy": category_accuracy,
        "macro_f1": macro_f1,
        "semantic_similarity": semantic_similarity,
        "numeric_similarity": numeric_stats.get("numeric_similarity"),
        **({"missing_metrics": missing_metrics} if missing_metrics else {}),
        "details": {
            "confusion": confusion_details,
            "numeric_rmse": numeric_stats["rmse_per_column"],
            "numeric_scores": numeric_stats["score_per_column"],
        },
    }


def evaluate_alignment(
    *,
    source_bytes: bytes,
    source_name: str,
    integrated_data: str,
    integrated_name: str,
    ground_truth_bytes: bytes,
    ground_truth_name: str,
    field_mappings: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    try:
        source_df = _load_dataset(source_bytes, source_name)
        gt_df = _load_dataset(ground_truth_bytes, ground_truth_name)
        integrated_df = _load_dataframe_from_text(integrated_data, integrated_name)
    except ValueError as exc:  # pragma: no cover - defensive guard for malformed uploads
        return {"error": str(exc)}

    schema_metrics = _compute_schema_metrics(field_mappings, integrated_df, gt_df)
    data_metrics = _compute_data_metrics(gt_df, integrated_df)

    return {
        "schema_metrics": schema_metrics,
        "data_metrics": data_metrics,
    }
