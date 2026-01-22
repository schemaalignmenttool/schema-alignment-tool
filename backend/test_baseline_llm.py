"""Tests for baseline LLM helper utilities."""

import pandas as pd
import pytest

from backend.baseline_llm import _merge_with_target_dataset, _run_baseline_llm


def test_merge_with_target_dataset_appends_missing_rows():
    target_df = pd.DataFrame(
        [
            {"timestamp": 1, "value": 10},
            {"timestamp": 2, "value": 20},
        ]
    )
    transformed_df = pd.DataFrame(
        [
            {"timestamp": 3, "value": 30},
            {"timestamp": 4, "value": 40},
        ]
    )

    merged = _merge_with_target_dataset(target_df, transformed_df, merge_with_target=True)

    assert list(merged.columns) == ["timestamp", "value"]
    assert len(merged) == 4
    assert merged.iloc[-2:].to_dict("records") == [
        {"timestamp": 3, "value": 30},
        {"timestamp": 4, "value": 40},
    ]


def test_merge_with_target_dataset_respects_existing_target_rows():
    target_rows = [
        {"timestamp": 1, "value": 10},
        {"timestamp": 2, "value": 20},
    ]
    target_df = pd.DataFrame(target_rows)
    transformed_df = pd.DataFrame(target_rows + [{"timestamp": 3, "value": 30}])

    merged = _merge_with_target_dataset(target_df, transformed_df, merge_with_target=True)

    assert len(merged) == 3
    assert merged.to_dict("records") == target_rows + [{"timestamp": 3, "value": 30}]


def test_merge_with_target_dataset_aligns_without_merge():
    target_df = pd.DataFrame([{"timestamp": 1, "value": 10}])
    transformed_df = pd.DataFrame([{"timestamp": 2, "value": 30}])

    aligned = _merge_with_target_dataset(
        target_df, transformed_df, merge_with_target=False
    )

    assert list(aligned.columns) == ["timestamp", "value"]
    assert len(aligned) == 1
    assert aligned.to_dict("records") == [{"timestamp": 2, "value": 30}]


def test_baseline_llm_errors_when_embeddings_missing(monkeypatch):
    monkeypatch.setattr(
        "backend.baseline_llm._init_openai_client", lambda: (None, "no embedding backend")
    )

    with pytest.raises(ValueError, match="no embedding backend"):
        _run_baseline_llm(
            b"id\n1\n",
            "source.csv",
            b"id\n2\n",
            "target.csv",
            source_description=None,
            source_semantic=None,
            target_description=None,
            target_semantic=None,
        )
