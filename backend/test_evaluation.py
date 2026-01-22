import math

import pandas as pd

from backend.evaluation import evaluate_alignment, evaluate_dataset_quality
from backend.pipeline import run_pipeline


def test_evaluate_alignment_uses_extracted_schemas():
    source = b"user_id,age\n1,30\n2,40\n"
    integrated = "user_id,age\n1,30\n2,40\n"
    ground_truth = b"user_id,age\n1,30\n2,40\n"

    result = evaluate_alignment(
        source_bytes=source,
        source_name="source.csv",
        integrated_data=integrated,
        integrated_name="constructed.csv",
        ground_truth_bytes=ground_truth,
        ground_truth_name="dataset_gt.csv",
        field_mappings=[],
    )

    schema_metrics = result["schema_metrics"]
    assert schema_metrics["precision"] == 1.0
    assert schema_metrics["recall"] == 1.0
    assert schema_metrics["f1"] == 1.0
    assert "integration_success" not in result


def test_run_pipeline_includes_evaluation_even_without_output(monkeypatch):
    def _fake_runner(*_args, **_kwargs):
        return {
            "steps": [{"step": "mock", "details": "pipeline"}],
            "metrics": {},
            "integrated_data": "",
            "field_mappings": [],
            "integration_decision": "integrate",
            "integration_reason": "mock",
        }

    def _fake_evaluator(**kwargs):
        return {"called": True, "integrated_data": kwargs.get("integrated_data")}

    monkeypatch.setattr("backend.pipeline._select_runner", lambda _approach: _fake_runner)
    monkeypatch.setattr("backend.pipeline.evaluate_alignment", _fake_evaluator)

    result = run_pipeline(
        source_bytes=b"id\n1\n",
        source_name="source.csv",
        target_bytes=b"id\n5\n",
        target_name="target.csv",
        ground_truth=b"id\n2\n",
        ground_truth_name="target_gt.csv",
        evaluate=True,
    )

    assert result["evaluation"] == {"called": True, "integrated_data": ""}


def test_evaluate_dataset_quality_mixed_columns():
    df_gt = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "num": [0.0, 1.0, 2.0, 3.0],
            "cat": ["a", "b", "a", "c"],
            "latitude": [50.0, 51.0, 52.0, 53.0],
            "longitude": [7.0, 8.0, 9.0, 10.0],
        }
    )
    df_synth = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "num": [0.1, 0.9, 2.1, 2.9],
            "cat": ["a", "b", "b", "c"],
            "latitude": [50.1, 50.9, 52.1, 52.9],
            "longitude": [7.2, 8.2, 9.1, 9.9],
        }
    )

    metrics = evaluate_dataset_quality(df_gt, df_synth, use_pca=False)

    assert 0 <= metrics["overall_quality"] <= 1
    assert metrics["category_accuracy"] is not None
    assert metrics["macro_f1"] is not None
    assert metrics["semantic_similarity"] is not None
    assert metrics["numeric_similarity"] is not None
    assert "missing_metrics" not in metrics


def test_evaluate_dataset_quality_missing_components():
    df_gt = pd.DataFrame({"id": [1, 2, 3], "value": [10.0, 20.0, 30.0]})
    df_synth = pd.DataFrame({"id": [1, 2, 3], "value": [10.0, 20.0, 30.0]})

    metrics = evaluate_dataset_quality(df_gt, df_synth, use_pca=False)

    assert metrics["category_accuracy"] is None
    assert metrics["semantic_similarity"] is None
    assert metrics["numeric_similarity"] == 1.0
    assert metrics["missing_metrics"] == ["category_accuracy", "semantic_similarity"]
    assert math.isclose(metrics["overall_quality"], 1.0 / 3.0)


def test_numeric_similarity_penalizes_missing_values():
    df_gt = pd.DataFrame({"id": [1, 2, 3], "value": [10.0, 20.0, 30.0]})
    df_synth = pd.DataFrame({"id": [1, 2, 3], "value": [10.0, None, 30.0]})

    metrics = evaluate_dataset_quality(df_gt, df_synth, use_pca=False)

    assert metrics["numeric_similarity"] is not None
    assert metrics["numeric_similarity"] < 1.0
    expected_score = (1.0 + (2.0 / 3.0)) / 2.0
    assert math.isclose(metrics["numeric_similarity"], expected_score, rel_tol=1e-6)
