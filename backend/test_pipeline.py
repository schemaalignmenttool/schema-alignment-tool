from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from backend.llm_pipeline import _run_llm_pipeline

from .pipeline import run_pipeline


def test_run_pipeline_llm_converts_outputs(monkeypatch) -> None:
    def _fake_llm_pipeline(*_args, **_kwargs):
        return {
            "steps": [
                {"step": "Mock Step", "details": "hello"},
            ],
            "metrics": {},
            "integrated_data": "id,name\n1,A\n",
            "field_mappings": [
                {"source": "id", "target": "id", "confidence": 0.9, "notes": "match"}
            ],
            "integration_decision": "integrate",
            "integration_reason": "mock",
        }

    monkeypatch.setattr(
        "backend.pipeline._select_runner", lambda _approach: _fake_llm_pipeline
    )
    result = run_pipeline(
        source_bytes=b"id\n1\n",
        source_name="source.csv",
        target_bytes=b"id\n5\n",
        target_name="target.csv",
    )
    assert result["integration_decision"] == "integrate"
    assert result["integrated_data"] == "id,name\n1,A\n"
    assert Path(result["integrated_data_path"]).exists()
    assert isinstance(result.get("observations"), list)
    assert result["observations"]
    with open(result["field_mappings_path"], encoding="utf-8") as handle:
        lines = [json.loads(line) for line in handle.read().splitlines() if line.strip()]
    assert lines
    mapping = lines[0]
    assert set(mapping["signals"]) == {"lexical", "semantic", "structural", "instance"}


def test_run_pipeline_llm_uses_llm_csv_payload(monkeypatch) -> None:
    csv_payload = "id,value\n3,9\n4,10\n"

    llm_response = json.dumps(
        {
            "integration_decision": "integrate",
            "integration_reason": "provided csv",
            "plan": [{"step": "CSV Merge", "details": "LLM returns integrated dataset directly."}],
            "field_mappings": [],
            "transformation_code": "",
            "integrated_dataset_csv": csv_payload,
        }
    )

    class _DummyMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _DummyChoice:
        def __init__(self, content: str) -> None:
            self.message = _DummyMessage(content)

    class _DummyResponse:
        def __init__(self, content: str) -> None:
            self.choices = [_DummyChoice(content)]

    class _DummyCompletions:
        def __init__(self, content: str) -> None:
            self._content = content

        def create(self, **_kwargs):
            return _DummyResponse(self._content)

    class _DummyChat:
        def __init__(self, content: str) -> None:
            self.completions = _DummyCompletions(content)

    class _DummyClient:
        def __init__(self, content: str) -> None:
            self.chat = _DummyChat(content)

    monkeypatch.setattr(
        "backend.llm_pipeline._init_openai_client",
        lambda: (_DummyClient(llm_response), None),
    )

    result = run_pipeline(
        source_bytes=b"id,value\n1,5\n",
        source_name="source.csv",
        target_bytes=b"id,value\n10,11\n",
        target_name="target.csv",
    )

    assert result["integration_decision"] == "integrate"
    assert result["observations"]
    csv_from_payload = pd.read_csv(io.StringIO(result["integrated_data"]))
    assert set(csv_from_payload["id"]) == {3, 4}
    df = pd.read_csv(Path(result["integrated_data_path"]))
    assert list(df.columns) == ["id", "value"]
    assert len(df) == 2
    assert set(df["id"]) == {3, 4}


def test_run_pipeline_llm_formats_json_payload(monkeypatch) -> None:
    raw_payload = "[{\"id\":1,\"vehicle\":\"bicycle\"},{\"id\":2,\"vehicle\":\"scooter\"}]"

    llm_response = json.dumps(
        {
            "integration_decision": "integrate",
            "integration_reason": "provided json",
            "plan": [
                {
                    "step": "JSON Merge",
                    "details": "LLM returns integrated dataset directly.",
                }
            ],
            "field_mappings": [],
            "transformation_code": "",
            "integrated_dataset_json": raw_payload,
        }
    )

    class _DummyMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _DummyChoice:
        def __init__(self, content: str) -> None:
            self.message = _DummyMessage(content)

    class _DummyResponse:
        def __init__(self, content: str) -> None:
            self.choices = [_DummyChoice(content)]

    class _DummyCompletions:
        def __init__(self, content: str) -> None:
            self._content = content

        def create(self, **_kwargs):
            return _DummyResponse(self._content)

    class _DummyChat:
        def __init__(self, content: str) -> None:
            self.completions = _DummyCompletions(content)

    class _DummyClient:
        def __init__(self, content: str) -> None:
            self.chat = _DummyChat(content)

    monkeypatch.setattr(
        "backend.llm_pipeline._init_openai_client",
        lambda: (_DummyClient(llm_response), None),
    )

    result = run_pipeline(
        source_bytes=b"id,vehicle\n10,bus\n",
        source_name="source.csv",
        target_bytes=b"[{\"id\":0,\"vehicle\":\"bike\"}]",
        target_name="target.json",
    )

    assert result["integration_decision"] == "integrate"
    formatted = result["integrated_data"]
    assert formatted.splitlines()[0].strip() == "["
    assert formatted.splitlines()[1].startswith("  {")
    parsed = json.loads(formatted)
    assert parsed[0]["id"] == 1
    assert parsed[1]["vehicle"] == "scooter"


def test_llm_pipeline_feedback_loop_recovers_from_error(monkeypatch) -> None:
    failure_payload = json.dumps(
        {
            "integration_decision": "integrate",
            "integration_reason": "first attempt",
            "field_mappings": [],
            "transformation_code": """
import pandas as pd


def transform(source_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    df = source_df.copy()
    df["bad"] = target_df["missing"] * 2
    return df[["id", "bad"]]
""",
        }
    )

    success_payload = json.dumps(
        {
            "integration_decision": "integrate",
            "integration_reason": "fixed",
            "field_mappings": [],
            "transformation_code": """
import pandas as pd


def transform(source_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    df = source_df.copy()
    df["value"] = df["value"] * 2
    return df[["id", "value"]]
""",
        }
    )

    class _DummyMessage:
        def __init__(self, content: str) -> None:
            self.content = content

    class _DummyChoice:
        def __init__(self, content: str) -> None:
            self.message = _DummyMessage(content)

    class _DummyResponse:
        def __init__(self, content: str) -> None:
            self.choices = [_DummyChoice(content)]

    class _SequenceCompletions:
        def __init__(self, contents: list[str]) -> None:
            self._contents = contents
            self.calls = 0

        def create(self, **_kwargs):
            content = self._contents[self.calls]
            self.calls += 1
            return _DummyResponse(content)

    class _DummyChat:
        def __init__(self, contents: list[str]) -> None:
            self.completions = _SequenceCompletions(contents)

    class _DummyClient:
        def __init__(self, contents: list[str]) -> None:
            self.chat = _DummyChat(contents)

    completions = _SequenceCompletions([failure_payload, success_payload])

    class _ClientWithSharedCompletions:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": completions})()

    monkeypatch.setattr(
        "backend.llm_pipeline._init_openai_client",
        lambda: (_ClientWithSharedCompletions(), None),
    )

    result = _run_llm_pipeline(
        b"id,value\n1,2\n",
        "source.csv",
        b"id,value\n10,20\n",
        "target.csv",
        source_description=None,
        source_semantic=None,
        target_description=None,
        target_semantic=None,
    )

    assert result["integration_decision"] == "integrate"
    assert completions.calls == 2
    assert any(
        step.get("step", "").startswith("Feedback Loop") for step in result["steps"]
    )
    df = pd.read_csv(io.StringIO(result["integrated_data"]))
    assert df.iloc[0]["value"] == 4


def test_run_pipeline_selects_baseline_runner(monkeypatch) -> None:
    invoked = {}

    def _fake_runner(*_args, **_kwargs):
        invoked["called"] = True
        return {
            "steps": [],
            "field_mappings": [],
            "integrated_data": "",
            "integration_decision": "not_integrate",
            "integration_reason": "n/a",
        }

    def _fake_selector(approach):
        assert approach == "baseline_llm"
        return _fake_runner

    monkeypatch.setattr("backend.pipeline._select_runner", _fake_selector)

    run_pipeline(
        source_bytes=b"id\n1\n",
        source_name="source.csv",
        target_bytes=b"id\n5\n",
        target_name="target.csv",
        approach="baseline_llm",
    )

    assert invoked.get("called")


def test_run_pipeline_selects_classical_runner(monkeypatch) -> None:
    invoked = {}

    def _fake_runner(*_args, **_kwargs):
        invoked["called"] = True
        return {
            "steps": [],
            "field_mappings": [],
            "integrated_data": "",
            "integration_decision": "not_integrate",
            "integration_reason": "n/a",
        }

    def _fake_selector(approach):
        assert approach == "baseline_classical"
        return _fake_runner

    monkeypatch.setattr("backend.pipeline._select_runner", _fake_selector)

    run_pipeline(
        source_bytes=b"id\n1\n",
        source_name="source.csv",
        target_bytes=b"id\n5\n",
        target_name="target.csv",
        approach="baseline_classical",
    )

    assert invoked.get("called")


def test_run_pipeline_classical_baseline_flow() -> None:
    source_csv = b"id,value\n3,9\n4,11\n"
    target_csv = b"id,value\n1,5\n2,7\n"

    result = run_pipeline(
        source_bytes=source_csv,
        source_name="source.csv",
        target_bytes=target_csv,
        target_name="target.csv",
        approach="baseline_classical",
    )

    assert result["integration_decision"] == "integrate"
    assert result["integrated_data"]
    df = pd.read_csv(io.StringIO(result["integrated_data"]))
    assert set(df["id"]) == {3, 4}
    assert Path(result["integrated_data_path"]).exists()
    assert Path(result["field_mappings_path"]).exists()


def test_llm_pipeline_errors_when_embeddings_missing(monkeypatch):
    monkeypatch.setattr(
        "backend.llm_pipeline._init_openai_client",
        lambda: (None, "embedding service missing"),
    )

    with pytest.raises(ValueError, match="embedding service missing"):
        _run_llm_pipeline(
            b"id\n1\n",
            "source.csv",
            b"id\n2\n",
            "target.csv",
            source_description=None,
            source_semantic=None,
            target_description=None,
            target_semantic=None,
        )
