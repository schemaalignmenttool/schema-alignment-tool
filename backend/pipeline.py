"""Pipeline orchestration entry point."""

from __future__ import annotations

import datetime as dt
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

try:  # pragma: no cover
    from .artifacts import ArtifactRepository
except ImportError:  # pragma: no cover
    from artifacts import ArtifactRepository  # type: ignore

try:  # pragma: no cover
    from .evaluation import evaluate_alignment
except ImportError:  # pragma: no cover
    from evaluation import evaluate_alignment  # type: ignore

Runner = Any


def _import_llm_runner() -> Runner:
    try:
        from .llm_pipeline import _run_llm_pipeline

        return _run_llm_pipeline
    except ImportError:  # pragma: no cover
        from llm_pipeline import _run_llm_pipeline  # type: ignore

        return _run_llm_pipeline


def _import_baseline_runner() -> Runner:
    try:
        from .baseline_llm import _run_baseline_llm

        return _run_baseline_llm
    except ImportError:  # pragma: no cover
        from baseline_llm import _run_baseline_llm  # type: ignore

        return _run_baseline_llm


def _import_classical_runner() -> Runner:
    try:
        from .baseline_classical import _run_baseline_classical

        return _run_baseline_classical
    except ImportError:  # pragma: no cover
        from baseline_classical import _run_baseline_classical  # type: ignore

        return _run_baseline_classical


def _select_runner(approach: str | None) -> Runner:
    normalized = (approach or "single_user_agent").strip().lower()
    if normalized in {"baseline", "baseline_llm", "baseline-llm", "baseline-llm-approach"}:
        return _import_baseline_runner()
    if normalized in {
        "baseline_classical",
        "classical",
        "classical_baseline",
        "baseline-classical",
    }:
        return _import_classical_runner()
    if normalized in {"single_user_agent", "single-user-agent", "agent"}:
        return _import_llm_runner()
    raise ValueError(f"Unknown pipeline approach '{approach}'.")


def _timestamp() -> str:
    return dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _detect_format(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    raise ValueError("Unsupported dataset format")


def _normalize_integration_mode(mode: str | None) -> str:
    normalized = (mode or "convert_only").strip().lower().replace("-", "_")
    if normalized in {"convert_only", "convert"}:
        return "convert_only"
    if normalized in {"merge", "merge_with_target", "append"}:
        return "merge"
    raise ValueError(f"Unsupported integration mode '{mode}'.")


def _normalize_details(details: Any) -> Any:
    """Normalize step details for consistent downstream rendering."""

    if isinstance(details, dict):
        message = details.get("message")
        if isinstance(message, str):
            trimmed = message.strip()
            if len(details) == 1:
                return trimmed or message
            if trimmed:
                return trimmed
        return details

    if details is None:
        return ""

    if isinstance(details, (list, tuple)):
        return [str(item) for item in details]

    text = str(details)
    return text.strip() or text


def _convert_steps(raw_steps: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    converted: list[Dict[str, Any]] = []
    for index, step in enumerate(raw_steps, start=1):
        name = step.get("step") if isinstance(step, dict) else None
        converted.append(
            {
                "agent": "llm",
                "step": name or f"step_{index}",
                "details": _normalize_details(step.get("details") if isinstance(step, dict) else step),
                "ts": _timestamp(),
            }
        )
    return converted


def _derive_observations_from_steps(steps: Sequence[Dict[str, Any]]) -> list[str]:
    observations: list[str] = []
    for step in steps:
        label = step.get("step")
        details = step.get("details")
        message = None
        if isinstance(details, dict):
            raw_message = details.get("message")
            if isinstance(raw_message, str) and raw_message.strip():
                message = raw_message.strip()
            elif label:
                summary_bits = [f"{key}={value}" for key, value in details.items()]
                if summary_bits:
                    message = f"{label}: " + ", ".join(summary_bits)
        elif isinstance(details, str):
            if details.strip():
                message = details.strip()
        if not message and label:
            message = f"Completed step '{label}'."
        if message:
            observations.append(message)
    return observations


def _convert_field_mappings(raw_mappings: Iterable[Dict[str, Any]]) -> list[Dict[str, Any]]:
    converted: list[Dict[str, Any]] = []
    for item in raw_mappings:
        if not isinstance(item, dict):
            continue
        source = item.get("source_path") or item.get("source")
        target = item.get("target_path") or item.get("target")
        if not source or not target:
            continue
        source_path = source if source.startswith("source.") else f"source.{source}"
        target_path = target if target.startswith("target.") else f"target.{target}"
        confidence = float(item.get("confidence", 0.0)) if item.get("confidence") is not None else 0.0
        signals = item.get("signals") if isinstance(item.get("signals"), dict) else {}
        lexical = float(signals.get("lexical", confidence)) if signals else confidence
        semantic = float(signals.get("semantic", confidence)) if signals else confidence
        structural = float(signals.get("structural", confidence)) if signals else confidence
        instance = float(signals.get("instance", 0.0)) if signals else 0.0
        converted.append(
            {
                "source_path": source_path,
                "target_path": target_path,
                "signals": {
                    "lexical": max(0.0, min(1.0, lexical)),
                    "semantic": max(0.0, min(1.0, semantic)),
                    "structural": max(0.0, min(1.0, structural)),
                    "instance": max(0.0, min(1.0, instance)),
                },
                "confidence": max(0.0, min(1.0, confidence)),
                "notes": str(item.get("notes", "")),
            }
        )
    return converted


def _materialize_llm_result(
    raw: Dict[str, Any],
    dataset_format: str,
) -> Dict[str, Any]:
    repo = ArtifactRepository(Path(tempfile.mkdtemp(prefix="llm_run_")))
    steps = _convert_steps(raw.get("steps", []))
    steps_path = repo.write_json(steps, "steps")
    data = raw.get("integrated_data")
    integrated_data = data if isinstance(data, str) else ""
    if integrated_data.strip() and dataset_format == "json":
        try:
            parsed = json.loads(integrated_data)
        except Exception:
            pass
        else:
            integrated_data = json.dumps(parsed, ensure_ascii=False, indent=2)
    integrated_data_path = ""
    if integrated_data.strip():
        extension = "csv" if dataset_format == "csv" else "json"
        integrated_data_path = repo.write_text(
            integrated_data, "integrated-data", extension
        )
    field_mappings = _convert_field_mappings(raw.get("field_mappings", []))
    field_mappings_path = repo.write_jsonl(field_mappings, "field-mappings")
    ok_decision = raw.get("integration_decision") == "integrate" and bool(integrated_data_path)
    validation_results = {
        "ok": ok_decision,
        "violations": []
        if ok_decision
        else [
            {
                "type": "execution",
                "reason": raw.get("integration_reason", "")
                or "Single User Agent AI pipeline declined",
            }
        ],
        "summary": {
            "mappings": len(field_mappings),
        },
    }
    validation_results_path = repo.write_json(validation_results, "validation-results")
    dq_report_path = repo.write_text(
        "<html><body><h1>Single User Agent AI Quality Report</h1></body></html>",
        "dq-report",
        "html",
    )
    return {
        "steps": steps,
        "steps_path": steps_path,
        "integrated_data": integrated_data,
        "integrated_data_path": integrated_data_path,
        "field_mappings_path": field_mappings_path,
        "validation_results_path": validation_results_path,
        "dq_report_path": dq_report_path,
        "mapping_catalog_path": None,
        "lineage_graph_path": None,
        "integration_decision": raw.get("integration_decision", "not_integrate"),
        "integration_reason": raw.get("integration_reason", ""),
        "observations": _derive_observations_from_steps(steps),
    }


def run_pipeline(
    source_bytes: bytes,
    source_name: str,
    target_bytes: bytes,
    target_name: str,
    src_ttl: bytes | None = None,
    src_txt: str | None = None,
    tgt_ttl: bytes | None = None,
    tgt_txt: str | None = None,
    approach: str | None = None,
    integration_mode: str | None = None,
    ground_truth: bytes | None = None,
    ground_truth_name: str | None = None,
    evaluate: bool = False,
) -> Dict[str, Any]:
    dataset_format = _detect_format(target_name)
    runner = _select_runner(approach)
    normalized_integration_mode = _normalize_integration_mode(integration_mode)
    raw = runner(
        source_bytes,
        source_name,
        target_bytes,
        target_name,
        source_description=src_txt.encode("utf-8") if src_txt else None,
        source_semantic=src_ttl,
        target_description=tgt_txt.encode("utf-8") if tgt_txt else None,
        target_semantic=tgt_ttl,
        integration_mode=normalized_integration_mode,
    )
    evaluation_result = None
    if evaluate and ground_truth:
        evaluation_result = evaluate_alignment(
            source_bytes=source_bytes,
            source_name=source_name,
            integrated_data=raw.get("integrated_data", ""),
            integrated_name=ground_truth_name or target_name,
            ground_truth_bytes=ground_truth,
            ground_truth_name=ground_truth_name or target_name,
            field_mappings=raw.get("field_mappings", []),
        )

    materialized = _materialize_llm_result(raw, dataset_format)
    materialized["evaluation"] = evaluation_result
    return materialized
