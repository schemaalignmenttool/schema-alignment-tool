"""Baseline LLM-only schema alignment approach."""

from __future__ import annotations

import io
import json
from textwrap import dedent
from typing import Any, Dict, List

import pandas as pd

try:  # pragma: no cover - optional dependency at runtime
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None

_DATASET_EXCERPT_ROWS = 50

try:  # pragma: no cover - import helpers when packaged
    from .pipeline_common import _detect_dataset_format, _load_dataset
except ImportError:  # pragma: no cover - fallback for direct execution
    from pipeline_common import _detect_dataset_format, _load_dataset  # type: ignore

try:
    from .llm_pipeline import (
        _init_openai_client,
        _normalize_field_mappings,
        _parse_llm_json,
    )
except ImportError:  # pragma: no cover
    from llm_pipeline import (  # type: ignore
        _init_openai_client,
        _normalize_field_mappings,
        _parse_llm_json,
    )


_BASELINE_SYSTEM_PROMPT = dedent(
    """
    Role and goal
    - Role: straightforward LLM-only schema alignment and data value transformation helper.
    - Goal: deliver a single-pass best-effort alignment between the source and target
      datasets, returning brief reasoning and an aligned dataset sample without
      elaborate agent-style planning.

    Response contract (instruction prompting)
    - Always respond with JSON (no markdown) using this structure:
      {
        "steps": [
          {"step": "<short label>", "details": "<what you examined>"},
          ...
        ],
        "field_mappings": [
          {"source": "<source column>", "target": "<target column>", "confidence": 0.0-1.0, "notes": "<rationale>"}
        ],
        "integration_decision": "integrate" | "not_integrate",
        "integration_reason": "<why you made that decision>",
        "integrated_data": "<CSV or JSON string for the aligned dataset, matching the target file format>"
      }
    - Capture your chain-of-thought in the ordered `steps` list so the user can
      follow your reasoning and assumptions.
    - If you cannot integrate, set "integration_decision" to "not_integrate",
      explain why in "integration_reason" and return an empty string for
      "integrated_data".
    """
)


def _summarize_dataframe(name: str, df) -> str:
    """Produce a compact textual summary of a dataframe."""

    lines = [
        f"Dataset name: {name}",
        f"Row count: {len(df)}",
        f"Column count: {len(df.columns)}",
        "Columns:",
    ]
    for column in df.columns:
        dtype = str(df[column].dtype)
        samples = df[column].dropna().astype(str).head(3).tolist()
        sample_text = ", ".join(samples) if samples else "n/a"
        lines.append(f"- {column} | type={dtype} | sample={sample_text}")
    if not df.empty:
        sample_records = df.head(3).to_dict(orient="records")
        lines.append("Sample records:")
        lines.append(json.dumps(sample_records, ensure_ascii=False, indent=2, default=str))
    return "\n".join(lines)


def _baseline_few_shot_example(dataset_format: str) -> str:
    is_json = dataset_format == "json"
    integrated_sample = (
        json.dumps(
            [
                {"city_name": "Paris", "temp_f": 68.0},
                {"city_name": "London", "temp_f": 64.4},
            ],
            ensure_ascii=False,
        )
        if is_json
        else "city_name,temp_f\nParis,68.0\nLondon,64.4"
    )
    target_label = "JSON" if is_json else "CSV"

    return dedent(
        f"""
        ## Few-shot example (adapt columns to the uploaded datasets)
        steps: [
          {{"step": "Inspect columns", "details": "Identified city + Celsius columns"}},
          {{"step": "Convert units", "details": "temp_f = temp_c * 9/5 + 32; rename city to city_name"}}
        ]
        field_mappings: [
          {{"source": "city", "target": "city_name", "confidence": 0.74, "notes": "City label preserved"}},
          {{"source": "temp_c", "target": "temp_f", "confidence": 0.78, "notes": "Unit conversion"}}
        ]
        integrated_data: "{integrated_sample}"  # {target_label} string respecting the target schema
        """
    ).strip()


def _build_prompt(
    source_name: str,
    target_name: str,
    source_summary: str,
    target_summary: str,
    dataset_format: str,
    extra_context: str,
    source_dataset_excerpt: str,
    target_dataset_excerpt: str,
    source_format_label: str,
    target_format_label: str,
    excerpt_row_limit: int,
) -> str:
    few_shot_example = _baseline_few_shot_example(dataset_format)
    instructions = dedent(
        f"""
        ## Role and goal
        - Act as the integration specialist in a simple, single-shot LLM capacity: align the source dataset to the target dataset and summarise your thought process briefly in the `steps` list without elaborate agent loops.

        ## Task
        Transform the provided source schema into the target schema whenever a structural or semantic correspondence is possible.
        Derive and apply any required data value transformations based on direct analysis of the data, including patterns,
        distributions, and semantic dependencies. Use textual descriptions and semantic models only as auxiliary context to
        refine mappings and transformations. Use your world knowledge for schema alignment and transformations. Keep the reasoning concise and avoid multi-stage self-directed tasks.

        Type fidelity: mirror the target dataset's stored representations when deciding dtypes and serialising values. If the
        target keeps numeric-looking values as strings (including coordinates, identifiers, codes, or IDs), keep them as strings
        in the aligned output even when the logical type seems numeric.

        ## Output format
        - Always respond with valid JSON (no markdown).
        - Use the "integrated_data" field to return the aligned dataset as {'CSV' if dataset_format == 'csv' else 'JSON'}.
        - If the target schema is CSV, the payload should be CSV rows; if the target schema is JSON, return a JSON string keyed by the target schema.

        ## Source dataset summary
        {source_summary}

        ## Target dataset summary
        {target_summary}

        ## Source dataset excerpt ({source_format_label}, first {excerpt_row_limit} row(s))
        {source_dataset_excerpt}

        ## Target dataset excerpt ({target_format_label}, first {excerpt_row_limit} row(s))
        {target_dataset_excerpt}

        {few_shot_example}
        """
    )
    if extra_context.strip():
        instructions += "\n## Additional context\n" + extra_context.strip()
    return instructions


def _format_dataset_excerpt(
    df: pd.DataFrame, dataset_format: str, max_rows: int
) -> str:
    excerpt_df = df.head(max_rows)
    if dataset_format == "json":
        return excerpt_df.to_json(orient="records", force_ascii=False)
    return excerpt_df.to_csv(index=False)


def _safe_detect_dataset_format(filename: str, default: str) -> str:
    try:
        return _detect_dataset_format(filename)
    except ValueError:
        return default


def _collect_baseline_steps(llm_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    raw_steps = llm_payload.get("steps")
    if isinstance(raw_steps, list):
        for entry in raw_steps:
            if isinstance(entry, dict):
                label = str(entry.get("step", "LLM Step")).strip() or "LLM Step"
                details = entry.get("details", "")
                steps.append({"step": label, "details": details})
            else:
                steps.append({"step": "LLM Step", "details": str(entry)})
    return steps


def _merge_with_target_dataset(
    target_df: pd.DataFrame, transformed_df: pd.DataFrame, merge_with_target: bool
) -> pd.DataFrame:
    """Align transformed rows to the target schema and optionally append them."""

    target_reset = target_df.reset_index(drop=True)
    transformed_reset = transformed_df.reset_index(drop=True)
    target_columns = list(target_df.columns)

    if target_columns:
        aligned_transformed = transformed_reset.reindex(columns=target_columns)
        if not merge_with_target:
            return aligned_transformed[target_columns]

        if not target_reset.empty and len(aligned_transformed) >= len(target_reset):
            head_slice = aligned_transformed.head(len(target_reset)).reset_index(drop=True)
            if head_slice.equals(target_reset):
                return aligned_transformed[target_columns]

        merged = pd.concat([target_reset, aligned_transformed], ignore_index=True, sort=False)
        return merged[target_columns]

    if not merge_with_target:
        return transformed_reset

    return pd.concat([target_reset, transformed_reset], ignore_index=True, sort=False)


def _run_baseline_llm(
    source_content: bytes,
    source_name: str,
    target_content: bytes,
    target_name: str,
    source_description: bytes | None,
    source_semantic: bytes | None,
    target_description: bytes | None,
    target_semantic: bytes | None,
    integration_mode: str = "convert_only",
) -> Dict[str, Any]:
    src_df = _load_dataset(source_content, source_name)
    tgt_df = _load_dataset(target_content, target_name)

    dataset_format = _safe_detect_dataset_format(target_name, "csv")
    source_format = _safe_detect_dataset_format(source_name, "csv")
    target_format = dataset_format
    merge_with_target = integration_mode == "merge"

    steps: List[Dict[str, Any]] = [
        {
            "step": "Baseline Preparation",
            "details": (
                f"Loaded source dataset '{source_name}' ({len(src_df.columns)} column(s), {len(src_df)} row(s))"
            ),
        },
        {
            "step": "Baseline Preparation",
            "details": (
                f"Loaded target dataset '{target_name}' ({len(tgt_df.columns)} column(s), {len(tgt_df)} row(s))"
            ),
        },
    ]

    src_summary = _summarize_dataframe(source_name, src_df)
    tgt_summary = _summarize_dataframe(target_name, tgt_df)
    source_excerpt = _format_dataset_excerpt(src_df, source_format, _DATASET_EXCERPT_ROWS)
    target_excerpt = _format_dataset_excerpt(tgt_df, target_format, _DATASET_EXCERPT_ROWS)
    extra_sections: List[str] = []
    for label, payload in (
        (f"Source description for {source_name}", source_description),
        (f"Source semantic model for {source_name}", source_semantic),
        (f"Target description for {target_name}", target_description),
        (f"Target semantic model for {target_name}", target_semantic),
    ):
        if payload:
            text = payload.decode("utf-8", errors="ignore").strip()
            if text:
                extra_sections.append(f"{label}:\n{text}")
                steps.append(
                    {
                        "step": "Supplemental Context",
                        "details": f"Added {label.lower()} to baseline prompt ({len(text.split())} words).",
                    }
                )
    extra_context = "\n\n".join(extra_sections)

    prompt = _build_prompt(
        source_name,
        target_name,
        src_summary,
        tgt_summary,
        dataset_format,
        extra_context,
        source_excerpt,
        target_excerpt,
        source_format.upper(),
        target_format.upper(),
        _DATASET_EXCERPT_ROWS,
    )

    steps.extend(
        [
            {
                "step": "Baseline Prompt Enrichment",
                "details": (
                    "Attached source dataset excerpt "
                    f"({min(len(src_df), _DATASET_EXCERPT_ROWS)} of {len(src_df)} row(s)) to prompt."
                ),
            },
            {
                "step": "Baseline Prompt Enrichment",
                "details": (
                    "Attached target dataset excerpt "
                    f"({min(len(tgt_df), _DATASET_EXCERPT_ROWS)} of {len(tgt_df)} row(s)) to prompt."
                ),
            },
        ]
    )

    client, client_error = _init_openai_client()
    if client_error:
        raise ValueError(
            f"Embedding model unavailable: {client_error}. Configure the embedding provider before running the pipeline."
        )

    try:  # pragma: no cover - relies on external API
        response = client.chat.completions.create(
            model="gpt-5.1",
            messages=[{"role": "system", "content": _BASELINE_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            temperature=0.0,
            top_p=1.0,
            response_format={"type": "json_object"},
        )
        steps.append(
            {
                "step": "Baseline LLM Invocation",
                "details": "Requested direct answer from gpt-5.1.",
            }
        )
        raw_content = response.choices[0].message.content if response.choices else ""
    except Exception as exc:  # pragma: no cover - defensive
        error_message = f"OpenAI API call failed: {exc}"
        steps.append({"step": "Baseline LLM Invocation", "details": error_message})
        return {
            "steps": steps,
            "field_mappings": [],
            "integrated_data": "",
            "integration_decision": "not_integrate",
            "integration_reason": error_message,
        }

    llm_payload = _parse_llm_json(raw_content)
    if not llm_payload:
        message = "Received an empty or invalid JSON response from the baseline LLM."
        steps.append({"step": "Baseline LLM Parsing", "details": message})
        return {
            "steps": steps,
            "field_mappings": [],
            "integrated_data": "",
            "integration_decision": "not_integrate",
            "integration_reason": message,
        }

    steps.extend(_collect_baseline_steps(llm_payload))

    integration_decision = str(llm_payload.get("integration_decision", "not_integrate")).strip().lower()
    if integration_decision not in {"integrate", "not_integrate"}:
        integration_decision = "not_integrate"
    integration_reason = str(llm_payload.get("integration_reason", "")).strip()

    field_mappings = _normalize_field_mappings(llm_payload.get("field_mappings"))

    integrated_data = ""
    for key in ("integrated_data", "integrated_dataset_csv", "integrated_dataset_json"):
        value = llm_payload.get(key)
        if isinstance(value, str) and value.strip():
            integrated_data = value.strip()
            break

    if integration_decision == "integrate" and not integrated_data:
        integration_decision = "not_integrate"
        if not integration_reason:
            integration_reason = "Baseline LLM did not return integrated data despite claiming success."

    if integration_decision == "integrate" and integrated_data:
        try:
            if dataset_format == "json":
                provided_df = pd.read_json(io.StringIO(integrated_data))
            else:
                provided_df = pd.read_csv(io.StringIO(integrated_data))
        except Exception as exc:  # pragma: no cover - defensive guard
            message = f"Failed to parse integrated data returned by the baseline LLM: {exc}"
            steps.append({"step": "Baseline Post-processing", "details": message})
            integration_decision = "not_integrate"
            if integration_reason:
                integration_reason = f"{integration_reason} {message}".strip()
            else:
                integration_reason = message
            integrated_data = ""
        else:
            merged_df = _merge_with_target_dataset(
                tgt_df, provided_df, merge_with_target=merge_with_target
            )
            if dataset_format == "json":
                integrated_data = merged_df.to_json(
                    orient="records", force_ascii=False, indent=2
                )
            else:
                integrated_data = merged_df.to_csv(index=False)
            post_detail = (
                "Appended transformed rows to the original target dataset."
                if merge_with_target
                else "Aligned transformed rows to the target schema without merging."
            )
            steps.append(
                {
                    "step": "Baseline Post-processing",
                    "details": post_detail,
                }
            )

    return {
        "steps": steps,
        "field_mappings": field_mappings,
        "integrated_data": integrated_data,
        "integration_decision": integration_decision,
        "integration_reason": integration_reason,
    }


__all__ = ["_run_baseline_llm", "_merge_with_target_dataset"]
