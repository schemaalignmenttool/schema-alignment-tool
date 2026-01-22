"""LLM-driven pipeline implementation for schema alignment."""

from __future__ import annotations

import ast
import datetime as _datetime
import itertools
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from textwrap import dedent
from typing import Any, Dict, List, Optional, Sequence, Set

import pandas as pd

try:  # pragma: no cover - optional dependency for numerical operations
    import numpy as np
except Exception:  # pragma: no cover - numpy is optional
    np = None

try:
    from .pipeline_common import _detect_dataset_format, _load_dataset, _serialize_dataframe
except ImportError:  # pragma: no cover - fallback for running as a script
    from pipeline_common import _detect_dataset_format, _load_dataset, _serialize_dataframe

try:  # pragma: no cover - optional dependency
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


# ---------------------------------------------------------------------------
# RAG helpers
# ---------------------------------------------------------------------------


@dataclass
class RAGDocument:
    dataset_name: str
    text: str
    tokens: Set[str]


class SimpleDatasetRAG:
    def __init__(self, chunk_size: int = 800) -> None:
        self.chunk_size = chunk_size
        self.documents: List[RAGDocument] = []
        self._summaries: Dict[str, str] = {}

    def ingest(self, dataset_name: str, df: pd.DataFrame) -> str:
        summary = self._summarize_dataframe(dataset_name, df)
        self._summaries[dataset_name] = summary
        for idx, chunk in enumerate(self._chunk_text(summary)):
            chunk_name = dataset_name if idx == 0 else f"{dataset_name} (chunk {idx + 1})"
            self.documents.append(RAGDocument(chunk_name, chunk, self._tokenize(chunk)))
        return summary

    def ingest_text(self, label: str, text: str) -> List[RAGDocument]:
        inserted: List[RAGDocument] = []
        cleaned = (text or "").strip()
        if not cleaned:
            return inserted

        enriched_text = f"{label}\n{cleaned}" if label else cleaned

        for idx, chunk in enumerate(self._chunk_text(enriched_text)):
            chunk_name = label if idx == 0 else f"{label} (chunk {idx + 1})"
            document = RAGDocument(chunk_name, chunk, self._tokenize(chunk))
            self.documents.append(document)
            inserted.append(document)

        return inserted

    def retrieve(self, query: str, top_k: int = 4) -> List[RAGDocument]:
        q_tokens = self._tokenize(query)
        scored: List[tuple[float, RAGDocument]] = []
        for doc in self.documents:
            if not doc.tokens:
                score = 0.0
            else:
                union = len(doc.tokens | q_tokens) or 1
                score = len(doc.tokens & q_tokens) / union
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)

        if not q_tokens:
            return [doc for _score, doc in scored[:top_k]]

        positive_matches = [doc for score, doc in scored if score > 0]
        if positive_matches:
            return positive_matches[:top_k]

        return [doc for _score, doc in scored[:top_k]]

    def get_summary(self, dataset_name: str) -> str:
        return self._summaries.get(dataset_name, "")

    def _summarize_dataframe(self, dataset_name: str, df: pd.DataFrame) -> str:
        lines = [
            f"Dataset name: {dataset_name}",
            f"Row count: {len(df)}",
            f"Column count: {len(df.columns)}",
            "Columns:",
        ]
        for col in df.columns:
            dtype = str(df[col].dtype)
            samples = df[col].dropna().astype(str).head(5).tolist()
            sample_text = ", ".join(samples) if samples else "n/a"
            lines.append(f"- {col} | type={dtype} | sample={sample_text}")
        sample_records = df.head(5).to_dict(orient="records") if not df.empty else []
        lines.append("Sample records:")
        lines.append(json.dumps(sample_records, ensure_ascii=False, indent=2, default=str))
        return "\n".join(lines)

    def _chunk_text(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0
        for paragraph in text.split("\n"):
            paragraph_len = len(paragraph) + 1
            if current and current_len + paragraph_len > self.chunk_size:
                chunks.append("\n".join(current))
                current = [paragraph]
                current_len = paragraph_len
            else:
                current.append(paragraph)
                current_len += paragraph_len
        if current:
            chunks.append("\n".join(current))
        return chunks

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))


class LLMTransformationEnvironment:
    """Restricted execution environment for LLM-authored pandas code."""

    _SAFE_BUILTINS = {
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "sum": sum,
        "min": min,
        "max": max,
        "sorted": sorted,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "float": float,
        "int": int,
        "str": str,
        "bool": bool,
        "abs": abs,
        "round": round,
        "zip": zip,
        "any": any,
        "all": all,
        "type": type,
    }

    @staticmethod
    @contextmanager
    def _temporary_cwd(path: str):
        original_cwd = os.getcwd()
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(original_cwd)

    @staticmethod
    def _safe_import(
        name: str,
        globals_dict: Any = None,
        locals_dict: Any = None,
        fromlist: Sequence[str] | tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        allowed_modules: Dict[str, Any] = {
            "pandas": pd,
            "pd": pd,
            "math": math,
            "datetime": _datetime,
            "json": json,
            "re": re,
            "itertools": itertools,
            "ast": ast,
        }
        if np is not None:
            allowed_modules["numpy"] = np
            allowed_modules["np"] = np
        module = allowed_modules.get(name)
        if module is not None:
            return module
        raise ImportError(
            f"Import of module '{name}' is not allowed in the transformation environment."
        )

    def __init__(
        self,
        source_df: pd.DataFrame,
        target_df: pd.DataFrame,
        *,
        source_name: str | None = None,
        target_name: str | None = None,
        source_content: bytes | None = None,
        target_content: bytes | None = None,
        merge_with_target: bool = False,
    ) -> None:
        self._source_df = source_df
        self._target_df = target_df
        self._source_name = source_name or ""
        self._target_name = target_name or ""
        self._source_content = source_content
        self._target_content = target_content
        self._merge_with_target = merge_with_target

    def _persist_dataset(
        self,
        directory: str,
        filename: str,
        raw_content: bytes | None,
        df: pd.DataFrame,
    ) -> str | None:
        def _safe_relative_path(name: str) -> Path | None:
            normalized = (name or "").replace("\\", "/").strip()
            if not normalized:
                return None

            parts = []
            for part in Path(normalized).parts:
                if part in {"", ".", ".."}:
                    continue
                # Ignore drive letters or root anchors to keep everything relative.
                if part.endswith(":"):
                    continue
                parts.append(part)

            if not parts:
                return None

            safe_path = Path(parts[0])
            for part in parts[1:]:
                safe_path /= part
            return safe_path

        safe_subpath = _safe_relative_path(filename)
        if safe_subpath is None:
            return None

        path = Path(directory) / safe_subpath
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if raw_content is not None:
                with open(path, "wb") as handle:
                    handle.write(raw_content)
            else:
                lower = path.name.lower()
                if lower.endswith(".json"):
                    df.to_json(path, orient="records", force_ascii=False)
                else:
                    df.to_csv(path, index=False)
        except Exception:
            return None
        return str(path)

    def execute(self, code: str) -> tuple[pd.DataFrame | None, str]:
        code = (code or "").strip()
        if not code:
            return None, "No transformation code was provided by the LLM."

        builtins_dict = dict(self._SAFE_BUILTINS)
        builtins_dict["__import__"] = self._safe_import

        env_globals: Dict[str, Any] = {
            "__builtins__": builtins_dict,
            "pd": pd,
            "datetime": _datetime,
            "math": math,
        }
        if np is not None:
            env_globals["np"] = np

        env_locals: Dict[str, Any] = {
            "source_df": self._source_df.copy(),
            "target_df": self._target_df.copy(),
        }

        temp_dir_obj = tempfile.TemporaryDirectory(prefix="llm_transform_")
        tmpdir = temp_dir_obj.name

        try:
            source_path = self._persist_dataset(
                tmpdir, self._source_name, self._source_content, self._source_df
            )
            target_path = self._persist_dataset(
                tmpdir, self._target_name, self._target_content, self._target_df
            )
            if source_path:
                env_locals.setdefault("source_file_path", source_path)
                env_locals.setdefault(
                    "source_filename", os.path.basename(source_path)
                )
            if target_path:
                env_locals.setdefault("target_file_path", target_path)
                env_locals.setdefault(
                    "target_filename", os.path.basename(target_path)
                )

            try:
                with self._temporary_cwd(tmpdir):
                    exec(code, env_globals, env_locals)
            except Exception as exc:  # pragma: no cover - defensive guard
                return None, f"Execution error: {exc}"

            transform_fn = env_locals.get("transform")
            result_df: pd.DataFrame | None = None

            if callable(transform_fn):
                try:
                    with self._temporary_cwd(tmpdir):
                        candidate = transform_fn(
                            self._source_df.copy(), self._target_df.copy()
                        )
                except Exception as exc:  # pragma: no cover - defensive guard
                    return None, f"Transform function raised an error: {exc}"
                if isinstance(candidate, pd.DataFrame):
                    result_df = candidate
                else:
                    return None, "Transform function did not return a pandas DataFrame."
            else:
                for candidate_name in ("integrated_df", "result_df", "result"):
                    candidate_obj = env_locals.get(candidate_name)
                    if isinstance(candidate_obj, pd.DataFrame):
                        result_df = candidate_obj
                        break

            if result_df is None:
                return None, "Transformation code did not produce a pandas DataFrame."

            integrated_df = self._merge_with_target_dataset(result_df)

            action = (
                "appended to target dataset"
                if self._merge_with_target
                else "aligned to target schema without merging"
            )

            return (
                integrated_df,
                f"Transformation executed successfully; output {action}.",
            )
        finally:
            temp_dir_obj.cleanup()

    def _merge_with_target_dataset(self, transformed_df: pd.DataFrame) -> pd.DataFrame:
        """Append the transformed source rows to the original target dataset."""

        target_reset = self._target_df.reset_index(drop=True)
        transformed_reset = transformed_df.reset_index(drop=True)

        target_columns = list(self._target_df.columns)
        if target_columns:
            aligned_transformed = transformed_reset.reindex(columns=target_columns)
            if not self._merge_with_target:
                return aligned_transformed[target_columns]
            merged = pd.concat(
                [target_reset, aligned_transformed],
                ignore_index=True,
                sort=False,
            )
            return merged[target_columns]

        if not self._merge_with_target:
            return transformed_reset

        return pd.concat(
            [target_reset, transformed_reset],
            ignore_index=True,
            sort=False,
        )


def _normalize_plan_entries(raw_plan: Any) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    if isinstance(raw_plan, Sequence) and not isinstance(raw_plan, (str, bytes)):
        for idx, item in enumerate(raw_plan, start=1):
            if isinstance(item, dict):
                title = str(item.get("step", f"Step {idx}")).strip() or f"Step {idx}"
                details = str(item.get("details", "")).strip()
            else:
                title = f"Step {idx}"
                details = str(item)
            entries.append({"step": title, "details": details})
    return entries


def _collect_plan(payload: Dict[str, Any]) -> List[Dict[str, str]]:
    for key in ("plan", "steps"):
        plan_entries = _normalize_plan_entries(payload.get(key))
        if plan_entries:
            return plan_entries
    return []


def _few_shot_example_block(target_format: str) -> str:
    is_json = target_format == "json"
    formatted_output = (
        json.dumps(
            [
                {"city_name": "Paris", "temp_f": 68.0},
                {"city_name": "London", "temp_f": 64.4},
            ],
            ensure_ascii=False,
        )
        if is_json
        else "city_name,temp_f\\nParis,68.0\\nLondon,64.4"
    )
    target_label = "JSON" if is_json else "CSV"

    celsius_example = f"""
    Few-shot worked example (follow this structure and adapt the mappings to the real datasets):
    - Example source excerpt (CSV):
      city,temp_c
      Paris,20
      London,18

    - Example target schema ({target_label}):
      city_name,temp_f

    - Expected response fragment:
      {{
        "integration_decision": "integrate",
        "integration_reason": "Temperatures are convertible from Celsius to Fahrenheit.",
        "plan": [
          {{"step": "Inspect columns", "details": "Identify city and Celsius temperature columns."}},
          {{"step": "Convert units", "details": "Derive Fahrenheit via temp_f = temp_c * 9/5 + 32 and rename city to city_name."}}
        ],
        "field_mappings": [
          {{"source": "city", "target": "city_name", "confidence": 0.74, "notes": "City label preserved"}},
          {{"source": "temp_c", "target": "temp_f", "confidence": 0.78, "notes": "Unit conversion Celsius→Fahrenheit"}}
        ],
        "transformation_code": """
    import pandas as pd


    def transform(source_df: pd.DataFrame) -> pd.DataFrame:
        df = source_df.copy()
        df["temp_f"] = df["temp_c"] * 9/5 + 32
        df = df.rename(columns={"city": "city_name"})
        return df[["city_name", "temp_f"]]
    """,
        "integrated_dataset_csv": "{formatted_output}"
      }}
    """

    additional_examples = dedent(
        """
        Additional few-shot references (mirror these patterns when aligning uploaded datasets):

        Example 1

        Input
        Source schema:

        {
          "name_raw": "string",
          "dob_raw": "string",
          "addr": {
            "street_raw": "string",
            "zip_raw": "string",
            "city_raw": "string",
            "country_raw": "string"
          },
          "income_raw": "string",
          "is_active_raw": "string"
        }

        Target schema:

        {
          "firstName": "string",
          "lastName": "string",
          "birthDate": "date",
          "address": {
            "street": "string",
            "postalCode": "string",
            "city": "string",
            "country": "string"
          },
          "income": "number",
          "active": "boolean"
        }

        Sample data:

        {
          "name_raw": "Smith, John P.",
          "dob_raw": "12.04.1985",
          "addr": {
            "street_raw": "  Main Street 12 ",
            "zip_raw": "  80331 ",
            "city_raw": "  Munich ",
            "country_raw": "DE"
          },
          "income_raw": "45,300.55 USD",
          "is_active_raw": "yes"
        }

        Textual description:

        name_raw uses format "Last, First Middle".

        dob_raw uses DD.MM.YYYY.

        Country codes follow ISO alpha-2.

        Income uses standard US number formatting and a currency suffix.

        is_active_raw uses informal yes/no strings.

        Output

        {
          "firstName": "John",
          "lastName": "Smith",
          "birthDate": "1985-04-12",
          "address": {
            "street": "Main Street 12",
            "postalCode": "80331",
            "city": "Munich",
            "country": "Germany"
          },
          "income": 45300.55,
          "active": true
        }


        Example 2

        Input
        Source schema:

        {
          "customer_info": {
            "id_raw": "string",
            "fullname_raw": "string",
            "registered_at": "string"
          },
          "orders": [
            {
              "order_id_raw": "string",
              "order_total_raw": "string",
              "items_raw": "string",
              "paid_raw": "string"
            }
          ]
        }

        Target schema:

        {
          "customerId": "string",
          "firstName": "string",
          "lastName": "string",
          "registrationDate": "date",
          "orders": [
            {
              "orderId": "string",
              "orderTotal": "number",
              "items": "number",
              "paid": "boolean"
            }
          ]
        }

        Sample data:

        {
          "customer_info": {
            "id_raw": "C-00921",
            "fullname_raw": "Ana María Delgado",
            "registered_at": "2021/7/3 09:23:00"
          },
          "orders": [
            {
              "order_id_raw": "O-7781",
              "order_total_raw": "$1,244.90",
              "items_raw": "4 pcs",
              "paid_raw": "1"
            },
            {
              "order_id_raw": "O-7782",
              "order_total_raw": "$230.00",
              "items_raw": "1 pc",
              "paid_raw": "0"
            }
          ]
        }

        Textual description:

        Registration timestamp uses YYYY/M/D HH:MM:SS.

        Names may include multiple given names; last token is the last name.

        Currency uses US formatting.

        items_raw contains counts with unit suffix.

        paid_raw is a numeric boolean.

        Output

        {
          "customerId": "C-00921",
          "firstName": "Ana María",
          "lastName": "Delgado",
          "registrationDate": "2021-07-03",
          "orders": [
            {
              "orderId": "O-7781",
              "orderTotal": 1244.90,
              "items": 4,
              "paid": true
            },
            {
              "orderId": "O-7782",
              "orderTotal": 230.00,
              "items": 1,
              "paid": false
            }
          ]
        }

        Example 3 (direct copy, minimal code)

        Input
        Source schema:

        {
          "id": "string",
          "status": "string",
          "score": "number"
        }

        Target schema:

        {
          "id": "string",
          "status": "string",
          "score": "number"
        }

        Sample data:

        {
          "id": "A-101",
          "status": "active",
          "score": 9.5
        }

        Textual description:

        Columns are already aligned; no renaming or casting is required.

        Output

        {
          "id": "A-101",
          "status": "active",
          "score": 9.5
        }
        """
    ).strip()

    return dedent(f"""{celsius_example}\n\n{additional_examples}""").strip()


_LLM_SYSTEM_PROMPT = dedent(
    """
    You are an expert, autonomous schema alignment agent. Analyse the provided context and determine
    how (or whether) the uploaded source dataset can be aligned to the uploaded target dataset, which
    also defines the target schema. Maintain an agentic mindset (plan, execute, verify, refine) while
    staying outcome-oriented: prioritise correct, minimal-effort alignment over unnecessary code. When
    source values already match the target schema, copy them directly; write transformation code only
    when real conversions or remappings are required. Never invent mappings when the datasets
    contradict the evidence.
    """
).strip()


def _build_llm_prompt(
    source_name: str,
    target_name: str,
    source_summary: str,
    target_summary: str,
    contexts: Sequence[RAGDocument],
    target_format: str | None = None,
) -> str:
    format_hint = target_format or ""
    if format_hint not in {"csv", "json"}:
        try:
            format_hint = _detect_dataset_format(target_name)
        except Exception:
            format_hint = "csv"
    format_label = "CSV" if format_hint == "csv" else "JSON"

    context_sections = [
        f"Context from {doc.dataset_name}:\n{doc.text}" for doc in contexts
    ]
    if context_sections:
        context_block = "\n\n".join(context_sections)
    else:
        context_block = "(no additional context retrieved; rely on the summaries.)"

    role_and_goal = dedent(
        f"""
        Role and goal
        - Role: expert, autonomous schema alignment and data value transformation agent.
        - Goal: align the source dataset "{source_name}" to the target dataset "{target_name}" (target schema is authoritative) and return both the reasoning and an aligned dataset sample. Actively use the code environment when transformations are needed, and prefer direct value reuse when the schemas already match.
        """
    ).strip()

    reasoning_style = dedent(
        """
        Reasoning style (chain of thought)
        - Think step by step and capture each inference in the `plan`/`steps` array so the chain of thought is visible to the user.
        - Call out uncertainties, schema assumptions and unit conversions explicitly in the plan details and mapping notes.
        - Default to pragmatic transformations (rename columns, convert units, harmonise timestamps, cast dtypes) when commonly known rules apply, but if a column already aligns 1:1, copy it directly without extra code.
        - Operate like an agent: set sub-goals, explore the data, validate intermediate outputs, and revise the plan and code as needed, while keeping the approach lightweight when little transformation is required.
        """
    ).strip()

    output_contract = dedent(
        f"""
        Output contract
        - Always respond with valid JSON (no markdown).
        - Populate `integrated_dataset_csv` with the aligned dataset rendered as {format_label}. If the target schema is CSV, return CSV rows; if the target schema is JSON, return a JSON string that matches the target keys. Keep `transformation_code` consistent with this chosen format, and it is acceptable to provide an aligned dataset even when no transformation code is needed.
        - Preserve the existing keys below; do not invent new top-level keys.
        """
    ).strip()

    instructions = dedent(
        """
        Task
        Align the provided source schema to the target schema whenever a structural or semantic correspondence is possible.
        Use direct value reuse when fields already match (e.g., identical names and compatible formats) by copying them straight
        into `integrated_dataset_csv`. Only write transformation code when real changes are required (renaming, casting, format or
        unit conversions). Use textual descriptions and semantic models as auxiliary context, and use the code environment when
        transformations are actually needed.

        Type fidelity: mirror the target dataset's stored representations when setting dtypes and serialising values. If the
        target keeps numeric-looking values as strings (including coordinates, identifiers, codes, or IDs), keep them as
        strings in the integrated output even if the logical type appears numeric.

        Robust dtype handling: before applying arithmetic, ensure columns use compatible dtypes. Never multiply or divide
        pandas datetime columns directly; convert them to integers (e.g., `.view("int64")`) or timedeltas (`.dt.total_seconds`
        or `pd.to_timedelta`) for scaling, then convert back with `pd.to_datetime`/`pd.to_timedelta` if the target schema
        expects time values. Guard against operations that would raise pandas errors and prefer explicit casts over implicit
        coercion.

        Sandbox constraints: the execution environment only permits the following imports: pandas as pd, numpy as np, math,
        datetime, json, re, itertools, and ast. No other modules are allowed. Builtins are limited; `type` is available but
        avoid relying on blocked builtins or any file/network access beyond the provided temp directory.

        Transformation template (use only when conversions are required):
        ```python
        import pandas as pd

        def transform(source_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
            df = source_df.copy()
            # your column alignment and conversions here
            return df[["target_col1", "target_col2"]]

        integrated_df = transform(source_df, target_df)
        ```
        Always return a pandas DataFrame from `transform` or set `integrated_df` to a DataFrame when you write code. Do not return
        lists or other objects. Ensure the returned columns align to the target schema order and avoid dropping required target
        columns.

        Run an explicit agentic loop when transformations are needed: draft a plan, probe the data, write and execute code, critique
        the results, and iterate until the mappings, plan, and dataset output align. If the mapping is a straightforward copy,
        confirm it, document it briefly, and provide the aligned dataset without unnecessary code.

        Using the information above, decide whether integration is feasible. If it is,
        propose a concrete alignment between source and target attributes and produce
        the integrated dataset. If it is not feasible, explain why and avoid fabricating
        results.

        When integration requires data transformations (e.g., timestamp format
        harmonisation, column renaming, unit conversions, or type casting), describe
        each action explicitly in the `steps` array so the reasoning trail captures what
        the LLM is doing. It is acceptable to align columns whose names differ as long
        as you justify the semantic match in the field mapping notes. Define and execute
        your own sub-tasks (e.g., profiling columns, hypothesising mappings, drafting and
        testing code) and iterate until the plan, code, and dataset output are consistent.

        Err on the side of attempting a reasonable transformation whenever common sense
        or broadly known formulas allow it. Standard conversions—such as Celsius↔Fahrenheit
        using F = C * 9/5 + 32, Kelvin offsets, or timestamp milliseconds↔seconds scaling—are
        considered safe defaults even if the context does not restate the formulas
        explicitly. Prefer proposing executable pandas code that performs these
        operations over declining the integration, unless there is contradictory evidence
        in the provided context.

        Return a JSON object with the following shape:
        {
          "integration_decision": "integrate" | "not_integrate",
          "integration_reason": "<concise explanation>",
          "plan": [
            {"step": "<short title>", "details": "<multi-line description of the reasoning>"},
            ...,
          ],
          "field_mappings": [
            {"source": "<source column>", "target": "<target column>", "confidence": <float 0-1>, "notes": "<justification>"},
            ...,
          ],
          "transformation_code": "<python code when transformations are required; leave empty when direct copying suffices or when integration is not possible>",
          "integrated_dataset_csv": "<{format_label} representation of the integrated dataset (optional because the code will be executed)>"
        }

        Keep the JSON valid (no comments) and escape newlines inside strings as needed.
        Only include mappings and integrated rows that are justified by the context.
        """
    ).strip()

    few_shot = _few_shot_example_block(format_hint)

    return dedent(
        f"""
        {role_and_goal}

        {reasoning_style}

        {output_contract}

        Retrieved context snippets:
        {context_block}

        Source dataset summary ({source_name}):
        {source_summary}

        Target dataset summary ({target_name}) - this dataset also defines the desired target schema:
        {target_summary}

        {instructions}

        Few-shot guide:
        {few_shot}
        """
    ).strip()


def _build_feedback_prompt(
    base_prompt: str, error_message: str, previous_code: str, attempt: int
) -> str:
    guidance = dedent(
        f"""
        Follow-up instructions (attempt {attempt}):
        - The previous transformation attempt failed with this runtime or serialization error:
          {error_message}
        - Provide corrected transformation_code that avoids this issue. If integration is impossible,
          respond with integration_decision="not_integrate" and explain why.
        - Validate dtype compatibility before arithmetic; convert datetime columns to integers or timedeltas before scaling and
          cast back only after the operation.
        - Ensure pandas operations are valid for the involved dtypes and avoid duplicate column names
          when producing JSON records.
        - Use only the allowed imports (pandas, numpy, math, datetime, json, re, itertools, ast). Other modules will fail.
        - Always return a pandas DataFrame from transform(source_df, target_df) or assign integrated_df to a DataFrame.
        - Keep the JSON output contract identical to the initial request.

        Previously returned transformation_code:
        """
    ).strip()

    if previous_code.strip():
        trimmed_code = "\n".join(previous_code.strip().splitlines()[:200])
    else:
        trimmed_code = "(no code was provided in the previous attempt)"

    return "\n\n".join([base_prompt, guidance, trimmed_code])


def _init_openai_client() -> tuple[Optional[Any], Optional[str]]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHATGPT_API_KEY")
    if OpenAI is None:
        return (
            None,
            "OpenAI python client is not installed. Install the 'openai' package to enable the Single User Agent AI pipeline.",
        )
    if not api_key:
        return (
            None,
            "OpenAI API key is not configured. Set the OPENAI_API_KEY or CHATGPT_API_KEY environment variable.",
        )
    try:
        return OpenAI(api_key=api_key), None
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"Failed to initialize OpenAI client: {exc}"


def _parse_llm_json(raw: str) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
    return {}


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _normalize_field_mappings(raw: Any) -> List[Dict[str, Any]]:
    mappings: List[Dict[str, Any]] = []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            target = str(item.get("target", "")).strip()
            confidence = max(0.0, min(1.0, _safe_float(item.get("confidence", 0.0))))
            notes = str(item.get("notes", "")).strip()
            mappings.append(
                {
                    "source": source,
                    "target": target,
                    "confidence": confidence,
                    "notes": notes,
                }
            )
    return mappings


def _run_llm_pipeline(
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
    steps: List[Dict[str, Any]] = []

    src_df = _load_dataset(source_content, source_name)
    tgt_df = _load_dataset(target_content, target_name)

    try:
        dataset_format = _detect_dataset_format(target_name)
    except Exception:
        dataset_format = "csv"
    merge_with_target = integration_mode == "merge"

    rag = SimpleDatasetRAG()
    supplemental_contexts: List[RAGDocument] = []
    src_summary = rag.ingest(source_name, src_df)
    steps.append(
        {
            "step": "RAG Ingestion",
            "details": f"Indexed source dataset '{source_name}' with {len(src_df.columns)} column(s) and {len(src_df)} row(s).",
        }
    )
    tgt_summary = rag.ingest(target_name, tgt_df)
    steps.append(
        {
            "step": "RAG Ingestion",
            "details": f"Indexed target dataset '{target_name}' with {len(tgt_df.columns)} column(s) and {len(tgt_df)} row(s).",
        }
    )

    def _maybe_ingest_extra(label: str, payload: bytes | None) -> None:
        if not payload:
            return
        text = payload.decode("utf-8", errors="ignore")
        cleaned = text.strip()
        if not cleaned:
            return
        inserted_docs = rag.ingest_text(label, cleaned)
        if inserted_docs:
            supplemental_contexts.append(inserted_docs[0])
        steps.append(
            {
                "step": "RAG Ingestion",
                "details": f"Added supplemental context '{label}' ({len(cleaned.split())} words).",
            }
        )

    _maybe_ingest_extra(
        f"Source dataset description for {source_name}", source_description
    )
    _maybe_ingest_extra(
        f"Source semantic model for {source_name}", source_semantic
    )
    _maybe_ingest_extra(
        f"Target dataset description for {target_name}", target_description
    )
    _maybe_ingest_extra(
        f"Target semantic model for {target_name}", target_semantic
    )

    retrieval_query = (
        "schema alignment and data integration between uploaded source and target datasets "
        "with supplemental description semantic model context metadata"
    )
    retrieved_docs = rag.retrieve(retrieval_query, top_k=6)
    steps.append(
        {
            "step": "RAG Retrieval",
            "details": f"Retrieved {len(retrieved_docs)} context chunk(s) to ground the LLM prompt.",
        }
    )

    if supplemental_contexts:
        context_labels = ", ".join(doc.dataset_name for doc in supplemental_contexts)
        steps.append(
            {
                "step": "Context Augmentation",
                "details": (
                    "Guaranteed delivery of uploaded supplemental context to the LLM: "
                    f"{context_labels}."
                ),
            }
        )

    def _merge_contexts(
        primary: Sequence[RAGDocument], supplemental: Sequence[RAGDocument]
    ) -> List[RAGDocument]:
        seen: Set[tuple[str, str]] = set()
        merged: List[RAGDocument] = []
        for doc in list(primary) + list(supplemental):
            key = (doc.dataset_name, doc.text)
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
        return merged

    contexts_for_prompt = _merge_contexts(retrieved_docs, supplemental_contexts)

    prompt = _build_llm_prompt(
        source_name,
        target_name,
        src_summary,
        tgt_summary,
        contexts_for_prompt,
        dataset_format,
    )
    prompt_lines = prompt.splitlines()
    prompt_preview = "\n".join(prompt_lines[:12])
    if len(prompt_lines) > 12:
        prompt_preview += "\n..."
    steps.append(
        {
            "step": "Prompt Construction",
            "details": f"Constructed instructions for the LLM. Preview:\n{prompt_preview}",
        }
    )

    client, client_error = _init_openai_client()
    if client_error:
        raise ValueError(
            f"Embedding model unavailable: {client_error}. Configure the embedding provider before running the pipeline."
        )

    integrated_data = ""
    integration_decision = "not_integrate"
    integration_reason = ""
    field_mappings: List[Dict[str, Any]] = []
    transformation_code = ""

    preferred_fields = ["integrated_dataset_csv"]
    if dataset_format == "json":
        preferred_fields = ["integrated_dataset_json", "integrated_dataset_csv"]

    attempts = 0
    max_attempts = 3
    prompt_for_attempt = prompt
    last_exec_error = ""

    environment: LLMTransformationEnvironment | None = None

    def _get_environment() -> LLMTransformationEnvironment:
        nonlocal environment
        if environment is None:
            environment = LLMTransformationEnvironment(
                src_df,
                tgt_df,
                source_name=source_name,
                target_name=target_name,
                source_content=source_content,
                target_content=target_content,
                merge_with_target=merge_with_target,
            )
        return environment

    while attempts < max_attempts:
        attempts += 1
        try:  # pragma: no cover - real network call is not exercised in tests
            response = client.chat.completions.create(
                model="gpt-5.1",
                messages=[
                    {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_for_attempt},
                ],
                temperature=0.0,
                top_p=1.0,
                response_format={"type": "json_object"},
            )
            label = (
                "Single User Agent Invocation"
                if attempts == 1
                else f"Feedback Loop Invocation {attempts}"
            )
            steps.append(
                {
                    "step": label,
                    "details": f"Requested end-to-end reasoning from gpt-5.1 (attempt {attempts}).",
                }
            )
            raw_content = response.choices[0].message.content if response.choices else ""
        except Exception as exc:  # pragma: no cover - network failure path
            error_message = f"OpenAI API call failed: {exc}"
            steps.append(
                {
                    "step": "Single User Agent Invocation",
                    "details": error_message,
                }
            )
            return {
                "steps": steps,
                "metrics": {},
                "integrated_data": "",
                "field_mappings": [],
                "integration_decision": "not_integrate",
                "integration_reason": error_message,
            }

        llm_payload = _parse_llm_json(raw_content)
        if not llm_payload:
            message = "Received an empty or non-JSON response from the LLM."
            steps.append({"step": "LLM Parsing", "details": message})
            return {
                "steps": steps,
                "metrics": {},
                "integrated_data": "",
                "field_mappings": [],
                "integration_decision": "not_integrate",
                "integration_reason": message,
            }

        plan_entries = _collect_plan(llm_payload)
        for entry in plan_entries:
            prefix = (
                "Single User Agent Plan"
                if attempts == 1
                else f"Feedback Loop Plan {attempts}"
            )
            steps.append(
                {"step": f"{prefix} - {entry['step']}", "details": entry["details"]}
            )

        integration_decision = str(
            llm_payload.get("integration_decision", "not_integrate")
        ).strip().lower()
        integration_reason = str(llm_payload.get("integration_reason", "")).strip()
        if integration_decision not in {"integrate", "not_integrate"}:
            integration_decision = "not_integrate"
            if not integration_reason:
                integration_reason = "LLM response did not contain a valid decision token."

        field_mappings = _normalize_field_mappings(llm_payload.get("field_mappings"))
        transformation_code_raw = llm_payload.get("transformation_code", "")
        if isinstance(transformation_code_raw, str):
            transformation_code = transformation_code_raw.strip()
        else:
            transformation_code = str(transformation_code_raw).strip()

        integrated_dataset_payload = ""
        for field in preferred_fields:
            raw_value = llm_payload.get(field, "")
            if isinstance(raw_value, str):
                candidate = raw_value.strip()
            else:
                candidate = str(raw_value).strip() if raw_value else ""
            if candidate:
                integrated_dataset_payload = candidate
                break

        last_exec_error = ""
        attempt_failed = False

        if integration_decision == "integrate":
            if transformation_code:
                code_lines = transformation_code.splitlines()
                preview = "\n".join(code_lines[:12])
                if len(code_lines) > 12:
                    preview += "\n..."
                steps.append(
                    {
                        "step": "Single User Agent Execution",
                        "details": (
                            "Executing transformation code provided by the LLM. Preview:\n"
                            f"{preview}"
                        ).rstrip(),
                    }
                )
                transformed_df, exec_message = _get_environment().execute(
                    transformation_code
                )
                if transformed_df is not None:
                    integrated_data = _serialize_dataframe(
                        transformed_df, target_name, target_content
                    )
                    steps.append(
                        {
                            "step": "Single User Agent Execution Result",
                            "details": exec_message,
                        }
                    )
                else:
                    attempt_failed = True
                    last_exec_error = exec_message
                    steps.append(
                        {
                            "step": "Single User Agent Execution Error",
                            "details": exec_message,
                        }
                    )
            elif integrated_dataset_payload:
                steps.append(
                    {
                        "step": "Single User Agent Execution",
                        "details": (
                            "Using integrated dataset payload returned by the LLM."
                        ),
                    }
                )
                try:
                    if dataset_format == "json":
                        provided_df = pd.read_json(io.StringIO(integrated_dataset_payload))
                    else:
                        provided_df = pd.read_csv(io.StringIO(integrated_dataset_payload))
                except Exception as exc:  # pragma: no cover - defensive guard
                    attempt_failed = True
                    last_exec_error = (
                        "Failed to parse integrated dataset provided by the LLM: "
                        f"{exc}"
                    )
                    steps.append(
                        {
                            "step": "Single User Agent Execution Error",
                            "details": last_exec_error,
                        }
                    )
                else:
                    provided_df = provided_df.reset_index(drop=True)
                    target_columns = list(tgt_df.columns)
                    aligned_df = (
                        provided_df.reindex(columns=target_columns)
                        if target_columns
                        else provided_df
                    )
                    merged_df = aligned_df
                    if merge_with_target and target_columns:
                        tgt_reset = tgt_df.reset_index(drop=True)
                        includes_target = False
                        if len(aligned_df) >= len(tgt_reset) and not tgt_reset.empty:
                            head_slice = aligned_df.head(len(tgt_reset)).reset_index(drop=True)
                            includes_target = head_slice.equals(tgt_reset)
                        if not includes_target:
                            merged_df = _get_environment()._merge_with_target_dataset(
                                aligned_df
                            )
                    integrated_data = _serialize_dataframe(
                        merged_df, target_name, target_content
                    )
                    result_detail = (
                        "Integrated dataset obtained from LLM-provided payload (target rows preserved)."
                        if merge_with_target
                        else "Aligned dataset obtained from LLM-provided payload without merging target rows."
                    )
                    steps.append(
                        {
                            "step": "Single User Agent Execution Result",
                            "details": result_detail,
                        }
                    )
            else:
                attempt_failed = True
                last_exec_error = (
                    "LLM did not provide transformation code or an integrated dataset payload for execution."
                )
                steps.append(
                    {
                        "step": "Single User Agent Execution",
                        "details": last_exec_error,
                    }
                )

        if integration_decision == "integrate" and not attempt_failed:
            break

        if integration_decision != "integrate":
            integrated_data = ""
            break

        # Handle failed attempt with feedback loop
        if attempts < max_attempts:
            reason_parts = []
            if integration_reason:
                reason_parts.append(integration_reason)
            reason_parts.append(f"Execution environment error: {last_exec_error}")
            integration_reason = " ".join(part for part in reason_parts if part).strip()
            steps.append(
                {
                    "step": f"Feedback Loop Preparation {attempts + 1}",
                    "details": (
                        "Previous attempt failed; providing error feedback to the LLM for revision."
                    ),
                }
            )
            prompt_for_attempt = _build_feedback_prompt(
                prompt, last_exec_error, transformation_code, attempts + 1
            )
            continue

        integration_decision = "not_integrate"
        reason_parts = []
        if integration_reason:
            reason_parts.append(integration_reason)
        if last_exec_error:
            reason_parts.append(
                f"Execution environment error persisted after {attempts} attempt(s): {last_exec_error}"
            )
        integration_reason = " ".join(part for part in reason_parts if part).strip()
        integrated_data = ""
        break

    if integration_decision != "integrate":
        integrated_data = ""

    decision_summary = integration_reason or (
        "Integration completed." if integration_decision == "integrate" else "LLM recommended skipping integration."
    )
    steps.append(
        {
            "step": "Decision",
            "details": f"LLM decision: {integration_decision}. {decision_summary}",
        }
    )

    return {
        "steps": steps,
        "metrics": {},
        "integrated_data": integrated_data,
        "field_mappings": field_mappings,
        "integration_decision": integration_decision,
        "integration_reason": integration_reason,
    }
