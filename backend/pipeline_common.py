"""Shared utilities for the schema alignment pipelines."""

from __future__ import annotations

import io
import json
import re
from difflib import SequenceMatcher
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

try:  # pragma: no cover - model is optional
    from sentence_transformers import SentenceTransformer

    _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v1")
except Exception:  # pragma: no cover
    _EMBED_MODEL = None

try:  # pragma: no cover - scipy optional
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_dataset(content: bytes, filename: str) -> pd.DataFrame:
    """Load CSV or JSON content into a DataFrame."""
    name = filename or "uploaded dataset"

    def _decode() -> str:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Dataset '{name}' is not valid UTF-8.") from exc

    if filename.lower().endswith(".csv"):
        try:
            return pd.read_csv(io.StringIO(_decode()))
        except pd.errors.ParserError as exc:
            raise ValueError(f"Failed to parse CSV dataset '{name}': {exc}") from exc
    if filename.lower().endswith(".json"):
        try:
            return pd.read_json(io.StringIO(_decode()))
        except ValueError as exc:
            raise ValueError(f"Failed to parse JSON dataset '{name}': {exc}") from exc
    raise ValueError("Unsupported dataset format")


def _detect_dataset_format(filename: str) -> str:
    """Return the normalised dataset format for the supplied filename."""

    suffix = Path(filename or "").suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    raise ValueError(f"Unsupported dataset format for '{filename}'.")


def _infer_json_orientation(raw_content: bytes | None) -> str:
    """Best-effort detection of the JSON orientation from the original payload."""

    if not raw_content:
        return "records"

    try:
        payload = json.loads(raw_content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "records"

    if isinstance(payload, list):
        return "records"

    if isinstance(payload, dict):
        if {"columns", "data"} <= set(payload):
            return "split"
        if {"schema", "data"} <= set(payload):
            return "table"
        if all(isinstance(value, dict) for value in payload.values()):
            return "index"
        if all(isinstance(value, list) for value in payload.values()):
            return "columns"

    return "records"


def _serialize_dataframe(
    df: pd.DataFrame, template_filename: str, template_content: bytes | None = None
) -> str:
    """Serialise ``df`` using the same container format as ``template_filename``."""

    format_hint = _detect_dataset_format(template_filename)

    if format_hint == "csv":
        return df.to_csv(index=False)

    if format_hint == "json":
        orientation = _infer_json_orientation(template_content)
        return df.to_json(orient=orientation, force_ascii=False, indent=2)

    raise ValueError(f"Unsupported dataset format for '{template_filename}'.")


# ---------------------------------------------------------------------------
# Phase 1 & 2 - Schema extraction and preprocessing
# ---------------------------------------------------------------------------


@dataclass
class NormalizedAttribute:
    original_name: str
    normalized_name: str
    data_type: str
    semantic_tokens: List[str]
    sample_values: List[str]


def _decode_text_blob(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="ignore")
    return str(data)


def _split_compound_name(text: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", text)
    text = re.sub(r"[_\-]+", " ", text)
    return text


def _tokenize_text(text: str) -> List[str]:
    expanded = _split_compound_name(text)
    tokens = re.findall(r"[A-Za-z0-9]+", expanded)
    merged_tokens: List[str] = []
    for token in tokens:
        lowered = token.lower()
        if len(lowered) > 3:
            merged_tokens.append(lowered)
            continue
        # keep short tokens when they are numeric or meaningful abbreviations
        if lowered.isdigit() or lowered in {"id", "lat", "lon", "dt"}:
            merged_tokens.append(lowered)
    return merged_tokens


def _score_context_relevance(attribute_tokens: List[str], sentence: str) -> float:
    if not sentence.strip():
        return 0.0
    sentence_tokens = _tokenize_text(sentence)
    if not sentence_tokens:
        return 0.0
    overlap = set(attribute_tokens) & set(sentence_tokens)
    if not overlap:
        return 0.0
    precision = len(overlap) / len(sentence_tokens)
    recall = len(overlap) / len(attribute_tokens)
    return 0.6 * precision + 0.4 * recall


def _derive_attribute_context(schema: Dict, description: bytes | str | None, semantic: bytes | str | None) -> Dict[str, str]:
    """Best-effort extraction of attribute-level context from text or TTL models."""

    text_blocks = [
        _decode_text_blob(description),
        _decode_text_blob(semantic),
    ]
    merged_text = "\n".join(block for block in text_blocks if block).strip()
    if not merged_text:
        return {}

    sentences = re.split(r"(?<=[.!?])\s+|\n+", merged_text)
    context: Dict[str, str] = {}
    for attr_name in schema.get("attributes", {}):
        normalized = re.sub(r"[_\-]+", " ", attr_name).lower()
        tokens = _tokenize_text(normalized)
        scored: List[Tuple[float, str]] = []
        for sentence in sentences:
            score = _score_context_relevance(tokens, sentence)
            if score > 0:
                scored.append((score, sentence.strip()))
        if scored:
            scored.sort(key=lambda item: item[0], reverse=True)
            best_sentences = [text for _, text in scored[:2] if text]
            if best_sentences:
                context[attr_name] = " ".join(best_sentences)
    return context


class SchemaExtractor:
    def extract(self, df: pd.DataFrame) -> Dict:
        schema = {"attributes": {}}
        for col in df.columns:
            sample_vals = df[col].dropna().astype(str).head(5).tolist()
            schema["attributes"][col] = {
                "data_type": str(df[col].dtype),
                "sample_values": sample_vals,
            }
        return schema


class SchemaPreprocessor:
    def __init__(self) -> None:
        self.type_mappings = {
            "int64": "integer",
            "float64": "float",
            "object": "string",
            "datetime64[ns]": "datetime",
        }
        self.stopwords = {"id", "key", "code", "num", "no", "nbr", "uuid"}
        self.thesaurus = {
            "id": {"identifier", "code", "uid"},
            "station": {"site", "station", "sensor"},
            "name": {"label", "title"},
            "temperature": {"temp", "heat"},
            "date": {"day", "dt"},
            "time": {"timestamp", "hour"},
            "location": {"position", "place", "geo", "coordinates"},
            "latitude": {"lat", "northing"},
            "longitude": {"lon", "lng", "easting"},
        }

    def _normalize_name(self, name: str) -> str:
        name = _split_compound_name(name)
        name = re.sub(r"^(tbl_|col_|fld_)", "", name.lower())
        name = re.sub(r"(_id|_key|_code)$", "", name)
        return re.sub(r"[_\-\s]+", "_", name).strip("_")

    def _extract_semantic_tokens(self, name: str) -> List[str]:
        tokens = _tokenize_text(name)
        expanded: List[str] = []
        for token in tokens:
            if token in self.stopwords:
                continue
            expanded.append(token)
            if token in self.thesaurus:
                expanded.extend(sorted(self.thesaurus[token]))
        return [t for t in expanded if t]

    @staticmethod
    def _looks_like_geo(sample_values: List[str]) -> bool:
        for value in sample_values:
            if re.search(r"\{\s*\"coordinates\"\s*:", value):
                return True
            if re.search(r"\[\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*\]", value):
                return True
        return False

    def normalize_schema(self, schema: Dict) -> Dict[str, NormalizedAttribute]:
        normalized = {}
        for attr, info in schema["attributes"].items():
            norm_name = self._normalize_name(attr)
            tokens = self._extract_semantic_tokens(attr)
            data_type = self.type_mappings.get(info["data_type"], info["data_type"])
            sample_values = [str(v) for v in info["sample_values"]]
            if self._looks_like_geo(sample_values):
                data_type = "geolocation"
                tokens.extend(["geo", "location", "coordinates"])
            normalized[attr] = NormalizedAttribute(
                original_name=attr,
                normalized_name=norm_name,
                data_type=data_type,
                semantic_tokens=tokens,
                sample_values=sample_values,
            )
        return normalized


# ---------------------------------------------------------------------------
# Phase 3 - Feature generation
# ---------------------------------------------------------------------------


class FeatureGenerator:
    def __init__(
        self,
        attribute_context: Dict[str, str] | None = None,
        tfidf_vectorizer: TfidfVectorizer | None = None,
    ) -> None:
        self.model = _EMBED_MODEL
        self.attribute_context = attribute_context or {}
        self._tfidf_vectorizer: TfidfVectorizer | None = tfidf_vectorizer

    def compose_description(self, attr: NormalizedAttribute) -> str:
        description_bits = [f"attribute {attr.normalized_name} type {attr.data_type}"]
        if attr.semantic_tokens:
            description_bits.append("tokens " + " ".join(attr.semantic_tokens))
        if attr.sample_values:
            description_bits.append("examples " + " ".join(attr.sample_values))
        context = self.attribute_context.get(attr.original_name) or self.attribute_context.get(
            attr.normalized_name, ""
        )
        if context:
            description_bits.append(f"context {context}")
        return " ".join(description_bits)

    def _generate_text_features(self, attr: NormalizedAttribute) -> np.ndarray:
        description = self.compose_description(attr)
        if self.model is None and self._tfidf_vectorizer is not None:
            vec = self._tfidf_vectorizer.transform([description]).toarray()[0]
            if np.linalg.norm(vec) != 0:
                vec = vec / np.linalg.norm(vec)
            return vec
        if self.model is None:
            vec = np.zeros(24)
            for idx, token in enumerate(description.split()):
                vec[idx % 24] += (hash(token) % 97) / 100
            if np.linalg.norm(vec) != 0:
                vec = vec / np.linalg.norm(vec)
            return vec
        return self.model.encode([description])[0]

    def _generate_semantic_features(self, attr: NormalizedAttribute) -> np.ndarray:
        vec = np.zeros(12)
        for token in attr.semantic_tokens:
            vec[hash(token) % 12] += 1
        if np.linalg.norm(vec) != 0:
            vec = vec / np.linalg.norm(vec)
        return vec

    def _generate_structural_features(self, attr: NormalizedAttribute) -> np.ndarray:
        vec = np.zeros(8)
        type_map = {"string": 0, "integer": 1, "float": 2, "datetime": 3, "geolocation": 4}
        if attr.data_type in type_map:
            vec[type_map[attr.data_type]] = 1
        vec[5] = len(attr.normalized_name)
        vec[6] = len(attr.sample_values)
        vec[7] = (
            sum(len(v) for v in attr.sample_values) / len(attr.sample_values)
            if attr.sample_values
            else 0
        )
        vec[4] = 1 if any(v.isdigit() for v in attr.sample_values) else 0
        if np.linalg.norm(vec) != 0:
            vec = vec / np.linalg.norm(vec)
        return vec

    def generate_features(self, normalized_attrs: Dict[str, NormalizedAttribute]) -> Dict[str, np.ndarray]:
        if self.model is None and self._tfidf_vectorizer is None:
            descriptions = [self.compose_description(attr) for attr in normalized_attrs.values()]
            if descriptions:
                self._tfidf_vectorizer = TfidfVectorizer(
                    max_features=128, ngram_range=(1, 2), lowercase=True
                )
                self._tfidf_vectorizer.fit(descriptions)
        features: Dict[str, np.ndarray] = {}
        for attr_name, attr_info in normalized_attrs.items():
            text_f = self._generate_text_features(attr_info)
            sem_f = self._generate_semantic_features(attr_info)
            struct_f = self._generate_structural_features(attr_info)
            features[attr_name] = np.concatenate([text_f, sem_f, struct_f])
        return features


# ---------------------------------------------------------------------------
# Phase 4 - Similarity calculation
# ---------------------------------------------------------------------------


def _cosine(u: np.ndarray, v: np.ndarray) -> float:
    if np.linalg.norm(u) == 0 or np.linalg.norm(v) == 0:
        return 0.0
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))


def _euclidean(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.linalg.norm(u - v))


class SimilarityCalculator:
    def calculate_similarity_matrix(
        self, source_features: Dict[str, np.ndarray], target_features: Dict[str, np.ndarray]
    ) -> Dict:
        matrix: Dict[str, Dict[str, float]] = {}
        for s_name, s_vec in source_features.items():
            matrix[s_name] = {}
            for t_name, t_vec in target_features.items():
                cosine_sim = _cosine(s_vec, t_vec)
                euclidean_sim = 1 - _euclidean(s_vec, t_vec) / np.sqrt(len(s_vec))
                matrix[s_name][t_name] = 0.7 * cosine_sim + 0.3 * euclidean_sim
        return {
            "matrix": matrix,
            "source_attrs": list(source_features.keys()),
            "target_attrs": list(target_features.keys()),
        }


# ---------------------------------------------------------------------------
# Phase 5 - Matching algorithm
# ---------------------------------------------------------------------------


class SchemaMatchingAlgorithm:
    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold

    @staticmethod
    def _rule_based_boost(
        mapping: Dict,
        src_attr: NormalizedAttribute | None,
        tgt_attr: NormalizedAttribute | None,
    ) -> Dict:
        if src_attr is None or tgt_attr is None:
            return mapping

        src_tokens = set(src_attr.semantic_tokens)
        tgt_tokens = set(tgt_attr.semantic_tokens)
        shared = src_tokens & tgt_tokens

        heuristic_groups = [
            {"station", "name"},
            {"temperature", "temp", "heat"},
            {"date", "time", "timestamp", "day"},
            {"latitude", "lat"},
            {"longitude", "lon", "lng"},
            {"location", "coordinates", "geo"},
            {"id", "identifier", "code"},
        ]

        boost = 0.0
        for group in heuristic_groups:
            if shared & group:
                boost += 0.05

        if src_attr.data_type == tgt_attr.data_type:
            boost += 0.05
        elif {src_attr.data_type, tgt_attr.data_type} <= {"integer", "float"}:
            boost += 0.03

        boosted = dict(mapping)
        if boost:
            boosted["confidence"] = max(0.0, min(1.0, mapping["confidence"] + boost))
            boosted["method"] = mapping.get("method", "hungarian") + "/rules"
        return boosted

    def _hungarian_matching(self, similarity_results: Dict) -> List[Dict]:
        matrix = similarity_results["matrix"]
        source_attrs = similarity_results["source_attrs"]
        target_attrs = similarity_results["target_attrs"]
        cost_matrix = np.zeros((len(source_attrs), len(target_attrs)))
        for i, s in enumerate(source_attrs):
            for j, t in enumerate(target_attrs):
                cost_matrix[i, j] = 1 - matrix[s][t]
        if linear_sum_assignment is None:
            # greedy fallback
            used_t: set[int] = set()
            row_ind = []
            col_ind = []
            for i, s in enumerate(source_attrs):
                best_j = None
                best_score = -1
                for j, t in enumerate(target_attrs):
                    if j in used_t:
                        continue
                    score = matrix[s][t]
                    if score > best_score:
                        best_score = score
                        best_j = j
                if best_j is not None:
                    used_t.add(best_j)
                    row_ind.append(i)
                    col_ind.append(best_j)
        else:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        mappings = []
        for i, j in zip(row_ind, col_ind):
            mappings.append(
                {
                    "source": source_attrs[i],
                    "target": target_attrs[j],
                    "confidence": matrix[source_attrs[i]][target_attrs[j]],
                    "method": "hungarian" if linear_sum_assignment else "greedy",
                }
            )
        return mappings

    def find_best_mappings(
        self,
        similarity_results: Dict,
        strategy: str = "hungarian",
        source_attributes: Dict[str, NormalizedAttribute] | None = None,
        target_attributes: Dict[str, NormalizedAttribute] | None = None,
    ) -> Dict:
        mappings = self._hungarian_matching(similarity_results)
        if source_attributes is not None and target_attributes is not None:
            enriched: List[Dict] = []
            for mapping in mappings:
                src_attr = source_attributes.get(mapping["source"])
                tgt_attr = target_attributes.get(mapping["target"])
                enriched.append(self._rule_based_boost(mapping, src_attr, tgt_attr))
            mappings = enriched
        mappings = [m for m in mappings if m["confidence"] >= self.threshold]
        return {"mappings": mappings}


# ---------------------------------------------------------------------------
# Phase 6 - Validation
# ---------------------------------------------------------------------------


class MatchingValidator:
    def __init__(self) -> None:
        self.validation_rules = {
            "type_consistency": self._type_consistency,
            "name_similarity": self._name_similarity,
            "value_overlap": self._value_overlap,
            "distribution_similarity": self._distribution_similarity,
        }

    @staticmethod
    def _type_consistency(src: NormalizedAttribute, tgt: NormalizedAttribute) -> Dict:
        if src.data_type == tgt.data_type:
            score = 1.0
        elif {src.data_type, tgt.data_type} <= {"integer", "float"}:
            score = 0.75
        elif "geo" in src.data_type or "geo" in tgt.data_type:
            score = 0.6 if src.data_type.startswith("geo") or tgt.data_type.startswith("geo") else 0.0
        else:
            score = 0.0
        return {"score": score}

    @staticmethod
    def _name_similarity(src: NormalizedAttribute, tgt: NormalizedAttribute) -> Dict:
        s_tokens = set(src.semantic_tokens)
        t_tokens = set(tgt.semantic_tokens)
        if not s_tokens and not t_tokens:
            base = 1.0 if src.normalized_name == tgt.normalized_name else 0.0
            ratio = SequenceMatcher(None, src.normalized_name, tgt.normalized_name).ratio()
            score = max(base, ratio)
        else:
            token_overlap = len(s_tokens & t_tokens) / len(s_tokens | t_tokens)
            ratio = SequenceMatcher(None, src.normalized_name, tgt.normalized_name).ratio()
            score = max(token_overlap, ratio)
        return {"score": score}

    @staticmethod
    def _value_overlap(src: NormalizedAttribute, tgt: NormalizedAttribute) -> Dict:
        """Evaluate numeric range overlap between sample values."""

        identifier_tokens = {"id", "identifier", "code", "uid"}
        if (identifier_tokens & set(src.semantic_tokens)) or (
            identifier_tokens & set(tgt.semantic_tokens)
        ) or (src.normalized_name in identifier_tokens and tgt.normalized_name in identifier_tokens):
            return {"score": 1.0}

        def _to_floats(values: List[str]) -> List[float]:
            floats: List[float] = []
            for v in values:
                try:
                    floats.append(float(v))
                except (TypeError, ValueError):
                    continue
            return floats

        s_vals = _to_floats(src.sample_values)
        t_vals = _to_floats(tgt.sample_values)
        if not s_vals or not t_vals:
            return {"score": 0.0}

        s_min, s_max = min(s_vals), max(s_vals)
        t_min, t_max = min(t_vals), max(t_vals)
        tolerance = 1e-6
        overlap = s_max + tolerance >= t_min and t_max + tolerance >= s_min
        score = 1.0 if overlap else 0.0
        return {"score": score}

    @staticmethod
    def _distribution_similarity(src: NormalizedAttribute, tgt: NormalizedAttribute) -> Dict:
        def _to_numeric(values: List[str]) -> List[float]:
            nums: List[float] = []
            for v in values:
                try:
                    nums.append(float(v))
                except (TypeError, ValueError):
                    continue
            return nums

        s_vals = _to_numeric(src.sample_values)
        t_vals = _to_numeric(tgt.sample_values)
        if len(s_vals) < 2 or len(t_vals) < 2:
            return {"score": 0.0}

        s_mean, t_mean = np.mean(s_vals), np.mean(t_vals)
        s_std, t_std = np.std(s_vals), np.std(t_vals)
        if s_std == 0 or t_std == 0:
            return {"score": 0.0}

        mean_diff = abs(s_mean - t_mean) / max(abs(s_mean), abs(t_mean), 1e-6)
        std_diff = abs(s_std - t_std) / max(s_std, t_std)
        score = max(0.0, 1.0 - 0.5 * mean_diff - 0.5 * std_diff)
        return {"score": score}

    def validate_mappings(
        self,
        mappings: List[Dict],
        source_normalized: Dict[str, NormalizedAttribute],
        target_normalized: Dict[str, NormalizedAttribute],
    ) -> Dict:
        results = {"valid_mappings": [], "invalid_mappings": [], "warnings": []}
        for m in mappings:
            src_info = source_normalized[m["source"]]
            tgt_info = target_normalized[m["target"]]
            score = 0.0
            details = {}
            for rule_name, rule_func in self.validation_rules.items():
                res = rule_func(src_info, tgt_info)
                details[rule_name] = res
                score += res["score"]
            score = score / len(self.validation_rules)
            record = {**m, "validation_score": score, "validation_details": details}
            if score >= 0.7:
                results["valid_mappings"].append(record)
            else:
                results["invalid_mappings"].append(record)
        return results


# ---------------------------------------------------------------------------
# Phase 7 - Integration
# ---------------------------------------------------------------------------


class SchemaIntegration:
    def create_integration_plan(self, validated_mappings: List[Dict]) -> Dict:
        plan = {"field_mappings": {}, "target_schema": {}, "transformations": {}}
        for m in validated_mappings:
            src = m["source"]
            tgt = m["target"]
            plan["field_mappings"][src] = {
                "target_field": tgt,
                "confidence": m["confidence"],
                "transformation_needed": m.get("validation_score", 1.0) < 0.9,
            }
            plan["target_schema"][tgt] = {"source_field": src, "confidence": m["confidence"]}
        return plan

    def execute_integration(
        self,
        source_data: pd.DataFrame,
        target_data: pd.DataFrame,
        plan: Dict,
        merge_with_target: bool = False,
    ) -> pd.DataFrame:
        """Transform source rows to the target schema and optionally merge them."""

        transformed_source = pd.DataFrame()

        for src, info in plan["field_mappings"].items():
            if src not in source_data.columns:
                continue

            tgt = info["target_field"]
            series = source_data[src].copy()

            if info["transformation_needed"]:
                series = series.astype(str)
            elif tgt in target_data.columns:
                target_dtype = target_data[tgt].dtype
                try:
                    series = series.astype(target_dtype)
                except (TypeError, ValueError):
                    # If casting fails we keep the original dtype to avoid data loss.
                    pass

            transformed_source[tgt] = series

        target_columns = list(target_data.columns)

        if target_columns:
            transformed_source = transformed_source.reindex(columns=target_columns)

        if not merge_with_target:
            return transformed_source

        merged = pd.concat(
            [
                target_data.reset_index(drop=True),
                transformed_source.reset_index(drop=True),
            ],
            ignore_index=True,
            sort=False,
        )

        if target_columns:
            merged = merged[target_columns]

        return merged
