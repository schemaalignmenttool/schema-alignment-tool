"""Classical (non-LLM) baseline pipeline for schema alignment."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any, Dict, Iterable, List

from sklearn.feature_extraction.text import TfidfVectorizer

try:  # pragma: no cover - import helpers for packaged execution
    from .pipeline_common import (
        _detect_dataset_format,
        _load_dataset,
        _serialize_dataframe,
        _derive_attribute_context,
        FeatureGenerator,
        MatchingValidator,
        SchemaExtractor,
        SchemaIntegration,
        SchemaMatchingAlgorithm,
        SchemaPreprocessor,
        SimilarityCalculator,
    )
except ImportError:  # pragma: no cover - fallback for direct execution
    from pipeline_common import (  # type: ignore
        _detect_dataset_format,
        _load_dataset,
        _serialize_dataframe,
        _derive_attribute_context,
        FeatureGenerator,
        MatchingValidator,
        SchemaExtractor,
        SchemaIntegration,
        SchemaMatchingAlgorithm,
        SchemaPreprocessor,
        SimilarityCalculator,
    )


@dataclass
class _ValidationSignals:
    lexical: float
    semantic: float
    structural: float
    instance: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "lexical": max(0.0, min(1.0, self.lexical)),
            "semantic": max(0.0, min(1.0, self.semantic)),
            "structural": max(0.0, min(1.0, self.structural)),
            "instance": max(0.0, min(1.0, self.instance)),
        }


def _step(step: str, details: str | Dict[str, Any] | Iterable[str]) -> Dict[str, Any]:
    return {"step": step, "details": details}


def _summarize_mapping_candidates(candidates: List[Dict[str, Any]]) -> str:
    if not candidates:
        return "No candidate mappings surpassed the similarity threshold."
    rows = [
        f"{c['source']} -> {c['target']} (score={c['confidence']:.2f}, method={c.get('method', 'n/a')})"
        for c in candidates
    ]
    return "Top candidate alignments:\n" + "\n".join(rows[:5])


def _extract_signals(details: Dict[str, Any]) -> _ValidationSignals:
    type_score = float(details.get("type_consistency", {}).get("score", 0.0))
    name_score = float(details.get("name_similarity", {}).get("score", 0.0))
    value_score = float(details.get("value_overlap", {}).get("score", 0.0))
    distribution_score = float(
        details.get("distribution_similarity", {}).get("score", 0.0)
    )
    semantic_score = (
        (name_score + type_score + distribution_score) / 3
        if (name_score or type_score or distribution_score)
        else name_score
    )
    return _ValidationSignals(
        lexical=name_score,
        semantic=semantic_score,
        structural=type_score,
        instance=max(value_score, distribution_score),
    )


def _prepare_field_mappings(validated: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    mappings: List[Dict[str, Any]] = []
    for record in validated:
        signals = _extract_signals(record.get("validation_details", {}))
        validation_score = float(record.get("validation_score", 0.0))
        base_conf = float(record.get("confidence", 0.0))
        combined_conf = max(0.0, min(1.0, 0.6 * base_conf + 0.4 * validation_score))
        mappings.append(
            {
                "source": record["source"],
                "target": record["target"],
                "confidence": combined_conf,
                "notes": (
                    f"Matched using {record.get('method', 'classical matching')} "
                    f"with validation score {validation_score:.2f}."
                ),
                "signals": signals.to_dict(),
            }
        )
    return mappings


def _compute_metrics(
    valid: List[Dict[str, Any]],
    invalid: List[Dict[str, Any]],
) -> Dict[str, Any]:
    scores = [float(record.get("validation_score", 0.0)) for record in valid]
    return {
        "valid_mappings": len(valid),
        "invalid_mappings": len(invalid),
        "avg_validation_score": round(mean(scores), 4) if scores else 0.0,
    }


def _run_baseline_classical(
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
    source_df = _load_dataset(source_content, source_name)
    target_df = _load_dataset(target_content, target_name)

    steps: List[Dict[str, Any]] = [
        _step(
            "Load datasets",
            [
                f"Loaded source dataset '{source_name}' with {len(source_df.columns)} column(s) and {len(source_df)} row(s).",
                f"Loaded target dataset '{target_name}' with {len(target_df.columns)} column(s) and {len(target_df)} row(s).",
            ],
        )
    ]

    extractor = SchemaExtractor()
    src_schema = extractor.extract(source_df)
    tgt_schema = extractor.extract(target_df)
    steps.append(
        _step(
            "Extract schema",
            {
                "source_columns": list(src_schema["attributes"].keys()),
                "target_columns": list(tgt_schema["attributes"].keys()),
            },
        )
    )

    preprocessor = SchemaPreprocessor()
    src_normalized = preprocessor.normalize_schema(src_schema)
    tgt_normalized = preprocessor.normalize_schema(tgt_schema)
    steps.append(
        _step(
            "Normalise schema",
            f"Generated normalized representations for {len(src_normalized)} source and {len(tgt_normalized)} target attributes.",
        )
    )

    src_context = _derive_attribute_context(src_schema, source_description, source_semantic)
    tgt_context = _derive_attribute_context(tgt_schema, target_description, target_semantic)
    shared_vectorizer: TfidfVectorizer | None = None
    probe_context = {**src_context, **tgt_context}
    probe_generator = FeatureGenerator(attribute_context=probe_context)
    if probe_generator.model is None:
        combined_attrs = list(src_normalized.values()) + list(tgt_normalized.values())
        descriptions = [probe_generator.compose_description(attr) for attr in combined_attrs]
        if descriptions:
            shared_vectorizer = TfidfVectorizer(max_features=128, ngram_range=(1, 2), lowercase=True)
            shared_vectorizer.fit(descriptions)
    steps.append(
        _step(
            "Enrich context",
            {
                "source_attributes_with_context": len(src_context),
                "target_attributes_with_context": len(tgt_context),
                "notes": "Textual descriptions and semantic models were embedded using a transformer or TF-IDF fallback.",
            },
        )
    )

    feature_generator = FeatureGenerator(
        attribute_context=src_context, tfidf_vectorizer=shared_vectorizer
    )
    src_features = feature_generator.generate_features(src_normalized)
    feature_generator = FeatureGenerator(
        attribute_context=tgt_context, tfidf_vectorizer=shared_vectorizer
    )
    tgt_features = feature_generator.generate_features(tgt_normalized)
    steps.append(
        _step(
            "Generate features",
            f"Computed feature embeddings for {len(src_features)} source and {len(tgt_features)} target attributes.",
        )
    )

    similarity = SimilarityCalculator()
    similarity_results = similarity.calculate_similarity_matrix(src_features, tgt_features)
    steps.append(
        _step(
            "Calculate similarities",
            f"Computed similarity matrix of shape {len(similarity_results['source_attrs'])}x{len(similarity_results['target_attrs'])}.",
        )
    )

    matcher = SchemaMatchingAlgorithm()
    candidate_mappings = matcher.find_best_mappings(
        similarity_results,
        source_attributes=src_normalized,
        target_attributes=tgt_normalized,
    )["mappings"]
    threshold_used = matcher.threshold
    if not candidate_mappings:
        relaxed_matcher = SchemaMatchingAlgorithm(threshold=0.45)
        candidate_mappings = relaxed_matcher.find_best_mappings(
            similarity_results,
            source_attributes=src_normalized,
            target_attributes=tgt_normalized,
        )["mappings"]
        threshold_used = relaxed_matcher.threshold
    steps.append(
        _step(
            "Match attributes",
            {
                "threshold": threshold_used,
                "candidates": _summarize_mapping_candidates(candidate_mappings),
            },
        )
    )

    validator = MatchingValidator()
    validation = validator.validate_mappings(candidate_mappings, src_normalized, tgt_normalized)
    valid_mappings = validation["valid_mappings"]
    invalid_mappings = validation["invalid_mappings"]
    warnings = list(validation.get("warnings", []))

    if not valid_mappings and invalid_mappings:
        salvage: List[Dict[str, Any]] = []
        for record in invalid_mappings:
            signals = _extract_signals(record.get("validation_details", {}))
            confidence = float(record.get("confidence", 0.0))
            if confidence >= 0.85 and signals.lexical >= 0.8 and signals.structural >= 0.8:
                updated = dict(record)
                updated["validation_score"] = max(float(updated.get("validation_score", 0.0)), 0.8)
                salvage.append(updated)
        if salvage:
            salvage_pairs = {(item["source"], item["target"]) for item in salvage}
            valid_mappings = salvage
            invalid_mappings = [
                record
                for record in invalid_mappings
                if (record["source"], record["target"]) not in salvage_pairs
            ]
            warnings.append(
                "Applied high-confidence salvage heuristic for borderline validation scores."
            )

    validation_summary = {
        "valid": len(valid_mappings),
        "invalid": len(invalid_mappings),
        "warnings": warnings,
    }
    steps.append(_step("Validate mappings", validation_summary))

    metrics = _compute_metrics(valid_mappings, invalid_mappings)

    if not valid_mappings:
        reason_bits = [
            "No high-confidence attribute mappings passed validation.",
        ]
        if source_description or source_semantic:
            reason_bits.append(
                "Source documentation and semantic hints were embedded but did not surface confident overlaps."
            )
        if target_description or target_semantic:
            reason_bits.append(
                "Target side context was considered yet failed to raise similarity above the threshold."
            )
        return {
            "steps": steps,
            "field_mappings": [],
            "integrated_data": "",
            "integration_decision": "not_integrate",
            "integration_reason": " ".join(reason_bits),
            "metrics": metrics,
        }

    integration = SchemaIntegration()
    integration_plan = integration.create_integration_plan(valid_mappings)
    merge_with_target = integration_mode == "merge"
    aligned_df = integration.execute_integration(
        source_df, target_df, integration_plan, merge_with_target=merge_with_target
    )
    if merge_with_target:
        steps.append(
            _step(
                "Integrate datasets",
                f"Integrated {len(aligned_df) - len(target_df)} new row(s) into the target dataset.",
            )
        )
    else:
        steps.append(
            _step(
                "Transform datasets",
                f"Converted source rows to the target schema without merging ({len(aligned_df)} row(s)).",
            )
        )

    dataset_format = _detect_dataset_format(target_name)
    integrated_data = _serialize_dataframe(aligned_df, target_name, target_content)

    field_mappings = _prepare_field_mappings(valid_mappings)

    decision_reason = (
        "Classical baseline produced validated mappings without LLM assistance while blending "
        "transformer or TF-IDF representations from provided documentation and semantic models."
    )
    
    return {
        "steps": steps,
        "field_mappings": field_mappings,
        "integrated_data": integrated_data,
        "integration_decision": "integrate",
        "integration_reason": decision_reason,
        "metrics": metrics | {"dataset_format": dataset_format},
    }


__all__ = ["_run_baseline_classical"]

