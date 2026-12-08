"""Training and evaluation pipeline orchestrators."""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .bio import extract_entities
from .config import DEFAULT_SEED, ENTITY_TYPES, OutputPaths, get_runtime_environment
from .data import load_prepared_splits
from .metrics import evaluate_sequences
from .models import (
    BaseNERModel,
    LinearChainCRFModel,
    LogRegTokenModel,
    MajorityDictBaseline,
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _build_candidates(label_names: list[str]) -> list[BaseNERModel]:
    return [
        MajorityDictBaseline(
            model_name="baseline_majority_dict",
            label_names=label_names,
            fallback_tag="O",
            repair_bio=True,
        ),
        LinearChainCRFModel(
            model_name="crf_basic",
            feature_set="basic",
            c1=0.1,
            c2=0.1,
            max_iterations=150,
            label_names=label_names,
            repair_bio=True,
        ),
        LogRegTokenModel(
            model_name="logreg_sgd_context_affix",
            feature_set="context_affix",
            alpha=1e-5,
            max_iter=50,
            label_names=label_names,
            repair_bio=True,
        ),
        LinearChainCRFModel(
            model_name="crf_context_affix_c01_01",
            feature_set="context_affix",
            c1=0.1,
            c2=0.1,
            max_iterations=150,
            label_names=label_names,
            repair_bio=True,
        ),
        LinearChainCRFModel(
            model_name="crf_context_affix_c005_005",
            feature_set="context_affix",
            c1=0.05,
            c2=0.05,
            max_iterations=150,
            label_names=label_names,
            repair_bio=True,
        ),
        LinearChainCRFModel(
            model_name="crf_context_affix_c05_01",
            feature_set="context_affix",
            c1=0.5,
            c2=0.1,
            max_iterations=150,
            label_names=label_names,
            repair_bio=True,
        ),
        LinearChainCRFModel(
            model_name="crf_context_affix_c01_001",
            feature_set="context_affix",
            c1=0.1,
            c2=0.01,
            max_iterations=150,
            label_names=label_names,
            repair_bio=True,
        ),
    ]


def run_train(output_paths: OutputPaths, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Train baseline and candidate models on prepared train split, select best on validation."""
    output_paths.ensure_dirs()
    splits, split_meta, contract = load_prepared_splits(output_paths)
    label_names: list[str] = contract["label_names"]

    train_rows = splits["train"]
    val_rows = splits["validation"]
    if not train_rows or not val_rows:
        raise ValueError("Prepared train and validation splits must be non-empty.")

    train_tokens = [r["tokens"] for r in train_rows]
    train_tags = [r["tags"] for r in train_rows]
    val_tokens = [r["tokens"] for r in val_rows]
    val_tags = [r["tags"] for r in val_rows]

    candidates = _build_candidates(label_names)
    experiment_rows: list[dict[str, Any]] = []
    trained_models: dict[str, BaseNERModel] = {}
    val_metrics_by_model: dict[str, dict[str, Any]] = {}

    for model in candidates:
        start_time = time.perf_counter()
        status = "completed"
        warnings_list: list[str] = []
        fit_info: dict[str, Any] = {}

        try:
            fit_info = model.fit(train_tokens, train_tags, seed=seed)
            warnings_list = list(fit_info.get("warnings", []))
            if not fit_info.get("converged", True):
                status = "completed_with_warning"
            pred_val_tags = model.predict(val_tokens)
            val_eval = evaluate_sequences(val_tokens, val_tags, pred_val_tags, repair_pred_bio=True)
            duration = round(time.perf_counter() - start_time, 4)

            trained_models[model.model_name] = model
            val_metrics_by_model[model.model_name] = {
                k: v for k, v in val_eval.items() if k != "per_example_scores"
            }

            row = {
                "model_name": model.model_name,
                "model_type": model.model_type,
                "params_json": json.dumps(model.params, sort_keys=True),
                "train_examples": len(train_rows),
                "val_examples": len(val_rows),
                "seed": seed,
                "duration_seconds": duration,
                "val_micro_precision": round(val_eval["micro"]["precision"], 6),
                "val_micro_recall": round(val_eval["micro"]["recall"], 6),
                "val_micro_f1": round(val_eval["micro"]["f1"], 6),
                "val_token_accuracy": round(val_eval["token_accuracy"], 6),
                "val_bio_repairs": val_eval["bio_repairs_applied"],
                "val_per_f1": round(val_eval["per_type"]["PER"]["f1"], 6),
                "val_org_f1": round(val_eval["per_type"]["ORG"]["f1"], 6),
                "val_loc_f1": round(val_eval["per_type"]["LOC"]["f1"], 6),
                "status": status,
                "warnings": " | ".join(warnings_list),
            }
        except Exception as exc:
            duration = round(time.perf_counter() - start_time, 4)
            row = {
                "model_name": model.model_name,
                "model_type": model.model_type,
                "params_json": json.dumps(model.params, sort_keys=True),
                "train_examples": len(train_rows),
                "val_examples": len(val_rows),
                "seed": seed,
                "duration_seconds": duration,
                "val_micro_precision": 0.0,
                "val_micro_recall": 0.0,
                "val_micro_f1": 0.0,
                "val_token_accuracy": 0.0,
                "val_bio_repairs": 0,
                "val_per_f1": 0.0,
                "val_org_f1": 0.0,
                "val_loc_f1": 0.0,
                "status": "failed",
                "warnings": str(exc),
            }
        experiment_rows.append(row)

    # Save experiments.csv
    fieldnames = list(experiment_rows[0].keys())
    with output_paths.experiments_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiment_rows)

    # Select best non-baseline candidate (also check overall best)
    baseline_name = "baseline_majority_dict"
    if baseline_name not in trained_models:
        raise RuntimeError("Baseline model failed to train.")

    non_baseline_rows = [
        r
        for r in experiment_rows
        if r["model_name"] != baseline_name and r["status"] != "failed"
    ]
    if not non_baseline_rows:
        raise RuntimeError("No candidate models succeeded during training.")

    best_candidate_row = max(
        non_baseline_rows,
        key=lambda r: (
            float(r["val_micro_f1"]),
            float(r["val_micro_precision"]),
            -float(r["duration_seconds"]),
        ),
    )
    selected_name = str(best_candidate_row["model_name"])
    baseline_row = next(r for r in experiment_rows if r["model_name"] == baseline_name)
    beats_baseline_on_val = float(best_candidate_row["val_micro_f1"]) >= float(
        baseline_row["val_micro_f1"]
    )

    # Save baseline and selected models
    baseline_dir = output_paths.models_dir / "baseline"
    selected_dir = output_paths.models_dir / "selected"
    trained_models[baseline_name].save(baseline_dir)
    trained_models[selected_name].save(selected_dir)

    selection_payload = {
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_metric": "validation_entity_micro_f1",
        "baseline_model_name": baseline_name,
        "selected_model_name": selected_name,
        "selected_model_type": trained_models[selected_name].model_type,
        "selected_model_params": trained_models[selected_name].params,
        "baseline_val_micro_f1": float(baseline_row["val_micro_f1"]),
        "selected_val_micro_f1": float(best_candidate_row["val_micro_f1"]),
        "beats_baseline_on_validation": beats_baseline_on_val,
        "rationale": (
            f"Selected '{selected_name}' based on highest validation strict IOB2 entity micro-F1 "
            f"({best_candidate_row['val_micro_f1']:.4f}) compared to baseline "
            f"({baseline_row['val_micro_f1']:.4f}) and other candidates."
        ),
        "validation_metrics": val_metrics_by_model,
        "experiments": experiment_rows,
    }
    _write_json(output_paths.selection_json, selection_payload)

    effective_config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "runtime_environment": get_runtime_environment(),
        "dataset_contract": contract,
        "split_reference": {
            "split_id": split_meta["split_id"],
            "assignments_path": str(output_paths.assignments),
            "split_meta_path": str(output_paths.split_meta),
            "counts": split_meta["counts"],
            "subset_applied": split_meta.get("subset_applied", False),
            "smoke": split_meta.get("smoke", False),
        },
        "baseline_model": {
            "model_name": baseline_name,
            "model_dir": str(baseline_dir),
            "params": trained_models[baseline_name].params,
        },
        "selected_model": {
            "model_name": selected_name,
            "model_type": trained_models[selected_name].model_type,
            "model_dir": str(selected_dir),
            "params": trained_models[selected_name].params,
        },
        "decoding": {
            "bio_repair_enabled": True,
            "bio_repair_rule": "Map unknown tags to 'O'; convert orphan 'I-X' without preceding 'B-X'/'I-X' to 'B-X'.",
        },
    }
    _write_json(output_paths.effective_config, effective_config)
    return selection_payload


def _has_adjacent_entities(entities: list[dict[str, Any]]) -> bool:
    for i in range(len(entities) - 1):
        if entities[i]["end_token"] == entities[i + 1]["start_token"]:
            return True
    return False


def _select_qualitative_examples(
    test_rows: list[dict[str, Any]],
    selected_preds: list[list[str]],
    baseline_preds: list[list[str]],
    selected_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically select representative examples for qualitative inspection."""
    selection_rules = {
        "single_token_success": "First test row with >=1 single-token entity and F1 == 1.0 (no multi-token entities preferred).",
        "single_token_failure": "First test row with >=1 single-token entity and F1 < 1.0 (no multi-token entities preferred).",
        "multi_token_success": "First test row with >=1 multi-token entity (len >= 2) and F1 == 1.0.",
        "multi_token_failure": "First test row with >=1 multi-token entity (len >= 2) and F1 < 1.0.",
        "adjacent_entities": "First test row containing directly adjacent reference entities (end_token == next.start_token).",
        "internal_test_conflict": "Any test row belonging to a token sequence with conflicting labels inside official test.",
    }

    picked: dict[str, dict[str, Any] | None] = {
        "single_token_success": None,
        "single_token_failure": None,
        "multi_token_success": None,
        "multi_token_failure": None,
        "adjacent_entities": None,
    }
    conflict_examples: list[dict[str, Any]] = []

    def _pack(idx: int) -> dict[str, Any]:
        row = test_rows[idx]
        ref_ents = extract_entities(row["tokens"], row["tags"], repair_first=False)
        sel_ents = extract_entities(row["tokens"], selected_preds[idx], repair_first=True)
        base_ents = extract_entities(row["tokens"], baseline_preds[idx], repair_first=True)
        return {
            "example_id": row["example_id"],
            "tokens": row["tokens"],
            "target_tags": row["tags"],
            "target_entities": ref_ents,
            "selected_pred_tags": selected_preds[idx],
            "selected_pred_entities": sel_ents,
            "baseline_pred_tags": baseline_preds[idx],
            "baseline_pred_entities": base_ents,
            "selected_score": selected_scores[idx],
        }

    for idx, row in enumerate(test_rows):
        ref_ents = extract_entities(row["tokens"], row["tags"], repair_first=False)
        if not ref_ents:
            continue
        lengths = [int(e["end_token"]) - int(e["start_token"]) for e in ref_ents]
        has_single = any(l == 1 for l in lengths)
        has_multi = any(l >= 2 for l in lengths)
        only_single = all(l == 1 for l in lengths)
        score = selected_scores[idx]
        is_perfect = score["fp"] == 0 and score["fn"] == 0

        if picked["single_token_success"] is None and only_single and is_perfect:
            picked["single_token_success"] = _pack(idx)
        if picked["single_token_failure"] is None and only_single and not is_perfect:
            picked["single_token_failure"] = _pack(idx)
        if picked["multi_token_success"] is None and has_multi and is_perfect:
            picked["multi_token_success"] = _pack(idx)
        if picked["multi_token_failure"] is None and has_multi and not is_perfect:
            picked["multi_token_failure"] = _pack(idx)
        if picked["adjacent_entities"] is None and _has_adjacent_entities(ref_ents):
            picked["adjacent_entities"] = _pack(idx)

        if all(v is not None for v in picked.values()):
            break

    # Fallback if only_single wasn't matched
    if picked["single_token_success"] is None or picked["single_token_failure"] is None:
        for idx, row in enumerate(test_rows):
            ref_ents = extract_entities(row["tokens"], row["tags"], repair_first=False)
            has_single = any(int(e["end_token"]) - int(e["start_token"]) == 1 for e in ref_ents)
            if not has_single:
                continue
            score = selected_scores[idx]
            is_perfect = score["fp"] == 0 and score["fn"] == 0
            if picked["single_token_success"] is None and is_perfect:
                picked["single_token_success"] = _pack(idx)
            if picked["single_token_failure"] is None and not is_perfect:
                picked["single_token_failure"] = _pack(idx)

    # Check internal test conflicts (e.g. Leo Soekoto , SJ .)
    tok_groups: dict[tuple[str, ...], list[int]] = {}
    for idx, row in enumerate(test_rows):
        tok_groups.setdefault(tuple(row["tokens"]), []).append(idx)
    for tok_key, indices in tok_groups.items():
        if len({tuple(test_rows[i]["tags"]) for i in indices}) > 1:
            conflict_examples.append(
                {
                    "tokens": list(tok_key),
                    "rows": [_pack(i) for i in indices],
                }
            )

    return {
        "selection_rules": selection_rules,
        "examples": picked,
        "internal_test_conflicts": conflict_examples,
    }


def run_evaluate(output_paths: OutputPaths) -> dict[str, Any]:
    """Reload baseline and selected models, evaluate on locked test split, and save artifacts."""
    output_paths.ensure_dirs()
    if not output_paths.effective_config.exists() or not output_paths.selection_json.exists():
        raise FileNotFoundError(
            f"Training artifacts missing in {output_paths.root}. Run `train` before `evaluate`."
        )

    effective_config = _read_json(output_paths.effective_config)
    selection = _read_json(output_paths.selection_json)
    data_audit = _read_json(output_paths.data_audit) if output_paths.data_audit.exists() else {}

    splits, split_meta, _contract = load_prepared_splits(output_paths)
    expected_split_id = effective_config["split_reference"]["split_id"]
    if split_meta["split_id"] != expected_split_id:
        raise ValueError(
            f"Split mismatch between effective_config ({expected_split_id}) and current assignments ({split_meta['split_id']})."
        )

    test_rows = splits["test"]
    if not test_rows:
        raise ValueError("Prepared test split is empty.")

    test_tokens = [r["tokens"] for r in test_rows]
    test_tags = [r["tags"] for r in test_rows]

    baseline_model = BaseNERModel.load(Path(effective_config["baseline_model"]["model_dir"]))
    selected_model = BaseNERModel.load(Path(effective_config["selected_model"]["model_dir"]))

    models_to_eval = [
        ("baseline", baseline_model),
        ("selected", selected_model),
    ]

    eval_results: dict[str, Any] = {}
    preds_by_role: dict[str, list[list[str]]] = {}
    scores_by_role: dict[str, list[dict[str, Any]]] = {}

    with output_paths.evaluation_predictions.open("w", encoding="utf-8") as pred_f:
        for role_key, model in models_to_eval:
            pred_tags_list = model.predict(test_tokens)
            metrics = evaluate_sequences(
                test_tokens,
                test_tags,
                pred_tags_list,
                repair_pred_bio=True,
                entity_types=ENTITY_TYPES,
            )
            preds_by_role[role_key] = pred_tags_list
            scores_by_role[role_key] = metrics["per_example_scores"]
            eval_results[role_key] = {
                "model_name": model.model_name,
                "model_type": model.model_type,
                "params": model.params,
                **{k: v for k, v in metrics.items() if k != "per_example_scores"},
            }

            for row, pred_tags, ex_score in zip(
                test_rows, pred_tags_list, metrics["per_example_scores"]
            ):
                record = {
                    "example_id": row["example_id"],
                    "source_split": row["source_split"],
                    "row_index": row["row_index"],
                    "model_role": role_key,
                    "model_name": model.model_name,
                    "split": "test",
                    "tokens": row["tokens"],
                    "target_tags": row["tags"],
                    "target_entities": extract_entities(row["tokens"], row["tags"], repair_first=False),
                    "pred_tags": pred_tags,
                    "pred_entities": extract_entities(row["tokens"], pred_tags, repair_first=False),
                    "scores": ex_score,
                }
                pred_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    base_m = eval_results["baseline"]
    sel_m = eval_results["selected"]
    delta = {
        "micro_precision": sel_m["micro"]["precision"] - base_m["micro"]["precision"],
        "micro_recall": sel_m["micro"]["recall"] - base_m["micro"]["recall"],
        "micro_f1": sel_m["micro"]["f1"] - base_m["micro"]["f1"],
        "token_accuracy": sel_m["token_accuracy"] - base_m["token_accuracy"],
        "per_type_f1": {
            et: sel_m["per_type"][et]["f1"] - base_m["per_type"][et]["f1"]
            for et in ENTITY_TYPES
        },
    }

    qualitative = _select_qualitative_examples(
        test_rows=test_rows,
        selected_preds=preds_by_role["selected"],
        baseline_preds=preds_by_role["baseline"],
        selected_scores=scores_by_role["selected"],
    )

    test_conflicts_audit = (
        data_audit.get("raw_internal_duplicates", {}).get("test", {}).get("conflict_examples", [])
    )

    final_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_id": split_meta["split_id"],
        "seed": effective_config["seed"],
        "split_sizes": split_meta["counts"],
        "evaluation_protocol": {
            "scheme": "strict_IOB2_entity_exact_match",
            "bio_repair_applied_before_span_extraction": True,
            "unit": "proportion in [0, 1]",
            "rounding_rule": "Full float64 precision stored in JSON; report tables display 4 decimal places (or percentage with 2 decimals).",
            "error_matching_priority": sel_m["error_analysis"]["matching_priority"],
        },
        "validation_reference": {
            "baseline_model_name": selection["baseline_model_name"],
            "selected_model_name": selection["selected_model_name"],
            "baseline_val_micro_f1": selection["baseline_val_micro_f1"],
            "selected_val_micro_f1": selection["selected_val_micro_f1"],
            "val_examples": split_meta["counts"]["validation"],
        },
        "test_evaluation": eval_results,
        "performance_delta_selected_minus_baseline": delta,
        "selected_beats_baseline_on_test": delta["micro_f1"] >= 0.0,
        "dataset_conflicts_on_eval": {
            "official_test_internal_conflicts": test_conflicts_audit,
            "treatment": (
                "Preserved official valid test rows as-is to avoid altering benchmark ground truth. "
                "Any deterministic model predicting one tag sequence for identical input tokens can match at most one of the conflicting annotations."
            ),
        },
        "qualitative_examples": qualitative,
    }
    _write_json(output_paths.final_metrics, final_payload)
    return final_payload
