"""Inference module for predicting BIO tags and entity spans from saved models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .bio import extract_entities, inspect_bio_sequence
from .config import OutputPaths, resolve_project_path
from .models import BaseNERModel


def resolve_saved_model_dir(
    output_paths: OutputPaths,
    model_role: str = "selected",
    model_dir: str | Path | None = None,
) -> Path:
    """Resolve saved model directory from explicit path or effective_config.json."""
    if model_dir is not None:
        return resolve_project_path(model_dir)

    if output_paths.effective_config.exists():
        with output_paths.effective_config.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        key = "selected_model" if model_role == "selected" else "baseline_model"
        if key in cfg and "model_dir" in cfg[key]:
            return Path(cfg[key]["model_dir"])

    return output_paths.models_dir / model_role


def predict_single_tokens(model: BaseNERModel, tokens: Sequence[str]) -> dict[str, Any]:
    """Run model prediction on a single token list with BIO repair and span extraction."""
    if not isinstance(tokens, Sequence) or isinstance(tokens, (str, bytes)):
        raise ValueError("Field 'tokens' must be a list of strings.")
    for i, tok in enumerate(tokens):
        if not isinstance(tok, str) or tok == "" or tok.strip() == "":
            raise ValueError(f"Token at index {i} must be a non-empty, non-whitespace string.")

    if len(tokens) == 0:
        return {
            "tokens": [],
            "tags": [],
            "entities": [],
            "model_name": model.model_name,
        }

    pred_tags = model.predict([list(tokens)])[0]
    if len(pred_tags) != len(tokens):
        raise RuntimeError(
            f"Prediction length ({len(pred_tags)}) does not match token length ({len(tokens)})."
        )
    bio_check = inspect_bio_sequence(pred_tags, valid_tags=model.label_names)
    if bio_check["unknown_count"] > 0 or bio_check["invalid_transition_count"] > 0:
        raise RuntimeError(f"Model produced invalid BIO sequence after repair: {bio_check}")

    entities = extract_entities(
        tokens,
        pred_tags,
        repair_first=False,
        valid_tags=model.label_names,
    )
    return {
        "tokens": list(tokens),
        "tags": pred_tags,
        "entities": entities,
        "model_name": model.model_name,
    }


def load_and_validate_jsonl(input_path: Path) -> list[dict[str, Any]]:
    """Read and strictly validate JSONL inference records, reporting line numbers on error."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL file not found: {input_path}")

    raw_text = input_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Input file '{input_path}' is empty (0 non-whitespace lines).")

    lines = raw_text.splitlines()
    records: list[dict[str, Any]] = []
    for line_num, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            raise ValueError(f"Line {line_num}: empty/blank line is not allowed in JSONL input.")
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_num}: invalid JSON syntax ({exc.msg}).") from exc

        if not isinstance(obj, dict):
            raise ValueError(
                f"Line {line_num}: expected a JSON object, got {type(obj).__name__}."
            )
        if "tokens" not in obj:
            raise ValueError(f"Line {line_num}: missing required field 'tokens'.")
        tokens = obj["tokens"]
        if not isinstance(tokens, list):
            raise ValueError(
                f"Line {line_num}: field 'tokens' must be a list of strings, got {type(tokens).__name__}."
            )
        for tok_idx, tok in enumerate(tokens):
            if not isinstance(tok, str):
                raise ValueError(
                    f"Line {line_num}: tokens[{tok_idx}] must be a string, got {type(tok).__name__}."
                )
            if tok == "" or tok.strip() == "":
                raise ValueError(
                    f"Line {line_num}: tokens[{tok_idx}] is empty or whitespace-only."
                )

        records.append({"line_number": line_num, "payload": obj})

    return records


def run_predict(
    output_paths: OutputPaths,
    input_path: str | Path,
    output_path: str | Path,
    model_role: str = "selected",
    model_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load saved model from disk, validate JSONL input, and write JSONL predictions."""
    resolved_input = resolve_project_path(input_path)
    resolved_output = resolve_project_path(output_path)
    resolved_model_dir = resolve_saved_model_dir(
        output_paths=output_paths,
        model_role=model_role,
        model_dir=model_dir,
    )

    records = load_and_validate_jsonl(resolved_input)
    model = BaseNERModel.load(resolved_model_dir)

    tokens_batch = [rec["payload"]["tokens"] for rec in records]
    non_empty_indices = [i for i, toks in enumerate(tokens_batch) if len(toks) > 0]
    preds_batch: list[list[str]] = [[] for _ in tokens_batch]
    if non_empty_indices:
        batch_preds = model.predict([tokens_batch[i] for i in non_empty_indices])
        for idx, p_tags in zip(non_empty_indices, batch_preds):
            preds_batch[idx] = p_tags

    outputs: list[dict[str, Any]] = []
    for rec, pred_tags in zip(records, preds_batch):
        payload = rec["payload"]
        tokens = payload["tokens"]
        if len(pred_tags) != len(tokens):
            raise RuntimeError(
                f"Line {rec['line_number']}: predicted tag length ({len(pred_tags)}) != token length ({len(tokens)})."
            )
        bio_check = inspect_bio_sequence(pred_tags, valid_tags=model.label_names)
        if bio_check["unknown_count"] > 0 or bio_check["invalid_transition_count"] > 0:
            raise RuntimeError(
                f"Line {rec['line_number']}: invalid BIO tag sequence generated: {bio_check}"
            )
        entities = extract_entities(
            tokens,
            pred_tags,
            repair_first=False,
            valid_tags=model.label_names,
        )
        out_record: dict[str, Any] = {}
        if "id" in payload:
            out_record["id"] = payload["id"]
        else:
            out_record["line_number"] = rec["line_number"]
        out_record["tokens"] = tokens
        out_record["tags"] = pred_tags
        out_record["entities"] = entities
        out_record["model_name"] = model.model_name
        outputs.append(out_record)

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output.open("w", encoding="utf-8") as f:
        for item in outputs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return outputs
