"""Dataset loading, manifest verification, auditing, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets

from .bio import extract_entities, inspect_bio_sequence
from .config import (
    DATASET_DIR,
    DEFAULT_SEED,
    ENTITY_TYPES,
    EXPECTED_SPLITS,
    SMOKE_SUBSET_SIZES,
    OutputPaths,
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _summarize_lengths(lengths: list[int]) -> dict[str, float | int]:
    if not lengths:
        return {"count": 0, "min": 0, "max": 0, "mean": 0.0, "median": 0.0, "p95": 0.0}
    sorted_vals = sorted(lengths)
    p95_idx = min(len(sorted_vals) - 1, int(0.95 * (len(sorted_vals) - 1)))
    return {
        "count": len(sorted_vals),
        "min": int(sorted_vals[0]),
        "max": int(sorted_vals[-1]),
        "mean": round(float(statistics.mean(sorted_vals)), 4),
        "median": float(statistics.median(sorted_vals)),
        "p95": float(sorted_vals[p95_idx]),
    }


def _compute_split_stats(
    rows: list[tuple[list[str], list[str]]],
    label_names: list[str],
) -> dict[str, Any]:
    tag_counts: Counter[str] = Counter()
    seq_lengths: list[int] = []
    entity_counts: Counter[str] = Counter()
    entity_lengths_by_type: dict[str, list[int]] = {et: [] for et in ENTITY_TYPES}
    all_entity_lengths: list[int] = []
    no_entity_sequences = 0
    total_tokens = 0

    for tokens, tags in rows:
        seq_lengths.append(len(tokens))
        total_tokens += len(tokens)
        tag_counts.update(tags)
        entities = extract_entities(tokens, tags, repair_first=False, valid_tags=label_names)
        if not entities:
            no_entity_sequences += 1
        for ent in entities:
            etype = str(ent["type"])
            span_len = int(ent["end_token"]) - int(ent["start_token"])
            entity_counts[etype] += 1
            if etype in entity_lengths_by_type:
                entity_lengths_by_type[etype].append(span_len)
            all_entity_lengths.append(span_len)

    entity_length_hist: dict[str, dict[str, int]] = {}
    for etype in ENTITY_TYPES:
        hist = Counter(entity_lengths_by_type[etype])
        entity_length_hist[etype] = {str(k): int(hist[k]) for k in sorted(hist)}

    return {
        "num_sequences": len(rows),
        "num_tokens": total_tokens,
        "no_entity_sequences": no_entity_sequences,
        "no_entity_ratio": round(no_entity_sequences / len(rows), 6) if rows else 0.0,
        "tag_frequencies": {name: int(tag_counts[name]) for name in label_names},
        "sequence_length_tokens": _summarize_lengths(seq_lengths),
        "entity_support": {et: int(entity_counts[et]) for et in ENTITY_TYPES},
        "total_entities": int(sum(entity_counts.values())),
        "entity_length_tokens_overall": _summarize_lengths(all_entity_lengths),
        "entity_length_tokens_by_type": {
            et: _summarize_lengths(entity_lengths_by_type[et]) for et in ENTITY_TYPES
        },
        "entity_length_histogram_by_type": entity_length_hist,
    }


def verify_and_load_dataset(dataset_dir: Path = DATASET_DIR) -> tuple[datasets.DatasetDict, dict[str, Any]]:
    """Load local dataset via datasets.load_from_disk and verify against manifest.json."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = _read_json(manifest_path)

    ds = datasets.load_from_disk(str(dataset_dir))

    spec = manifest["spec"]
    expected_splits = list(spec["splits"])
    actual_splits = list(ds.keys())
    if set(actual_splits) != set(expected_splits):
        raise ValueError(f"Split mismatch: expected {expected_splits}, got {actual_splits}")

    for split_name in EXPECTED_SPLITS:
        expected_rows = int(manifest["rows"][split_name])
        actual_rows = len(ds[split_name])
        if actual_rows != expected_rows:
            raise ValueError(
                f"Row count mismatch in split '{split_name}': expected {expected_rows}, got {actual_rows}"
            )
        for col in spec["columns"]:
            if col not in ds[split_name].column_names:
                raise ValueError(f"Missing required column '{col}' in split '{split_name}'")

    train_info_path = dataset_dir / "train" / "dataset_info.json"
    dataset_info = _read_json(train_info_path) if train_info_path.exists() else {}

    label_feature = ds["train"].features["ner_tags"].feature
    label_names = list(label_feature.names)

    schema_info = {
        col: str(ds["train"].features[col]) for col in ds["train"].column_names
    }

    contract = {
        "repo": spec.get("repo"),
        "config": spec.get("config"),
        "revision": manifest.get("revision"),
        "downloaded_at_utc": manifest.get("downloaded_at_utc"),
        "dataset_name": dataset_info.get("dataset_name"),
        "config_name": dataset_info.get("config_name"),
        "splits_manifest_rows": manifest.get("rows"),
        "columns": list(ds["train"].column_names),
        "schema": schema_info,
        "label_names": label_names,
        "label_id_to_name": {str(i): name for i, name in enumerate(label_names)},
    }
    return ds, contract


def run_prepare(
    output_paths: OutputPaths,
    seed: int = DEFAULT_SEED,
    smoke: bool = False,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    max_test_rows: int | None = None,
    dataset_dir: Path = DATASET_DIR,
) -> dict[str, Any]:
    """Audit raw dataset, apply leakage-free filtering & deduplication, and write prepare artifacts."""
    output_paths.ensure_dirs()
    ds, contract = verify_and_load_dataset(dataset_dir=dataset_dir)
    label_names: list[str] = contract["label_names"]

    if smoke:
        max_train_rows = max_train_rows or SMOKE_SUBSET_SIZES["train"]
        max_val_rows = max_val_rows or SMOKE_SUBSET_SIZES["validation"]
        max_test_rows = max_test_rows or SMOKE_SUBSET_SIZES["test"]

    # Step 1: Row-level validation & raw split inspection
    raw_anomalies: dict[str, Any] = {}
    valid_rows_by_split: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    invalid_reasons: dict[tuple[str, int], str] = {}
    raw_rows_for_stats: dict[str, list[tuple[list[str], list[str]]]] = {}
    raw_tok_map: dict[str, dict[tuple[str, ...], list[tuple[int, tuple[str, ...]]]]] = {
        sp: defaultdict(list) for sp in EXPECTED_SPLITS
    }

    for sp in EXPECTED_SPLITS:
        empty_seq_count = 0
        empty_token_count = 0
        whitespace_token_count = 0
        length_mismatch_count = 0
        unknown_tag_count = 0
        invalid_bio_transition_count = 0
        anomaly_examples: list[dict[str, Any]] = []
        valid_list: list[tuple[int, list[str], list[str]]] = []
        raw_stat_list: list[tuple[list[str], list[str]]] = []

        split_ds = ds[sp]
        tokens_col = split_ds["tokens"]
        tags_col = split_ds["ner_tags"]
        for idx, (raw_tokens, raw_tag_ids) in enumerate(zip(tokens_col, tags_col)):
            tokens: list[str] = list(raw_tokens)
            tag_ids: list[int] = list(raw_tag_ids)

            bad_reason: str | None = None
            if len(tokens) == 0:
                empty_seq_count += 1
                bad_reason = "empty_sequence"
            if len(tokens) != len(tag_ids):
                length_mismatch_count += 1
                bad_reason = bad_reason or "length_mismatch"

            empty_toks_in_row = sum(1 for t in tokens if t == "")
            ws_toks_in_row = sum(1 for t in tokens if t != "" and t.strip() == "")
            if empty_toks_in_row > 0:
                empty_token_count += empty_toks_in_row
                bad_reason = bad_reason or "empty_token"
            if ws_toks_in_row > 0:
                whitespace_token_count += ws_toks_in_row
                bad_reason = bad_reason or "whitespace_token"

            if bad_reason is None:
                tags: list[str] = []
                unknown_in_row = 0
                for tid in tag_ids:
                    if 0 <= tid < len(label_names):
                        tags.append(label_names[tid])
                    else:
                        unknown_in_row += 1
                        tags.append(f"UNK_{tid}")
                if unknown_in_row > 0:
                    unknown_tag_count += unknown_in_row
                    bad_reason = "unknown_tag_id"
                else:
                    bio_check = inspect_bio_sequence(tags, valid_tags=label_names)
                    if bio_check["invalid_transition_count"] > 0:
                        invalid_bio_transition_count += int(bio_check["invalid_transition_count"])
                        bad_reason = "invalid_bio_transition"

                if bad_reason is None:
                    valid_list.append((idx, tokens, tags))
                    raw_stat_list.append((tokens, tags))
                    raw_tok_map[sp][tuple(tokens)].append((idx, tuple(tags)))
                else:
                    invalid_reasons[(sp, idx)] = bad_reason
                    if len(anomaly_examples) < 5:
                        anomaly_examples.append(
                            {"row_index": idx, "reason": bad_reason, "tokens": tokens, "tag_ids": tag_ids}
                        )
            else:
                invalid_reasons[(sp, idx)] = bad_reason
                if len(anomaly_examples) < 5:
                    anomaly_examples.append(
                        {"row_index": idx, "reason": bad_reason, "tokens": tokens, "tag_ids": tag_ids}
                    )

        valid_rows_by_split[sp] = valid_list
        raw_rows_for_stats[sp] = raw_stat_list
        raw_anomalies[sp] = {
            "initial_rows": len(split_ds),
            "valid_rows": len(valid_list),
            "invalid_rows": len(split_ds) - len(valid_list),
            "empty_sequences": empty_seq_count,
            "empty_tokens": empty_token_count,
            "whitespace_tokens": whitespace_token_count,
            "length_mismatches": length_mismatch_count,
            "unknown_tag_ids": unknown_tag_count,
            "invalid_bio_transitions": invalid_bio_transition_count,
            "examples": anomaly_examples,
        }

    # Step 2: Raw overlap & duplicate analysis
    raw_internal_duplicates: dict[str, Any] = {}
    for sp in EXPECTED_SPLITS:
        groups = raw_tok_map[sp]
        same_tag_groups = 0
        same_tag_extra_rows = 0
        conflict_groups = 0
        conflict_rows = 0
        conflict_details: list[dict[str, Any]] = []
        for tok_tuple, items in groups.items():
            if len(items) > 1:
                distinct_tags = {t for _, t in items}
                if len(distinct_tags) == 1:
                    same_tag_groups += 1
                    same_tag_extra_rows += len(items) - 1
                else:
                    conflict_groups += 1
                    conflict_rows += len(items)
                    conflict_details.append(
                        {
                            "tokens": list(tok_tuple),
                            "occurrences": [
                                {"row_index": r_idx, "tags": list(t)} for r_idx, t in items
                            ],
                        }
                    )
        raw_internal_duplicates[sp] = {
            "unique_token_sequences": len(groups),
            "duplicate_groups_same_tags": same_tag_groups,
            "duplicate_extra_rows_same_tags": same_tag_extra_rows,
            "conflict_groups": conflict_groups,
            "conflict_rows": conflict_rows,
            "conflict_examples": conflict_details[:10],
        }

    tr_keys_raw = set(raw_tok_map["train"].keys())
    va_keys_raw = set(raw_tok_map["validation"].keys())
    te_keys_raw = set(raw_tok_map["test"].keys())

    cross_split_conflicts: list[dict[str, Any]] = []
    all_raw_keys = tr_keys_raw | va_keys_raw | te_keys_raw
    for key in sorted(all_raw_keys):
        tag_variants_by_split: dict[str, set[tuple[str, ...]]] = {}
        for sp in EXPECTED_SPLITS:
            if key in raw_tok_map[sp]:
                tag_variants_by_split[sp] = {t for _, t in raw_tok_map[sp][key]}
        if len(tag_variants_by_split) > 1:
            combined = set().union(*tag_variants_by_split.values())
            if len(combined) > 1:
                cross_split_conflicts.append(
                    {
                        "tokens": list(key),
                        "splits": {
                            sp: [list(t) for t in sorted(tags_set)]
                            for sp, tags_set in tag_variants_by_split.items()
                        },
                    }
                )

    raw_overlaps = {
        "unique_train_test_overlap": len(tr_keys_raw & te_keys_raw),
        "unique_validation_test_overlap": len(va_keys_raw & te_keys_raw),
        "unique_train_validation_overlap": len(tr_keys_raw & va_keys_raw),
        "unique_train_union_val_test_overlap": len(tr_keys_raw & (va_keys_raw | te_keys_raw)),
        "cross_split_annotation_conflicts_count": len(cross_split_conflicts),
        "cross_split_annotation_conflicts": cross_split_conflicts[:10],
    }

    # Step 3: Leakage-free split assignment (priority: test -> validation -> train)
    assignment_role: dict[tuple[str, int], str] = {}
    assignment_reason: dict[tuple[str, int], str | None] = {}

    # 3a. Official valid test split
    kept_test_indices: list[int] = []
    test_token_keys: set[tuple[str, ...]] = set()
    for idx, tokens, _tags in valid_rows_by_split["test"]:
        assignment_role[("test", idx)] = "test"
        assignment_reason[("test", idx)] = None
        kept_test_indices.append(idx)
        test_token_keys.add(tuple(tokens))

    # 3b. Filtered validation split (exclude sequences present in test)
    kept_val_indices: list[int] = []
    val_token_keys: set[tuple[str, ...]] = set()
    val_excluded_test_overlap = 0
    for idx, tokens, _tags in valid_rows_by_split["validation"]:
        key = tuple(tokens)
        if key in test_token_keys:
            assignment_role[("validation", idx)] = "excluded"
            assignment_reason[("validation", idx)] = "overlap_with_test"
            val_excluded_test_overlap += 1
        else:
            assignment_role[("validation", idx)] = "validation"
            assignment_reason[("validation", idx)] = None
            kept_val_indices.append(idx)
            val_token_keys.add(key)

    # 3c. Filtered & deduplicated train split
    train_overlap_test_rows = 0
    train_overlap_val_rows = 0
    train_remaining_groups: dict[tuple[str, ...], list[tuple[int, tuple[str, ...]]]] = defaultdict(list)

    for idx, tokens, tags in valid_rows_by_split["train"]:
        key = tuple(tokens)
        if key in test_token_keys:
            assignment_role[("train", idx)] = "excluded"
            assignment_reason[("train", idx)] = "overlap_with_test"
            train_overlap_test_rows += 1
        elif key in val_token_keys:
            assignment_role[("train", idx)] = "excluded"
            assignment_reason[("train", idx)] = "overlap_with_validation"
            train_overlap_val_rows += 1
        else:
            train_remaining_groups[key].append((idx, tuple(tags)))

    kept_train_indices: list[int] = []
    train_conflict_groups = 0
    train_conflict_rows = 0
    train_dup_excluded_rows = 0
    train_conflict_examples: list[dict[str, Any]] = []

    for key, items in train_remaining_groups.items():
        # Deterministic ordering by row_index
        items_sorted = sorted(items, key=lambda x: x[0])
        distinct_tag_seqs = {t for _, t in items_sorted}
        if len(distinct_tag_seqs) > 1:
            train_conflict_groups += 1
            train_conflict_rows += len(items_sorted)
            for idx, _ in items_sorted:
                assignment_role[("train", idx)] = "excluded"
                assignment_reason[("train", idx)] = "train_internal_label_conflict"
            train_conflict_examples.append(
                {
                    "tokens": list(key),
                    "occurrences": [
                        {"row_index": idx, "tags": list(t)} for idx, t in items_sorted
                    ],
                }
            )
        else:
            keep_idx = items_sorted[0][0]
            assignment_role[("train", keep_idx)] = "train"
            assignment_reason[("train", keep_idx)] = None
            kept_train_indices.append(keep_idx)
            for dup_idx, _ in items_sorted[1:]:
                assignment_role[("train", dup_idx)] = "excluded"
                assignment_reason[("train", dup_idx)] = "train_duplicate_same_tags"
                train_dup_excluded_rows += 1

    kept_train_indices.sort()

    # Step 4: Optional deterministic subset sampling (for smoke runs or compute caps)
    rng = random.Random(seed)
    subset_applied = any(v is not None for v in (max_train_rows, max_val_rows, max_test_rows))

    def _apply_subset(indices: list[int], source_split: str, limit: int | None) -> list[int]:
        if limit is None or limit >= len(indices):
            return indices
        chosen = sorted(rng.sample(indices, limit))
        chosen_set = set(chosen)
        for idx in indices:
            if idx not in chosen_set:
                assignment_role[(source_split, idx)] = "excluded"
                assignment_reason[(source_split, idx)] = "subset_not_selected"
        return chosen

    final_train_indices = _apply_subset(kept_train_indices, "train", max_train_rows)
    final_val_indices = _apply_subset(kept_val_indices, "validation", max_val_rows)
    final_test_indices = _apply_subset(kept_test_indices, "test", max_test_rows)

    # Mark any structurally invalid rows
    for (sp, idx), reason in invalid_reasons.items():
        assignment_role[(sp, idx)] = "excluded"
        assignment_reason[(sp, idx)] = f"invalid_{reason}"

    # Step 5: Verify zero cross-split leakage after filtering and class coverage
    final_rows_by_role: dict[str, list[tuple[list[str], list[str]]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    final_keys_by_role: dict[str, set[tuple[str, ...]]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    role_source_indices = {
        "train": [("train", idx) for idx in final_train_indices],
        "validation": [("validation", idx) for idx in final_val_indices],
        "test": [("test", idx) for idx in final_test_indices],
    }

    for role, pairs in role_source_indices.items():
        tokens_cache = {sp: ds[sp]["tokens"] for sp in EXPECTED_SPLITS}
        tags_cache = {sp: ds[sp]["ner_tags"] for sp in EXPECTED_SPLITS}
        for sp, idx in pairs:
            tokens = list(tokens_cache[sp][idx])
            tags = [label_names[tid] for tid in tags_cache[sp][idx]]
            final_rows_by_role[role].append((tokens, tags))
            final_keys_by_role[role].add(tuple(tokens))

    assert len(final_keys_by_role["train"] & final_keys_by_role["validation"]) == 0, "Leakage train/val!"
    assert len(final_keys_by_role["train"] & final_keys_by_role["test"]) == 0, "Leakage train/test!"
    assert len(final_keys_by_role["validation"] & final_keys_by_role["test"]) == 0, "Leakage val/test!"

    raw_stats = {sp: _compute_split_stats(raw_rows_for_stats[sp], label_names) for sp in EXPECTED_SPLITS}
    final_stats = {role: _compute_split_stats(final_rows_by_role[role], label_names) for role in EXPECTED_SPLITS}

    for role in EXPECTED_SPLITS:
        support = final_stats[role]["entity_support"]
        missing_classes = [et for et in ENTITY_TYPES if support[et] == 0]
        if missing_classes:
            raise ValueError(
                f"Filtered split '{role}' is missing required entity classes: {missing_classes}"
            )

    # Step 6: Write assignments.jsonl with deterministic split_id
    records: list[dict[str, Any]] = []
    hasher = hashlib.sha256()
    for sp in EXPECTED_SPLITS:
        n_rows = len(ds[sp])
        for idx in range(n_rows):
            role = assignment_role[(sp, idx)]
            reason = assignment_reason[(sp, idx)]
            example_id = f"{sp}:{idx:05d}"
            rec: dict[str, Any] = {
                "source_split": sp,
                "row_index": idx,
                "example_id": example_id,
                "role": role,
            }
            if reason is not None:
                rec["reason"] = reason
            records.append(rec)
            hasher.update(f"{example_id}|{role}|{reason or ''}\n".encode("utf-8"))

    split_id = hasher.hexdigest()[:16]

    with output_paths.assignments.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    split_meta = {
        "split_id": split_id,
        "seed": seed,
        "dataset_repo": contract["repo"],
        "dataset_config": contract["config"],
        "dataset_revision": contract["revision"],
        "subset_applied": subset_applied,
        "smoke": smoke,
        "subset_limits": {
            "train": max_train_rows,
            "validation": max_val_rows,
            "test": max_test_rows,
        },
        "counts": {
            "train": len(final_train_indices),
            "validation": len(final_val_indices),
            "test": len(final_test_indices),
            "excluded": sum(1 for r in records if r["role"] == "excluded"),
            "total": len(records),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_paths.split_meta, split_meta)

    audit_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_id": split_id,
        "subset_applied": subset_applied,
        "smoke": smoke,
        "subset_limits": {
            "train": max_train_rows,
            "validation": max_val_rows,
            "test": max_test_rows,
        },
        "dataset_contract": contract,
        "raw_anomalies": raw_anomalies,
        "raw_internal_duplicates": raw_internal_duplicates,
        "raw_cross_split_overlaps": raw_overlaps,
        "filtering_rules": [
            "1. Validate each row for non-empty tokens, matching tokens/ner_tags length, known tag IDs, and valid BIO transitions.",
            "2. Prioritize official splits in order: test > validation > train.",
            "3. Preserve all valid rows in official test split (noting any internal test conflicts in evaluation reporting).",
            "4. Exclude validation rows whose exact token tuple appears in test.",
            "5. Exclude train rows whose exact token tuple appears in filtered validation or test.",
            "6. In remaining train rows, remove entire token-tuple groups with conflicting tag annotations, and deterministically keep only the lowest row_index for identical-tag duplicate groups.",
        ],
        "filtering_summary": {
            "validation_excluded_test_overlap": val_excluded_test_overlap,
            "train_excluded_test_overlap": train_overlap_test_rows,
            "train_excluded_validation_overlap": train_overlap_val_rows,
            "train_conflict_groups_excluded": train_conflict_groups,
            "train_conflict_rows_excluded": train_conflict_rows,
            "train_conflict_examples": train_conflict_examples,
            "train_duplicate_same_tags_excluded": train_dup_excluded_rows,
            "pre_subset_kept_counts": {
                "train": len(kept_train_indices),
                "validation": len(kept_val_indices),
                "test": len(kept_test_indices),
            },
            "final_kept_counts": {
                "train": len(final_train_indices),
                "validation": len(final_val_indices),
                "test": len(final_test_indices),
            },
            "post_filter_overlaps": {
                "train_val": 0,
                "train_test": 0,
                "val_test": 0,
            },
        },
        "raw_split_stats": raw_stats,
        "final_split_stats": final_stats,
    }
    _write_json(output_paths.data_audit, audit_payload)
    return audit_payload


def load_prepared_splits(
    output_paths: OutputPaths,
    dataset_dir: Path = DATASET_DIR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    """Load exact train/validation/test examples referenced by assignments.jsonl."""
    if not output_paths.assignments.exists() or not output_paths.split_meta.exists():
        raise FileNotFoundError(
            f"Prepared split artifacts not found in {output_paths.splits_dir}. Run `prepare` first."
        )

    split_meta = _read_json(output_paths.split_meta)
    ds, contract = verify_and_load_dataset(dataset_dir=dataset_dir)
    label_names: list[str] = contract["label_names"]

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    hasher = hashlib.sha256()
    tokens_cache = {sp: ds[sp]["tokens"] for sp in EXPECTED_SPLITS}
    tags_cache = {sp: ds[sp]["ner_tags"] for sp in EXPECTED_SPLITS}

    with output_paths.assignments.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            role = rec["role"]
            sp = rec["source_split"]
            idx = int(rec["row_index"])
            example_id = rec["example_id"]
            reason = rec.get("reason", "")
            hasher.update(f"{example_id}|{role}|{reason}\n".encode("utf-8"))

            if role in splits:
                tokens = list(tokens_cache[sp][idx])
                tags = [label_names[tid] for tid in tags_cache[sp][idx]]
                splits[role].append(
                    {
                        "example_id": example_id,
                        "source_split": sp,
                        "row_index": idx,
                        "tokens": tokens,
                        "tags": tags,
                    }
                )

    computed_id = hasher.hexdigest()[:16]
    if computed_id != split_meta.get("split_id"):
        raise ValueError(
            f"Split integrity check failed: assignments hash {computed_id} != split_meta {split_meta.get('split_id')}"
        )

    return splits, split_meta, contract
