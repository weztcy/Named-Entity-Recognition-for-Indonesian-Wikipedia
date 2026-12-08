"""Strict IOB2 entity evaluation and 1-to-1 span/type error categorization."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

from .bio import extract_entities, repair_bio_tags
from .config import ENTITY_TYPES

ERROR_MATCH_PRIORITY: tuple[str, ...] = (
    "exact_match",
    "boundary_error_same_type",
    "type_error_same_boundary",
    "other_overlap_error",
    "missed_entity",
    "spurious_prediction",
)


def _safe_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    pred_count = tp + fp
    support = tp + fn
    precision = tp / pred_count if pred_count > 0 else 0.0
    recall = tp / support if support > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": support,
        "predicted_count": pred_count,
    }


def _overlap_len(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def categorize_sequence_entities(
    ref_entities: Sequence[dict[str, Any]],
    pred_entities: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Match reference and predicted spans 1-to-1 with documented priority order.

    Priority order:
    1. exact_match: same (start_token, end_token, type)
    2. boundary_error_same_type: overlapping spans with same type (highest overlap first)
    3. type_error_same_boundary: exact same (start_token, end_token), different type
    4. other_overlap_error: overlapping spans with different type & different boundary
    5. missed_entity: unmatched reference spans
    6. spurious_prediction: unmatched predicted spans
    """
    matched_ref: set[int] = set()
    matched_pred: set[int] = set()
    counts: Counter[str] = Counter()
    pairs: list[dict[str, Any]] = []

    # 1. Exact matches
    ref_by_key: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for r_idx, r in enumerate(ref_entities):
        ref_by_key[(r["start_token"], r["end_token"], r["type"])].append(r_idx)

    for p_idx, p in enumerate(pred_entities):
        key = (p["start_token"], p["end_token"], p["type"])
        candidates = [idx for idx in ref_by_key.get(key, []) if idx not in matched_ref]
        if candidates:
            r_idx = candidates[0]
            matched_ref.add(r_idx)
            matched_pred.add(p_idx)
            counts["exact_match"] += 1
            pairs.append({"category": "exact_match", "ref": ref_entities[r_idx], "pred": p})

    # 2. Boundary error with same type (overlapping, highest overlap first)
    cand_boundary: list[tuple[int, int, int, int]] = []
    for p_idx, p in enumerate(pred_entities):
        if p_idx in matched_pred:
            continue
        for r_idx, r in enumerate(ref_entities):
            if r_idx in matched_ref or p["type"] != r["type"]:
                continue
            ov = _overlap_len(p["start_token"], p["end_token"], r["start_token"], r["end_token"])
            if ov > 0:
                dist = abs(p["start_token"] - r["start_token"]) + abs(p["end_token"] - r["end_token"])
                cand_boundary.append((-ov, dist, r_idx, p_idx))
    cand_boundary.sort()
    for _, _, r_idx, p_idx in cand_boundary:
        if r_idx not in matched_ref and p_idx not in matched_pred:
            matched_ref.add(r_idx)
            matched_pred.add(p_idx)
            counts["boundary_error_same_type"] += 1
            pairs.append(
                {
                    "category": "boundary_error_same_type",
                    "ref": ref_entities[r_idx],
                    "pred": pred_entities[p_idx],
                }
            )

    # 3. Type error with same boundary
    for p_idx, p in enumerate(pred_entities):
        if p_idx in matched_pred:
            continue
        for r_idx, r in enumerate(ref_entities):
            if r_idx in matched_ref:
                continue
            if p["start_token"] == r["start_token"] and p["end_token"] == r["end_token"]:
                matched_ref.add(r_idx)
                matched_pred.add(p_idx)
                counts["type_error_same_boundary"] += 1
                pairs.append(
                    {
                        "category": "type_error_same_boundary",
                        "ref": r,
                        "pred": p,
                    }
                )
                break

    # 4. Other overlapping spans (different type & different boundaries)
    cand_other: list[tuple[int, int, int, int]] = []
    for p_idx, p in enumerate(pred_entities):
        if p_idx in matched_pred:
            continue
        for r_idx, r in enumerate(ref_entities):
            if r_idx in matched_ref:
                continue
            ov = _overlap_len(p["start_token"], p["end_token"], r["start_token"], r["end_token"])
            if ov > 0:
                dist = abs(p["start_token"] - r["start_token"]) + abs(p["end_token"] - r["end_token"])
                cand_other.append((-ov, dist, r_idx, p_idx))
    cand_other.sort()
    for _, _, r_idx, p_idx in cand_other:
        if r_idx not in matched_ref and p_idx not in matched_pred:
            matched_ref.add(r_idx)
            matched_pred.add(p_idx)
            counts["other_overlap_error"] += 1
            pairs.append(
                {
                    "category": "other_overlap_error",
                    "ref": ref_entities[r_idx],
                    "pred": pred_entities[p_idx],
                }
            )

    # 5. Missed references
    for r_idx, r in enumerate(ref_entities):
        if r_idx not in matched_ref:
            counts["missed_entity"] += 1
            pairs.append({"category": "missed_entity", "ref": r, "pred": None})

    # 6. Spurious predictions
    for p_idx, p in enumerate(pred_entities):
        if p_idx not in matched_pred:
            counts["spurious_prediction"] += 1
            pairs.append({"category": "spurious_prediction", "ref": None, "pred": p})

    return {"counts": dict(counts), "pairs": pairs}


def evaluate_sequences(
    tokens_list: Sequence[Sequence[str]],
    ref_tags_list: Sequence[Sequence[str]],
    pred_tags_list: Sequence[Sequence[str]],
    repair_pred_bio: bool = True,
    entity_types: Sequence[str] = ENTITY_TYPES,
) -> dict[str, Any]:
    """Compute strict IOB2 entity metrics, token accuracy, length buckets, and 1-to-1 error counts."""
    if not (len(tokens_list) == len(ref_tags_list) == len(pred_tags_list)):
        raise ValueError("Input lists must have identical lengths.")

    tp_by_type: Counter[str] = Counter()
    fp_by_type: Counter[str] = Counter()
    fn_by_type: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    error_by_ref_type: dict[str, Counter[str]] = defaultdict(Counter)
    length_stats: dict[str, Counter[str]] = {
        "single_token": Counter(),
        "multi_token": Counter(),
    }

    total_tokens = 0
    correct_tokens = 0
    bio_repairs = 0
    per_example_scores: list[dict[str, Any]] = []

    for tokens, ref_tags, raw_pred_tags in zip(tokens_list, ref_tags_list, pred_tags_list):
        if len(tokens) != len(ref_tags) or len(tokens) != len(raw_pred_tags):
            raise ValueError("Sequence token and tag lengths must match.")

        if repair_pred_bio:
            pred_tags, repairs = repair_bio_tags(raw_pred_tags)
            bio_repairs += repairs
        else:
            pred_tags = list(raw_pred_tags)

        total_tokens += len(tokens)
        correct_tokens += sum(1 for r, p in zip(ref_tags, pred_tags) if r == p)

        ref_entities = extract_entities(tokens, ref_tags, repair_first=False)
        pred_entities = extract_entities(tokens, pred_tags, repair_first=False)

        ref_set = {(e["start_token"], e["end_token"], e["type"]) for e in ref_entities}
        pred_set = {(e["start_token"], e["end_token"], e["type"]) for e in pred_entities}

        ex_tp = len(ref_set & pred_set)
        ex_fp = len(pred_set - ref_set)
        ex_fn = len(ref_set - pred_set)

        for _, _, etype in ref_set & pred_set:
            tp_by_type[etype] += 1
        for _, _, etype in pred_set - ref_set:
            fp_by_type[etype] += 1
        for _, _, etype in ref_set - pred_set:
            fn_by_type[etype] += 1

        for s, e, etype in ref_set:
            bucket = "single_token" if (e - s) == 1 else "multi_token"
            length_stats[bucket]["support"] += 1
            if (s, e, etype) in pred_set:
                length_stats[bucket]["tp"] += 1
            else:
                length_stats[bucket]["fn"] += 1

        for s, e, etype in pred_set:
            bucket = "single_token" if (e - s) == 1 else "multi_token"
            length_stats[bucket]["predicted_count"] += 1
            if (s, e, etype) not in ref_set:
                length_stats[bucket]["fp"] += 1

        cat = categorize_sequence_entities(ref_entities, pred_entities)
        for k, v in cat["counts"].items():
            error_counts[k] += v
        for pair in cat["pairs"]:
            if pair["ref"] is not None:
                error_by_ref_type[pair["ref"]["type"]][pair["category"]] += 1

        ex_metrics = _safe_prf(ex_tp, ex_fp, ex_fn)
        per_example_scores.append(
            {
                "tp": ex_tp,
                "fp": ex_fp,
                "fn": ex_fn,
                "f1": ex_metrics["f1"],
                "ref_count": len(ref_entities),
                "pred_count": len(pred_entities),
                "error_counts": cat["counts"],
            }
        )

    total_tp = sum(tp_by_type.values())
    total_fp = sum(fp_by_type.values())
    total_fn = sum(fn_by_type.values())
    micro = _safe_prf(total_tp, total_fp, total_fn)

    per_type: dict[str, Any] = {}
    groups_without_support: list[str] = []
    for etype in entity_types:
        stats = _safe_prf(tp_by_type[etype], fp_by_type[etype], fn_by_type[etype])
        per_type[etype] = stats
        if stats["support"] == 0:
            groups_without_support.append(etype)

    by_span_length = {
        bucket: _safe_prf(
            length_stats[bucket]["tp"],
            length_stats[bucket]["fp"],
            length_stats[bucket]["fn"],
        )
        for bucket in ("single_token", "multi_token")
    }

    error_summary = {cat: int(error_counts[cat]) for cat in ERROR_MATCH_PRIORITY}
    error_summary_by_ref_type = {
        etype: {cat: int(error_by_ref_type[etype][cat]) for cat in ERROR_MATCH_PRIORITY if cat != "spurious_prediction"}
        for etype in entity_types
    }

    return {
        "num_examples": len(tokens_list),
        "num_tokens": total_tokens,
        "token_accuracy": correct_tokens / total_tokens if total_tokens > 0 else 0.0,
        "bio_repairs_applied": bio_repairs,
        "micro": micro,
        "per_type": per_type,
        "groups_without_support": groups_without_support,
        "by_span_length": by_span_length,
        "error_analysis": {
            "matching_priority": list(ERROR_MATCH_PRIORITY),
            "counts": error_summary,
            "by_reference_type": error_summary_by_ref_type,
        },
        "per_example_scores": per_example_scores,
    }
