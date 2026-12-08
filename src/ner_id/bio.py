"""BIO tag validation, deterministic repair, and entity span extraction."""

from __future__ import annotations

from typing import Iterable, Sequence

STANDARD_BIO_TAGS: tuple[str, ...] = (
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
)


def inspect_bio_sequence(
    tags: Sequence[str],
    valid_tags: Iterable[str] = STANDARD_BIO_TAGS,
) -> dict[str, object]:
    """Check a tag sequence for unknown tags and invalid IOB2/BIO transitions."""
    allowed = set(valid_tags)
    unknown_positions: list[dict[str, object]] = []
    invalid_transitions: list[dict[str, object]] = []

    prev_tag = "O"
    for idx, tag in enumerate(tags):
        if tag not in allowed:
            unknown_positions.append({"index": idx, "tag": tag})
            prev_tag = "O"
            continue

        if tag.startswith("I-"):
            entity_type = tag[2:]
            if prev_tag not in (f"B-{entity_type}", f"I-{entity_type}"):
                invalid_transitions.append(
                    {
                        "index": idx,
                        "prev_tag": prev_tag,
                        "tag": tag,
                    }
                )
        prev_tag = tag

    return {
        "unknown_count": len(unknown_positions),
        "unknown_positions": unknown_positions,
        "invalid_transition_count": len(invalid_transitions),
        "invalid_transitions": invalid_transitions,
    }


def repair_bio_tags(
    tags: Sequence[str],
    valid_tags: Iterable[str] = STANDARD_BIO_TAGS,
) -> tuple[list[str], int]:
    """Deterministically repair invalid BIO sequences.

    Rules:
    1. Unknown tags are mapped to 'O'.
    2. An 'I-X' tag not preceded by 'B-X' or 'I-X' is converted to 'B-X'.
    Returns (repaired_tags, num_repairs).
    """
    allowed = set(valid_tags)
    repaired: list[str] = []
    repairs = 0
    prev_tag = "O"

    for raw_tag in tags:
        tag = raw_tag if raw_tag in allowed else "O"
        if raw_tag != tag:
            repairs += 1

        if tag.startswith("I-"):
            entity_type = tag[2:]
            if prev_tag not in (f"B-{entity_type}", f"I-{entity_type}"):
                tag = f"B-{entity_type}"
                repairs += 1

        repaired.append(tag)
        prev_tag = tag

    return repaired, repairs


def extract_entities(
    tokens: Sequence[str],
    tags: Sequence[str],
    repair_first: bool = True,
    valid_tags: Iterable[str] = STANDARD_BIO_TAGS,
) -> list[dict[str, object]]:
    """Convert token and BIO tag sequences into entity span dicts.

    Uses half-open token intervals: start_token inclusive, end_token exclusive.
    """
    if len(tokens) != len(tags):
        raise ValueError(
            f"Token length ({len(tokens)}) does not match tag length ({len(tags)})."
        )

    seq_tags = list(tags)
    if repair_first:
        seq_tags, _ = repair_bio_tags(seq_tags, valid_tags=valid_tags)

    entities: list[dict[str, object]] = []
    active_type: str | None = None
    active_start: int | None = None

    def flush(end_idx: int) -> None:
        nonlocal active_type, active_start
        if active_type is not None and active_start is not None:
            span_tokens = list(tokens[active_start:end_idx])
            entities.append(
                {
                    "start_token": active_start,
                    "end_token": end_idx,
                    "type": active_type,
                    "tokens": span_tokens,
                    "text": " ".join(span_tokens),
                }
            )
            active_type = None
            active_start = None

    for idx, tag in enumerate(seq_tags):
        if tag == "O":
            flush(idx)
        elif tag.startswith("B-"):
            flush(idx)
            active_type = tag[2:]
            active_start = idx
        elif tag.startswith("I-"):
            entity_type = tag[2:]
            if active_type == entity_type:
                continue
            flush(idx)
            active_type = entity_type
            active_start = idx
        else:
            flush(idx)

    flush(len(seq_tags))
    return entities
