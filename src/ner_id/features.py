"""Feature extraction for Indonesian NER sequence models."""

from __future__ import annotations

import unicodedata
from typing import Any, Sequence

FEATURE_SETS: tuple[str, ...] = ("basic", "context_affix")


def _is_punct(token: str) -> bool:
    if not token:
        return False
    return all(unicodedata.category(ch).startswith("P") for ch in token)


def _word_shape(token: str) -> str:
    chars: list[str] = []
    for ch in token:
        if ch.isupper():
            chars.append("X")
        elif ch.islower():
            chars.append("x")
        elif ch.isdigit():
            chars.append("d")
        else:
            chars.append(ch)
    return "".join(chars)


def _short_shape(shape: str) -> str:
    if not shape:
        return ""
    compressed = [shape[0]]
    for ch in shape[1:]:
        if ch != compressed[-1]:
            compressed.append(ch)
    return "".join(compressed)


def _length_bucket(length: int) -> str:
    if length <= 3:
        return "short"
    if length <= 8:
        return "medium"
    if length <= 20:
        return "long"
    return "very_long"


def token_to_features(
    tokens: Sequence[str],
    index: int,
    feature_set: str = "context_affix",
) -> dict[str, Any]:
    """Build a feature dictionary for tokens[index]."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unsupported feature_set '{feature_set}'. Choose from {FEATURE_SETS}.")

    word = tokens[index]
    n = len(tokens)
    lower = word.lower()
    is_punct = _is_punct(word)
    has_digit = any(ch.isdigit() for ch in word)
    has_hyphen = "-" in word

    if feature_set == "basic":
        feats: dict[str, Any] = {
            "bias": 1.0,
            "word.exact": word,
            "word.lower": lower,
            "word.istitle": word.istitle(),
            "word.isupper": word.isupper(),
            "word.isdigit": word.isdigit(),
            "word.is_punct": is_punct,
            "word.has_digit": has_digit,
            "word.has_hyphen": has_hyphen,
            "BOS": index == 0,
            "EOS": index == n - 1,
        }
        return feats

    shape = _word_shape(word)
    short_shape = _short_shape(shape)
    feats = {
        "bias": 1.0,
        "word.exact": word,
        "word.lower": lower,
        "word.istitle": word.istitle(),
        "word.isupper": word.isupper(),
        "word.islower": word.islower(),
        "word.isdigit": word.isdigit(),
        "word.is_punct": is_punct,
        "word.has_digit": has_digit,
        "word.has_hyphen": has_hyphen,
        "word.has_dot": "." in word,
        "word.has_slash": "/" in word,
        "word.has_apostrophe": "'" in word,
        "word.shape": shape,
        "word.short_shape": short_shape,
        "word.len": min(len(word), 15),
        "word.pref1": lower[:1],
        "word.pref2": lower[:2],
        "word.pref3": lower[:3],
        "word.suf1": lower[-1:],
        "word.suf2": lower[-2:],
        "word.suf3": lower[-3:],
        "BOS": index == 0,
        "EOS": index == n - 1,
        "is_second": index == 1,
        "is_second_last": index == n - 2,
        "seq_len_bucket": _length_bucket(n),
    }

    if index > 0:
        prev1 = tokens[index - 1]
        prev1_lower = prev1.lower()
        prev1_shape = _word_shape(prev1)
        feats.update(
            {
                "-1:word.exact": prev1,
                "-1:word.lower": prev1_lower,
                "-1:word.istitle": prev1.istitle(),
                "-1:word.isupper": prev1.isupper(),
                "-1:word.isdigit": prev1.isdigit(),
                "-1:word.is_punct": _is_punct(prev1),
                "-1:word.shape": prev1_shape,
                "-1:word.short_shape": _short_shape(prev1_shape),
                "-1:word.suf2": prev1_lower[-2:],
                "-1:word.suf3": prev1_lower[-3:],
                "-1+0:lower": f"{prev1_lower}||{lower}",
                "-1+0:title_pair": f"{int(prev1.istitle())}{int(word.istitle())}",
            }
        )

    if index > 1:
        prev2 = tokens[index - 2]
        feats.update(
            {
                "-2:word.lower": prev2.lower(),
                "-2:word.istitle": prev2.istitle(),
                "-2:word.is_punct": _is_punct(prev2),
                "-2:word.short_shape": _short_shape(_word_shape(prev2)),
            }
        )

    if index < n - 1:
        next1 = tokens[index + 1]
        next1_lower = next1.lower()
        next1_shape = _word_shape(next1)
        feats.update(
            {
                "+1:word.exact": next1,
                "+1:word.lower": next1_lower,
                "+1:word.istitle": next1.istitle(),
                "+1:word.isupper": next1.isupper(),
                "+1:word.isdigit": next1.isdigit(),
                "+1:word.is_punct": _is_punct(next1),
                "+1:word.shape": next1_shape,
                "+1:word.short_shape": _short_shape(next1_shape),
                "+1:word.suf2": next1_lower[-2:],
                "+1:word.suf3": next1_lower[-3:],
                "0+1:lower": f"{lower}||{next1_lower}",
                "0+1:title_pair": f"{int(word.istitle())}{int(next1.istitle())}",
            }
        )

    if index < n - 2:
        next2 = tokens[index + 2]
        feats.update(
            {
                "+2:word.lower": next2.lower(),
                "+2:word.istitle": next2.istitle(),
                "+2:word.is_punct": _is_punct(next2),
                "+2:word.short_shape": _short_shape(_word_shape(next2)),
            }
        )

    return feats


def sentence_to_features(
    tokens: Sequence[str],
    feature_set: str = "context_affix",
) -> list[dict[str, Any]]:
    """Extract feature dicts for every token in a sentence."""
    return [
        token_to_features(tokens, idx, feature_set=feature_set)
        for idx in range(len(tokens))
    ]
