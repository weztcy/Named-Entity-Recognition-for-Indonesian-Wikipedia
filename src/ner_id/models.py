"""Baseline and sequence NER models with unified save/load and BIO decoding."""

from __future__ import annotations

import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import joblib
import sklearn_crfsuite
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier

from .bio import STANDARD_BIO_TAGS, repair_bio_tags
from .features import sentence_to_features


class BaseNERModel:
    """Base interface for Indonesian NER models."""

    model_name: str
    model_type: str

    def __init__(
        self,
        model_name: str,
        model_type: str,
        label_names: Sequence[str] = STANDARD_BIO_TAGS,
        repair_bio: bool = True,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_type = model_type
        self.label_names = list(label_names)
        self.repair_bio = repair_bio
        self.params = dict(params or {})

    def fit(
        self,
        tokens_list: Sequence[Sequence[str]],
        tags_list: Sequence[Sequence[str]],
        seed: int = 42,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def predict_raw(self, tokens_list: Sequence[Sequence[str]]) -> list[list[str]]:
        raise NotImplementedError

    def predict(self, tokens_list: Sequence[Sequence[str]]) -> list[list[str]]:
        raw_preds = self.predict_raw(tokens_list)
        if not self.repair_bio:
            return raw_preds
        repaired_all: list[list[str]] = []
        for seq in raw_preds:
            repaired, _ = repair_bio_tags(seq, valid_tags=self.label_names)
            repaired_all.append(repaired)
        return repaired_all

    def save(self, model_dir: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, model_dir: Path) -> "BaseNERModel":
        meta_path = model_dir / "metadata.json"
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        model_type = meta["model_type"]
        if model_type == "majority_dict":
            return MajorityDictBaseline.load_from_dir(model_dir, meta)
        if model_type == "linear_chain_crf":
            return LinearChainCRFModel.load_from_dir(model_dir, meta)
        if model_type == "logreg_token":
            return LogRegTokenModel.load_from_dir(model_dir, meta)
        raise ValueError(f"Unknown model_type in {meta_path}: {model_type}")


class MajorityDictBaseline(BaseNERModel):
    """Token-to-majority-tag dictionary baseline with 'O' fallback and BIO repair."""

    def __init__(
        self,
        model_name: str = "baseline_majority_dict",
        label_names: Sequence[str] = STANDARD_BIO_TAGS,
        fallback_tag: str = "O",
        repair_bio: bool = True,
    ) -> None:
        super().__init__(
            model_name=model_name,
            model_type="majority_dict",
            label_names=label_names,
            repair_bio=repair_bio,
            params={"fallback_tag": fallback_tag, "case_sensitive": True, "repair_bio": repair_bio},
        )
        self.fallback_tag = fallback_tag
        self.token_to_tag: dict[str, str] = {}

    def fit(
        self,
        tokens_list: Sequence[Sequence[str]],
        tags_list: Sequence[Sequence[str]],
        seed: int = 42,
    ) -> dict[str, Any]:
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for tokens, tags in zip(tokens_list, tags_list):
            for tok, tag in zip(tokens, tags):
                counts[tok][tag] += 1

        label_rank = {name: i for i, name in enumerate(self.label_names)}
        self.token_to_tag = {}
        for tok, tag_counter in counts.items():
            best_tag = min(
                tag_counter.keys(),
                key=lambda t: (-tag_counter[t], label_rank.get(t, 999)),
            )
            self.token_to_tag[tok] = best_tag

        return {
            "vocab_size": len(self.token_to_tag),
            "warnings": [],
            "converged": True,
        }

    def predict_raw(self, tokens_list: Sequence[Sequence[str]]) -> list[list[str]]:
        outputs: list[list[str]] = []
        for tokens in tokens_list:
            outputs.append([self.token_to_tag.get(tok, self.fallback_tag) for tok in tokens])
        return outputs

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "label_names": self.label_names,
            "repair_bio": self.repair_bio,
            "fallback_tag": self.fallback_tag,
            "params": self.params,
            "vocab_size": len(self.token_to_tag),
        }
        with (model_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        with (model_dir / "lexicon.json").open("w", encoding="utf-8") as f:
            json.dump(self.token_to_tag, f, ensure_ascii=False)

    @classmethod
    def load_from_dir(cls, model_dir: Path, meta: dict[str, Any]) -> "MajorityDictBaseline":
        obj = cls(
            model_name=meta["model_name"],
            label_names=meta["label_names"],
            fallback_tag=meta.get("fallback_tag", "O"),
            repair_bio=meta.get("repair_bio", True),
        )
        with (model_dir / "lexicon.json").open("r", encoding="utf-8") as f:
            obj.token_to_tag = json.load(f)
        return obj


class LinearChainCRFModel(BaseNERModel):
    """Linear-chain CRF trained on whole sequences with configurable features and L1/L2 penalties."""

    def __init__(
        self,
        model_name: str,
        feature_set: str = "context_affix",
        c1: float = 0.1,
        c2: float = 0.1,
        max_iterations: int = 150,
        all_possible_transitions: bool = True,
        label_names: Sequence[str] = STANDARD_BIO_TAGS,
        repair_bio: bool = True,
    ) -> None:
        params = {
            "feature_set": feature_set,
            "algorithm": "lbfgs",
            "c1": c1,
            "c2": c2,
            "max_iterations": max_iterations,
            "all_possible_transitions": all_possible_transitions,
            "repair_bio": repair_bio,
        }
        super().__init__(
            model_name=model_name,
            model_type="linear_chain_crf",
            label_names=label_names,
            repair_bio=repair_bio,
            params=params,
        )
        self.feature_set = feature_set
        self.c1 = c1
        self.c2 = c2
        self.max_iterations = max_iterations
        self.all_possible_transitions = all_possible_transitions
        self.crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=all_possible_transitions,
            verbose=False,
        )

    def fit(
        self,
        tokens_list: Sequence[Sequence[str]],
        tags_list: Sequence[Sequence[str]],
        seed: int = 42,
    ) -> dict[str, Any]:
        x_feats = [sentence_to_features(toks, feature_set=self.feature_set) for toks in tokens_list]
        y_tags = [list(tags) for tags in tags_list]

        captured_warnings: list[str] = []
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            self.crf.fit(x_feats, y_tags)
            for w in w_list:
                captured_warnings.append(str(w.message))

        num_state_features = len(getattr(self.crf, "state_features_", {}) or {})
        num_transitions = len(getattr(self.crf, "transition_features_", {}) or {})
        return {
            "num_state_features": num_state_features,
            "num_transition_features": num_transitions,
            "warnings": captured_warnings,
            "converged": len(captured_warnings) == 0,
        }

    def predict_raw(self, tokens_list: Sequence[Sequence[str]]) -> list[list[str]]:
        if not tokens_list:
            return []
        non_empty_indices = [i for i, toks in enumerate(tokens_list) if len(toks) > 0]
        results: list[list[str]] = [[] for _ in tokens_list]
        if non_empty_indices:
            x_feats = [
                sentence_to_features(tokens_list[i], feature_set=self.feature_set)
                for i in non_empty_indices
            ]
            preds = self.crf.predict(x_feats)
            for idx, pred_seq in zip(non_empty_indices, preds):
                results[idx] = list(pred_seq)
        return results

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "label_names": self.label_names,
            "repair_bio": self.repair_bio,
            "params": self.params,
        }
        with (model_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        joblib.dump(self.crf, model_dir / "crf_model.joblib")

    @classmethod
    def load_from_dir(cls, model_dir: Path, meta: dict[str, Any]) -> "LinearChainCRFModel":
        params = meta["params"]
        obj = cls(
            model_name=meta["model_name"],
            feature_set=params["feature_set"],
            c1=float(params["c1"]),
            c2=float(params["c2"]),
            max_iterations=int(params["max_iterations"]),
            all_possible_transitions=bool(params.get("all_possible_transitions", True)),
            label_names=meta["label_names"],
            repair_bio=bool(meta.get("repair_bio", True)),
        )
        obj.crf = joblib.load(model_dir / "crf_model.joblib")
        return obj


class LogRegTokenModel(BaseNERModel):
    """Independent token-level log-loss linear classifier (SGD) on the same feature dict."""

    def __init__(
        self,
        model_name: str = "logreg_sgd_context_affix",
        feature_set: str = "context_affix",
        alpha: float = 1e-5,
        max_iter: int = 50,
        label_names: Sequence[str] = STANDARD_BIO_TAGS,
        repair_bio: bool = True,
    ) -> None:
        params = {
            "feature_set": feature_set,
            "loss": "log_loss",
            "alpha": alpha,
            "max_iter": max_iter,
            "tol": 1e-3,
            "repair_bio": repair_bio,
        }
        super().__init__(
            model_name=model_name,
            model_type="logreg_token",
            label_names=label_names,
            repair_bio=repair_bio,
            params=params,
        )
        self.feature_set = feature_set
        self.alpha = alpha
        self.max_iter = max_iter
        self.vectorizer = DictVectorizer(sparse=True)
        self.clf: SGDClassifier | None = None

    def fit(
        self,
        tokens_list: Sequence[Sequence[str]],
        tags_list: Sequence[Sequence[str]],
        seed: int = 42,
    ) -> dict[str, Any]:
        flat_feats: list[dict[str, Any]] = []
        flat_tags: list[str] = []
        for toks, tags in zip(tokens_list, tags_list):
            sent_feats = sentence_to_features(toks, feature_set=self.feature_set)
            flat_feats.extend(sent_feats)
            flat_tags.extend(tags)

        x_mat = self.vectorizer.fit_transform(flat_feats)
        if hasattr(x_mat, "indices") and x_mat.indices.dtype != "int32":
            x_mat.indices = x_mat.indices.astype("int32")
            x_mat.indptr = x_mat.indptr.astype("int32")
        self.clf = SGDClassifier(
            loss="log_loss",
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=1e-3,
            random_state=seed,
        )
        captured_warnings: list[str] = []
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            self.clf.fit(x_mat, flat_tags)
            for w in w_list:
                captured_warnings.append(str(w.message))

        n_iter = int(getattr(self.clf, "n_iter_", 0))
        converged = n_iter < self.max_iter
        return {
            "num_features": len(self.vectorizer.feature_names_),
            "n_iter": n_iter,
            "warnings": captured_warnings,
            "converged": converged and len(captured_warnings) == 0,
        }

    def predict_raw(self, tokens_list: Sequence[Sequence[str]]) -> list[list[str]]:
        if self.clf is None:
            raise RuntimeError("Model has not been fitted or loaded.")
        results: list[list[str]] = [[] for _ in tokens_list]
        flat_feats: list[dict[str, Any]] = []
        lengths: list[tuple[int, int]] = []
        for idx, toks in enumerate(tokens_list):
            if len(toks) > 0:
                flat_feats.extend(sentence_to_features(toks, feature_set=self.feature_set))
                lengths.append((idx, len(toks)))

        if flat_feats:
            x_mat = self.vectorizer.transform(flat_feats)
            if hasattr(x_mat, "indices") and x_mat.indices.dtype != "int32":
                x_mat.indices = x_mat.indices.astype("int32")
                x_mat.indptr = x_mat.indptr.astype("int32")
            flat_preds = list(self.clf.predict(x_mat))
            offset = 0
            for idx, seq_len in lengths:
                results[idx] = flat_preds[offset : offset + seq_len]
                offset += seq_len
        return results

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "label_names": self.label_names,
            "repair_bio": self.repair_bio,
            "params": self.params,
        }
        with (model_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        joblib.dump({"vectorizer": self.vectorizer, "clf": self.clf}, model_dir / "logreg_model.joblib")

    @classmethod
    def load_from_dir(cls, model_dir: Path, meta: dict[str, Any]) -> "LogRegTokenModel":
        params = meta["params"]
        obj = cls(
            model_name=meta["model_name"],
            feature_set=params["feature_set"],
            alpha=float(params["alpha"]),
            max_iter=int(params["max_iter"]),
            label_names=meta["label_names"],
            repair_bio=bool(meta.get("repair_bio", True)),
        )
        bundle = joblib.load(model_dir / "logreg_model.joblib")
        obj.vectorizer = bundle["vectorizer"]
        obj.clf = bundle["clf"]
        return obj
