"""SHA-256 verified XGBoost classifier loader with exact pure-Python 300-tree JSON evaluator fallback."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from card_tc_guardrail.core.config import DEFAULT_MODEL_CARD_PATH, FEATURE_ORDER


def sha256_of(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _parse_base_score(raw: Any) -> float:
    """Parse XGBoost JSON base_score (e.g., '[5E-1]' or '0.5' or 0.5)."""
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().strip("[]").strip()
    if "," in s:
        s = s.split(",", 1)[0].strip()
    return float(s)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


@dataclass
class _CompiledTree:
    left_children: List[int]
    right_children: List[int]
    split_indices: List[int]
    split_conditions: List[float]
    default_left: List[int]
    leaf_weights: List[float]
    node_expected: List[float]


class PurePythonXGBoostModel:
    """Exact pure-Python evaluator for binary:logistic XGBoost JSON models.

    Evaluates every tree in `models/hallucination_classifier.json` using the exact XGBoost
    routing rule (`val < split_condition`, NaN routed via `default_left`), accumulates leaf
    weights on the log-odds margin with `base_score`, applies `sigmoid(margin)`, and computes
    exact telescoping path-delta feature contributions using hessian-weighted expected node
    values (Saabas attribution).
    """

    def __init__(self, model_json: Dict[str, Any]) -> None:
        learner = model_json["learner"]
        obj_name = learner.get("objective", {}).get("name", "binary:logistic")
        if obj_name != "binary:logistic":
            raise ValueError(f"Unsupported XGBoost objective for PurePythonXGBoostModel: {obj_name}")

        params = learner["learner_model_param"]
        self.base_score: float = _parse_base_score(params.get("base_score", 0.5))
        clamped = min(max(self.base_score, 1e-12), 1.0 - 1e-12)
        self.base_margin: float = math.log(clamped / (1.0 - clamped))
        self.num_features: int = int(params.get("num_feature", len(FEATURE_ORDER)))
        self.feature_names: List[str] = list(learner.get("feature_names") or FEATURE_ORDER)

        raw_trees = learner["gradient_booster"]["model"]["trees"]
        self.trees: List[_CompiledTree] = [self._compile_tree(t) for t in raw_trees]

    @classmethod
    def from_file(cls, path: Path | str) -> "PurePythonXGBoostModel":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data)

    @staticmethod
    def _compile_tree(tree: Dict[str, Any]) -> _CompiledTree:
        left = [int(v) for v in tree["left_children"]]
        right = [int(v) for v in tree["right_children"]]
        split_idx = [int(v) for v in tree["split_indices"]]
        split_cond = [float(v) for v in tree["split_conditions"]]
        default_left = [int(v) for v in tree["default_left"]]
        base_weights = [float(v) for v in tree["base_weights"]]
        sum_hessian = [float(v) for v in tree.get("sum_hessian", [1.0] * len(left))]

        # Compute post-shrinkage expected value bottom-up so root-to-leaf deltas telescope
        # exactly to (leaf_weight - root_expected) in log-odds units.
        n_nodes = len(left)
        node_expected = [0.0] * n_nodes
        for idx in range(n_nodes - 1, -1, -1):
            lc = left[idx]
            rc = right[idx]
            if lc == -1:
                node_expected[idx] = base_weights[idx]
            else:
                hl = max(sum_hessian[lc], 0.0)
                hr = max(sum_hessian[rc], 0.0)
                total_h = hl + hr
                if total_h > 0.0:
                    node_expected[idx] = (
                        node_expected[lc] * hl + node_expected[rc] * hr
                    ) / total_h
                else:
                    node_expected[idx] = 0.5 * (node_expected[lc] + node_expected[rc])

        return _CompiledTree(
            left_children=left,
            right_children=right,
            split_indices=split_idx,
            split_conditions=split_cond,
            default_left=default_left,
            leaf_weights=base_weights,
            node_expected=node_expected,
        )

    @property
    def n_trees(self) -> int:
        return len(self.trees)

    def _to_matrix(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if list(X.columns) == self.feature_names:
                arr = X.to_numpy(dtype=float)
            else:
                arr = X[self.feature_names].to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {arr.shape[1]}")
        return arr

    def _eval_row(self, row: Sequence[float]) -> Tuple[float, np.ndarray, float]:
        margin = self.base_margin
        contribs = np.zeros(self.num_features, dtype=float)
        bias = self.base_margin

        for tree in self.trees:
            node = 0
            bias += tree.node_expected[0]
            left = tree.left_children
            right = tree.right_children
            s_idx = tree.split_indices
            s_cond = tree.split_conditions
            d_left = tree.default_left
            expected = tree.node_expected

            while left[node] != -1:
                f = s_idx[node]
                val = row[f]
                if math.isnan(val):
                    nxt = left[node] if d_left[node] else right[node]
                elif val < s_cond[node]:
                    nxt = left[node]
                else:
                    nxt = right[node]
                contribs[f] += expected[nxt] - expected[node]
                node = nxt

            margin += tree.leaf_weights[node]

        return margin, contribs, bias

    def predict_margin(self, X: Any) -> np.ndarray:
        mat = self._to_matrix(X)
        return np.array([self._eval_row(row)[0] for row in mat], dtype=float)

    def predict_proba(self, X: Any) -> np.ndarray:
        margins = self.predict_margin(X)
        p1 = np.array([_sigmoid(float(m)) for m in margins], dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def predict_contribs(self, X: Any) -> np.ndarray:
        """Return (n_samples, n_features + 1) array of log-odds feature contributions + bias."""
        mat = self._to_matrix(X)
        out = np.zeros((mat.shape[0], self.num_features + 1), dtype=float)
        for i, row in enumerate(mat):
            _, contribs, bias = self._eval_row(row)
            out[i, :-1] = contribs
            out[i, -1] = bias
        return out


@dataclass
class VerifiedClassifierBundle:
    """Container for the SHA-256 verified classifier, metadata card, and backend info."""

    classifier: Any
    card: Dict[str, Any]
    model_path: Path
    sha256: str
    backend: str  # "xgboost" or "pure_python_xgboost"
    feature_order: List[str]
    thresholds: Dict[str, float]

    def predict_probability(self, feature_values: Dict[str, float]) -> float:
        """Predict calibrated hallucination probability for a single feature dictionary."""
        X = self.to_dataframe(feature_values)
        return float(self.classifier.predict_proba(X)[0, 1])

    def to_dataframe(self, feature_values: Dict[str, float]) -> pd.DataFrame:
        row = [float(feature_values.get(f, np.nan)) for f in self.feature_order]
        return pd.DataFrame([row], columns=self.feature_order, dtype=float)

    def feature_contributions(self, feature_values: Dict[str, float]) -> List[Tuple[str, float, float]]:
        """Compute signed per-feature log-odds contributions sorted by |effect| descending."""
        X = self.to_dataframe(feature_values)
        if self.backend == "xgboost":
            from xgboost import DMatrix

            contrib = self.classifier.get_booster().predict(DMatrix(X), pred_contribs=True)[0][:-1]
        elif isinstance(self.classifier, PurePythonXGBoostModel):
            contrib = self.classifier.predict_contribs(X)[0][:-1]
        else:
            return []

        order = np.argsort(-np.abs(contrib))
        return [
            (self.feature_order[int(i)], float(contrib[int(i)]), float(X.iloc[0, int(i)]))
            for i in order
        ]


def load_verified_classifier(
    model_card_path: Optional[Path | str] = None,
    prefer_native_xgboost: bool = True,
) -> VerifiedClassifierBundle:
    """Load and SHA-256 verify `hallucination_classifier.json` using `model_card.json`.

    Uses `xgboost.XGBClassifier` when installed and `prefer_native_xgboost=True`; otherwise
    seamlessly falls back to `PurePythonXGBoostModel` executing the exact 300 JSON trees.
    """
    card_path = Path(model_card_path) if model_card_path is not None else DEFAULT_MODEL_CARD_PATH
    if not card_path.is_file():
        raise FileNotFoundError(f"Model card not found at {card_path}")

    card = json.loads(card_path.read_text(encoding="utf-8"))
    model_path = card_path.parent / card["model_file"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")

    actual_sha = sha256_of(model_path)
    expected_sha = card["model_sha256"]
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"SHA-256 verification failed for {model_path.name}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    feature_order = list(card.get("features") or FEATURE_ORDER)
    if feature_order != FEATURE_ORDER:
        raise RuntimeError(
            f"Feature order mismatch between model_card.json and config: {feature_order} != {FEATURE_ORDER}"
        )

    classifier: Any
    backend: str
    if prefer_native_xgboost:
        try:
            from xgboost import XGBClassifier

            clf = XGBClassifier()
            clf.load_model(str(model_path))
            classifier = clf
            backend = "xgboost"
        except ImportError:
            classifier = PurePythonXGBoostModel.from_file(model_path)
            backend = "pure_python_xgboost"
    else:
        classifier = PurePythonXGBoostModel.from_file(model_path)
        backend = "pure_python_xgboost"

    thresholds = dict(card.get("thresholds", {}))
    thresholds.setdefault("standard", 0.50)
    thresholds.setdefault("high_recall", 0.38)
    thresholds.setdefault("best_accuracy", 0.55)
    thresholds.setdefault("strict_disclosure", 0.35)

    return VerifiedClassifierBundle(
        classifier=classifier,
        card=card,
        model_path=model_path,
        sha256=actual_sha,
        backend=backend,
        feature_order=feature_order,
        thresholds=thresholds,
    )
