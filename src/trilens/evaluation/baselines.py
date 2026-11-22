"""Baselines and controls, refit from the processed data at evaluation time (nothing pickled).

* HGB on window aggregates: the proposal's LightGBM baseline (sklearn HistGradientBoosting, same algorithm family,
  no system OpenMP dependency; D-HGB). Trained on exactly the ledger's training windows.
* Event-count rule: escalate when a window has many events (shows how much volume alone explains).
* Identifier-only control: HGB on host octet, most common destination port and hour; should be weak.
* View-presence control: HGB on the string-view presence flag alone; absence of a view must not reveal the label.
* Shuffled-label control: HGB on real features with permuted training labels; should be at chance.
* String baselines: char n-gram logistic regression, and a length/entropy control.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trilens.data.dataset import WindowSet
from trilens.data.strings import shape_features


def window_aggregates(ws: WindowSet) -> np.ndarray:
    """Mean, max and std of every event feature plus the window context (the tabular baseline's input)."""
    agg = np.stack([np.concatenate([e.mean(0), e.max(0), e.std(0)]) for e in ws.events])
    return np.concatenate([agg, ws.context], axis=1)


def identifier_features(ws: WindowSet) -> np.ndarray:
    """Identifiers the models must not rely on: last host octet, top destination port, hour of day."""
    return ws.meta.select("host_octet", "top_resp_p", "hour").fill_null(0).to_numpy().astype(np.float32)


def presence_features(ws: WindowSet) -> np.ndarray:
    """Per-view presence flags only (the strings view; conn is always present, graph not built yet)."""
    return ws.meta["views"].struct.field("strings").to_numpy().astype(np.float32)[:, None]


def hgb(seed: int) -> HistGradientBoostingClassifier:
    """The tabular baseline configuration (fixed, not tuned on test)."""
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=False,
                                          class_weight="balanced", random_state=seed)


def fit_hgb(x: np.ndarray, y: np.ndarray, seed: int, shuffle: bool = False) -> HistGradientBoostingClassifier:
    """Fit HGB; with ``shuffle`` the training labels are permuted first (shuffled-label control)."""
    if shuffle:
        y = np.random.default_rng(seed).permutation(y)
    return hgb(seed).fit(x, y)


def proba_full(model: HistGradientBoostingClassifier, x: np.ndarray, n_classes: int) -> np.ndarray:
    """predict_proba expanded to all classes (a class absent from training gets probability 0)."""
    p = np.zeros((len(x), n_classes))
    p[:, model.classes_] = model.predict_proba(x)
    return p


def count_rule_threshold(log_events_benign: np.ndarray, budget: float) -> float:
    """Smallest event-count threshold that escalates at most ``budget`` of validation benign windows."""
    return float(np.quantile(log_events_benign, 1 - budget, method="higher")) + 1e-9


def char_ngram_lr(texts: list[str], y: np.ndarray, seed: int) -> object:
    """Character 2-5-gram TF-IDF + logistic regression: the fair non-neural baseline for the string model."""
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=2000, C=4.0, random_state=seed)).fit(texts, y)


def shape_lr(texts: list[str], y: np.ndarray, seed: int) -> object:
    """Length/entropy/character-class control for the string model."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)).fit(
        shape_features(texts), y)
