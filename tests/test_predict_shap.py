"""Per-prediction exact TreeSHAP explanation (lgb_service._compute_explanation).

The synthetic tests train a tiny LightGBM Booster on the serving feature layout, so they run
anywhere. test_real_bundle_explanation runs against the actual serving artifacts when they are
on disk (SERVING_MODEL_TXT_PATH + SERVING_ENCODERS_PATH, else the cardatasys checkout next to
this repo) and is skipped otherwise.

Log values ship rounded to 6 decimals, so payload-level additivity is checked at 1e-5
(base + ~12 rounded groups ≤ ~7e-6 off the raw model output).
"""
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from app.core.config import settings
from app.services import lgb_service
from app.services.lgb_service import PRICE_CAP_LOG, _compute_explanation, _explain_group

ADDITIVITY_TOL = 1e-5

CAT_COLS = ["brand", "kb_body_type", "kb_drivetrain", "segment", "kb_transmission", "kb_fuel",
            "roof_state", "hood_state", "trunk_state"]
NUM_COLS = ["vehicle_age", "gb_mileage", "power_hp_val", "engine_cc_val",
            "door_changed", "door_painted", "door_local",
            "fender_changed", "fender_painted", "fender_local",
            "bumper_changed", "bumper_painted", "bumper_local", "is_heavy_damaged"]
EMBED_COLS = [f"model_{i}" for i in range(5)] + [f"series_{i}" for i in range(3)]
FEAT_COLS = CAT_COLS + NUM_COLS + EMBED_COLS  # same order as the real encoders.pkl feat_cols

# The contract, written out independently of the service so a drift in either shows up.
DAMAGE_COLS = ["roof_state", "hood_state", "trunk_state",
               "door_changed", "door_painted", "door_local",
               "fender_changed", "fender_painted", "fender_local",
               "bumper_changed", "bumper_painted", "bumper_local", "is_heavy_damaged"]
CONTRACT_GROUPS = {
    "vehicle_age": ["vehicle_age"],
    "gb_mileage": ["gb_mileage"],
    "engine": ["power_hp_val", "engine_cc_val"],
    "damage": DAMAGE_COLS,
    "model_series": EMBED_COLS,
    "segment": ["segment"],
    "kb_body_type": ["kb_body_type"],
    "kb_drivetrain": ["kb_drivetrain"],
    "kb_transmission": ["kb_transmission"],
    "kb_fuel": ["kb_fuel"],
    "brand": ["brand"],
}
CAT_CARD = {"brand": 2, "kb_body_type": 6, "kb_drivetrain": 4, "segment": 6,
            "kb_transmission": 3, "kb_fuel": 4, "roof_state": 4, "hood_state": 4,
            "trunk_state": 4}

# A real car (parity_examples.json → "many_comparables").
SAMPLE_CAR = {
    "model": "520i M Sport", "series": "5 Serisi", "brand": "bmw",
    "kb_body_type": "Sedan", "kb_drivetrain": "Arkadan İtiş", "segment": "E",
    "kb_transmission": "Otomatik", "kb_fuel": "Benzin",
    "roof_state": "original", "hood_state": "original", "trunk_state": "original",
    "vehicle_age": 3, "gb_mileage": 6800, "power_hp_val": 170.0, "engine_cc_val": 1597.0,
    "door_changed": 0, "door_painted": 0, "door_local": 0,
    "fender_changed": 0, "fender_painted": 0, "fender_local": 0,
    "bumper_changed": 0, "bumper_painted": 0, "bumper_local": 0,
    "is_heavy_damaged": 0,
}


def _to_price(log_v: float) -> int:
    """Same as predict_price's to_price closure."""
    return int(round(float(np.expm1(np.clip(log_v, 0.0, PRICE_CAP_LOG)))))


def _synthetic(n: int, seed: int, extra: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    d: dict = {c: rng.integers(0, CAT_CARD[c], n) for c in CAT_COLS}
    d["vehicle_age"] = rng.integers(0, 25, n).astype(float)
    d["gb_mileage"] = rng.uniform(0, 300_000, n)
    d["power_hp_val"] = rng.uniform(100, 500, n)
    d["engine_cc_val"] = rng.uniform(1300, 4400, n)
    for c in ("door_changed", "door_painted", "door_local",
              "fender_changed", "fender_painted", "fender_local"):
        d[c] = rng.integers(0, 5, n).astype(float)
    for c in ("bumper_changed", "bumper_painted", "bumper_local"):
        d[c] = rng.integers(0, 3, n).astype(float)
    d["is_heavy_damaged"] = rng.integers(0, 2, n).astype(float)
    for c in EMBED_COLS:
        d[c] = rng.normal(0.0, 1.0, n)
    cols = FEAT_COLS + (["listing_hour"] if extra else [])
    if extra:
        d["listing_hour"] = rng.integers(0, 24, n).astype(float)
    df = pd.DataFrame(d)[cols]
    y = (14.5 - 0.06 * df["vehicle_age"] - 1.5e-6 * df["gb_mileage"]
         + 0.002 * df["power_hp_val"] + 0.0001 * df["engine_cc_val"]
         - 0.03 * (df["door_changed"] + df["fender_changed"] + df["bumper_changed"])
         - 0.01 * (df["door_painted"] + df["fender_painted"]) - 0.08 * (df["roof_state"] == 3)
         - 0.3 * df["is_heavy_damaged"] + 0.2 * df["model_0"] + 0.1 * df["series_0"]
         + 0.05 * df["segment"] + 0.1 * df["brand"] + 0.03 * df["kb_fuel"]
         + 0.02 * df["kb_drivetrain"] - 0.02 * df["kb_transmission"]
         + 0.01 * df["kb_body_type"] + rng.normal(0.0, 0.03, n))
    if extra:
        y = y + 0.01 * df["listing_hour"]
    return df, y.to_numpy()


def _train(df: pd.DataFrame, y: np.ndarray) -> lgb.Booster:
    params = {"objective": "regression", "num_leaves": 15, "min_data_in_leaf": 10,
              "learning_rate": 0.1, "verbose": -1, "seed": 0, "deterministic": True,
              "num_threads": 1}
    ds = lgb.Dataset(df, label=y, categorical_feature=CAT_COLS)
    return lgb.train(params, ds, num_boost_round=60)


@pytest.fixture(scope="module")
def synth():
    df, y = _synthetic(800, seed=0)
    return _train(df, y), df


@pytest.fixture(scope="module")
def synth_extra():
    df, y = _synthetic(800, seed=1, extra=True)
    return _train(df, y), df


class _NoContribModel:
    """A fallback model type whose predict() has no pred_contrib (CatBoost, plain sklearn)."""

    def __init__(self, inner):
        self._inner = inner

    def predict(self, X):
        return self._inner.predict(X)


class _OffsetModel:
    """Contributions that don't reach predict(): stands in for e.g. a log-link objective."""

    def __init__(self, inner, offset):
        self._inner, self._offset = inner, offset

    def predict(self, X, **kw):
        out = self._inner.predict(X, **kw)
        return out if kw.get("pred_contrib") else out + self._offset


class _Spy:
    """Records every predict() call (X object + kwargs) and delegates."""

    def __init__(self, inner):
        self._inner, self.calls = inner, []

    def predict(self, X, **kw):
        self.calls.append((X, kw))
        return self._inner.predict(X, **kw)


def _payload_total(exp: dict) -> float:
    return exp["base_log"] + sum(g["log_contrib"] for g in exp["groups"])


# ─── a. additivity ───────────────────────────────────────────────────

def test_additivity_exact(synth):
    booster, df = synth
    for i in range(25):
        X = df.iloc[[i]]
        exp = _compute_explanation(booster, X, FEAT_COLS, _to_price)
        assert exp is not None
        raw = float(booster.predict(X)[0])
        assert abs(_payload_total(exp) - raw) < ADDITIVITY_TOL
        assert abs(exp["pred_log"] - raw) < ADDITIVITY_TOL
        assert exp["method"] == "exact_treeshap"
        base_unrounded = float(booster.predict(X, pred_contrib=True)[0, -1])
        assert exp["base_price"] == _to_price(base_unrounded)
        assert abs(exp["base_log"] - base_unrounded) < ADDITIVITY_TOL


def test_groups_follow_contract(synth):
    booster, df = synth
    X = df.iloc[[7]]
    exp = _compute_explanation(booster, X, FEAT_COLS, _to_price)
    assert exp is not None
    contrib = dict(zip(FEAT_COLS, booster.predict(X, pred_contrib=True)[0, :-1]))
    got = {g["key"]: g["log_contrib"] for g in exp["groups"]}
    assert set(got) == set(CONTRACT_GROUPS)  # no "other" for the serving layout
    for key, cols in CONTRACT_GROUPS.items():
        assert got[key] == pytest.approx(sum(contrib[c] for c in cols), abs=1e-6)


def test_payload_types_are_json_safe(synth):
    booster, df = synth
    exp = _compute_explanation(booster, df.iloc[[3]], FEAT_COLS, _to_price)
    assert exp is not None
    assert type(exp["base_price"]) is int
    for k in ("base_log", "pred_log"):
        assert type(exp[k]) is float
    for g in exp["groups"]:
        assert set(g) == {"key", "log_contrib", "pct_effect"}
        assert type(g["key"]) is str
        assert type(g["log_contrib"]) is float and type(g["pct_effect"]) is float
    json.dumps(exp, allow_nan=False)  # Starlette's JSONResponse refuses NaN/inf


# ─── b. pct_effect ───────────────────────────────────────────────────

def test_pct_effect_formula(synth):
    booster, df = synth
    for i in range(10):
        exp = _compute_explanation(booster, df.iloc[[i]], FEAT_COLS, _to_price)
        assert exp is not None
        for g in exp["groups"]:
            assert g["pct_effect"] == round(float(np.expm1(g["log_contrib"])) * 100.0, 1)


# ─── c. ordering, "other", graceful degradation ──────────────────────

def test_sorted_by_abs_contribution(synth):
    booster, df = synth
    for i in range(10):
        exp = _compute_explanation(booster, df.iloc[[i]], FEAT_COLS, _to_price)
        assert exp is not None
        mags = [abs(g["log_contrib"]) for g in exp["groups"]]
        assert mags == sorted(mags, reverse=True)


def test_unexpected_column_goes_to_other(synth_extra):
    booster, df = synth_extra
    feat = FEAT_COLS + ["listing_hour"]
    X = df.iloc[[5]]
    exp = _compute_explanation(booster, X, feat, _to_price)
    assert exp is not None
    got = {g["key"]: g["log_contrib"] for g in exp["groups"]}
    assert set(got) == set(CONTRACT_GROUPS) | {"other"}
    contrib = booster.predict(X, pred_contrib=True)[0]
    assert got["other"] == pytest.approx(contrib[feat.index("listing_hour")], abs=1e-6)
    assert abs(_payload_total(exp) - float(booster.predict(X)[0])) < ADDITIVITY_TOL


def test_group_mapping_edges():
    assert _explain_group("model_149") == "model_series"
    assert _explain_group("series_0") == "model_series"
    assert _explain_group("model") == "model_series"
    assert _explain_group("series") == "model_series"
    assert _explain_group("model_x") == "other"
    assert _explain_group("submodel_1") == "other"
    assert _explain_group("roof_state") == "damage"
    assert _explain_group("engine_cc_val") == "engine"


def test_only_groups_present_in_feat_cols_are_emitted(synth):
    booster, df = synth
    # A bundle without embeddings: train on the non-text columns only.
    cols = CAT_COLS + NUM_COLS
    _, y = _synthetic(800, seed=0)
    small = _train(df[cols], y)
    exp = _compute_explanation(small, df[cols].iloc[[0]], cols, _to_price)
    assert exp is not None
    assert "model_series" not in {g["key"] for g in exp["groups"]}


def test_sklearn_wrapper_supported(synth):
    """The combined-pickle rollback bundle may hold an LGBMRegressor instead of a Booster."""
    pytest.importorskip("sklearn")
    _, df = synth
    _, y = _synthetic(800, seed=0)
    reg = lgb.LGBMRegressor(n_estimators=40, num_leaves=15, min_child_samples=10,
                            verbose=-1, random_state=0, n_jobs=1)
    reg.fit(df, y, categorical_feature=CAT_COLS)
    X = df.iloc[[2]]
    exp = _compute_explanation(reg, X, FEAT_COLS, _to_price)
    assert exp is not None
    assert abs(_payload_total(exp) - float(reg.predict(X)[0])) < ADDITIVITY_TOL


def test_no_pred_contrib_returns_none(synth):
    booster, df = synth
    model = _NoContribModel(booster)
    with pytest.raises(TypeError):
        model.predict(df.iloc[[0]], pred_contrib=True)
    assert _compute_explanation(model, df.iloc[[0]], FEAT_COLS, _to_price) is None


def test_shape_mismatch_returns_none(synth):
    booster, df = synth
    assert _compute_explanation(booster, df.iloc[[0]], FEAT_COLS[:-1], _to_price) is None


def test_additivity_guard_omits_and_warns(synth, caplog):
    booster, df = synth
    with caplog.at_level(logging.WARNING, logger="app.services.lgb_service"):
        exp = _compute_explanation(_OffsetModel(booster, 1e-3), df.iloc[[0]], FEAT_COLS,
                                   _to_price)
    assert exp is None
    assert any("misses the model output" in r.getMessage() for r in caplog.records)
    # Below the guard's 1e-4 the explanation still ships.
    assert _compute_explanation(_OffsetModel(booster, 1e-6), df.iloc[[0]], FEAT_COLS,
                                _to_price) is not None


class _StubVec:
    def transform(self, texts):
        return texts


class _StubSVD:
    """Deterministic stand-in for the TF-IDF → SVD embedding."""

    def __init__(self, k):
        self.k = k

    def transform(self, texts):
        rng = np.random.default_rng(sum(map(ord, texts[0])))
        return rng.normal(0.0, 1.0, size=(1, self.k))


def _synthetic_bundle(model) -> dict:
    cat_maps = {c: {f"v{i}": i for i in range(CAT_CARD[c])} for c in CAT_COLS}
    cat_maps["brand"] = {"bmw": 0, "audi": 1}
    cat_maps["segment"] = {s: i for i, s in enumerate(["B", "C", "D", "E", "F", "S"])}
    cat_maps["kb_body_type"]["Sedan"] = 0
    cat_maps["kb_fuel"]["Benzin"] = 1
    for c in ("roof_state", "hood_state", "trunk_state"):
        cat_maps[c].update({"original": 0, "painted": 1, "local": 2, "changed": 3})
    return {
        "model": model, "cat_maps": cat_maps, "feat_cols": FEAT_COLS,
        "CAT": CAT_COLS, "NUM": NUM_COLS, "TEXT": ["model", "series"],
        "tfidf": {"model": {"vec": _StubVec(), "svd": _StubSVD(5), "n": 5},
                  "series": {"vec": _StubVec(), "svd": _StubSVD(3), "n": 3}},
        "CONFORMAL_Q": 0.13,
    }


def test_predict_price_with_and_without_explanation(synth, monkeypatch):
    booster, _ = synth
    spy = _Spy(booster)
    monkeypatch.setattr(lgb_service, "_BUNDLE", _synthetic_bundle(spy))
    out = lgb_service.predict_price(dict(SAMPLE_CAR))
    exp = out["explanation"]

    # The explanation came from the exact frame the price came from.
    (X_price, kw_price), (X_contrib, kw_contrib) = spy.calls[0], spy.calls[1]
    assert kw_price == {} and kw_contrib == {"pred_contrib": True}
    assert X_contrib is X_price
    raw = float(booster.predict(X_price)[0])
    assert abs(_payload_total(exp) - raw) < ADDITIVITY_TOL
    if 0.0 < raw < PRICE_CAP_LOG:
        assert abs(_to_price(exp["pred_log"]) - out["price"]) <= max(1, out["price"] * 1e-6)
    json.dumps(out, allow_nan=False)

    # A model without pred_contrib: same response, minus the explanation key.
    monkeypatch.setattr(lgb_service, "_BUNDLE", _synthetic_bundle(_NoContribModel(booster)))
    out_plain = lgb_service.predict_price(dict(SAMPLE_CAR))
    assert "explanation" not in out_plain
    assert out_plain == {k: v for k, v in out.items() if k != "explanation"}


# ─── d. real serving bundle (skipped when not on disk) ───────────────

_SIBLING_SERVE = Path(__file__).resolve().parents[3] / "cardatasys" / "data" / "serving" / "serve"


def _real_bundle_paths() -> tuple[Path, Path]:
    if settings.SERVING_MODEL_TXT_PATH and settings.SERVING_ENCODERS_PATH:
        return Path(settings.SERVING_MODEL_TXT_PATH), Path(settings.SERVING_ENCODERS_PATH)
    return _SIBLING_SERVE / "lightgbm_tfidf_svd.txt", _SIBLING_SERVE / "encoders.pkl"


@pytest.fixture
def real_bundle(monkeypatch):
    txt, enc = _real_bundle_paths()
    if not (txt.is_file() and enc.is_file()):
        pytest.skip(f"no local serving bundle ({txt}, {enc})")
    monkeypatch.setattr(settings, "SERVING_MODEL_TXT_PATH", str(txt))
    monkeypatch.setattr(settings, "SERVING_ENCODERS_PATH", str(enc))
    monkeypatch.setattr(lgb_service, "_BUNDLE", None)  # restored (to None) after the test
    return lgb_service.load_model(force=True)


def test_real_bundle_explanation(real_bundle):
    booster = real_bundle["model"]
    feat = real_bundle["feat_cols"]
    spy = _Spy(booster)
    real_bundle["model"] = spy
    try:
        out = lgb_service.predict_price(dict(SAMPLE_CAR))
    finally:
        real_bundle["model"] = booster

    exp = out.get("explanation")
    assert exp is not None, "explanation missing for the real bundle"
    X = spy.calls[0][0]
    assert spy.calls[1][0] is X and spy.calls[1][1] == {"pred_contrib": True}
    raw = float(booster.predict(X)[0])
    assert abs(_payload_total(exp) - raw) < ADDITIVITY_TOL
    assert abs(exp["pred_log"] - raw) < ADDITIVITY_TOL
    if 0.0 < raw < PRICE_CAP_LOG:
        # 6-decimal pred_log → at most a few TL off on a multi-million price.
        assert abs(_to_price(exp["pred_log"]) - out["price"]) <= max(1, out["price"] * 1e-6)

    expected_keys = {_explain_group(c) for c in feat}
    assert {g["key"] for g in exp["groups"]} == expected_keys
    mags = [abs(g["log_contrib"]) for g in exp["groups"]]
    assert mags == sorted(mags, reverse=True)
    for g in exp["groups"]:
        assert g["pct_effect"] == round(float(np.expm1(g["log_contrib"])) * 100.0, 1)
    json.dumps(out, allow_nan=False)
