"""Price prediction — the best model only (LightGBM · TF-IDF+SVD).

The serving artifact (`serving/lightgbm_tfidf_svd.pkl`) is downloaded from S3 on
startup and held in memory (the model is NOT committed to git). The pickle bundles
the trained LightGBM model plus all preprocessing:
  { model, tfidf:{model,series}:{vec,svd,n}, cat_maps, feat_cols, CAT, NUM, TEXT }

Serving flow (mirrors the training pipeline):
  categoricals → cat_maps label-encode · numerics as-is ·
  model/series text → TF-IDF vec → SVD embedding (model_0..149, series_0..19) →
  assemble in feat_cols order → model.predict → np.expm1(clip(pred, 0, log1p(1.5e7))).

The 90% interval is the bundle's own conformal margin (encoders.pkl → CONFORMAL_Q, defined in
CONFORMAL_TANIM): q is the 90th percentile of the out-of-fold log errors, and the band is
expm1(clip(pred ± q, 0, log1p(1.5e7))). One q for the whole market → about −13% / +15% around
the estimate; it covers ~90% overall but less in the cheapest price quartile (technical report §8).

Each prediction also carries an exact TreeSHAP breakdown (`explanation`), computed by LightGBM
itself (predict(pred_contrib=True)) and summed into the offline SHAP notebook's feature groups.
It is optional: when it can't be computed or doesn't add up, the key is simply left out.
"""
import logging
import os
import pickle
import re
import threading
from typing import Optional

import numpy as np

from app.core.config import settings
from app.core.s3_client import download_to_tempfile
from app.services.segments import resolve_segment

logger = logging.getLogger(__name__)

_BUNDLE = None
_LOCK = threading.Lock()

# CAT/NUM come from the bundle; these mirror it as the accepted API input fields.
# Panel damage (2026-07-13 model onward): single panels carry a state, multi-panel
# groups carry per-operation counts. Anything the caller omits falls back to 0 (NUM)
# or an unseen-category -1 (CAT), so a stale caller silently loses the damage signal
# rather than erroring — keep these in step with app/models/schemas.py.
CAT_FIELDS = ["brand", "kb_body_type", "kb_drivetrain", "segment", "kb_transmission", "kb_fuel",
              "roof_state", "hood_state", "trunk_state"]
NUM_FIELDS = ["vehicle_age", "gb_mileage", "power_hp_val", "engine_cc_val",
              "door_changed", "door_painted", "door_local",
              "fender_changed", "fender_painted", "fender_local",
              "bumper_changed", "bumper_painted", "bumper_local", "is_heavy_damaged"]
PRICE_CAP_LOG = float(np.log1p(1.5e7))  # training clip: ₺15M
COVERAGE_PCT = 90  # CONFORMAL_Q is the 90th percentile of |OOF log error| (CONFORMAL_TANIM)

# Explanation groups. The keys mirror the offline SHAP notebook and the frontend labels them
# verbatim, so do not rename them. The model_*/series_* SVD dimensions are matched by pattern (their
# count follows the bundle); a feat_cols column that fits none of these goes to "other".
EXPLAIN_GROUPS: dict[str, tuple[str, ...]] = {
    "vehicle_age": ("vehicle_age",),
    "gb_mileage": ("gb_mileage",),
    "engine": ("power_hp_val", "engine_cc_val"),
    "damage": ("roof_state", "hood_state", "trunk_state",
               "door_changed", "door_painted", "door_local",
               "fender_changed", "fender_painted", "fender_local",
               "bumper_changed", "bumper_painted", "bumper_local", "is_heavy_damaged"),
    "segment": ("segment",),
    "kb_body_type": ("kb_body_type",),
    "kb_drivetrain": ("kb_drivetrain",),
    "kb_transmission": ("kb_transmission",),
    "kb_fuel": ("kb_fuel",),
    "brand": ("brand",),
}
_EXPLAIN_COL_GROUP = {c: g for g, cols in EXPLAIN_GROUPS.items() for c in cols}
_EMBED_COL_RE = re.compile(r"(?:model|series)_\d+")
# Log values ship at 6 decimals: base + up to ~12 rounded groups stays within ~7e-6 of the raw
# model output, well inside the 1e-4 additivity guard.
EXPLAIN_DECIMALS = 6
EXPLAIN_ADDITIVITY_TOL = 1e-4


def _assert_bundle_matches_schema(bundle) -> None:
    """Fail loudly if a bundle wants inputs the request schema no longer carries.

    Only the CAT/NUM columns are checked — those are read straight off the request
    (`inp.get(col)`), so a name the schema dropped silently becomes 0.0 / None. TEXT and
    the derived model_*/series_* SVD dimensions are built server-side and aren't affected.
    """
    from app.models.schemas import PricePredictInput

    fields = set(PricePredictInput.model_fields)
    wanted = set(bundle.get("CAT", [])) | set(bundle.get("NUM", []))
    missing = sorted(wanted - fields)
    if missing:
        raise RuntimeError(
            "Serving bundle expects request fields that PricePredictInput no longer has: "
            f"{missing}. This bundle predates the panel-level damage schema; serving it "
            "would default those inputs and return confident wrong prices. Point "
            "SERVING_MODEL_KEY at a current bundle, or restore the fields to the schema."
        )


def _load_pickle():
    """Combined pickle bundle: { model, tfidf, cat_maps, feat_cols, CAT, NUM, TEXT }.

    This is the rollback path (clear SERVING_MODEL_TXT_KEY/SERVING_ENCODERS_KEY). It is
    guarded because an OLD bundle expects the retired count_painted/count_changed/
    count_local_painted numerics: those no longer exist on PricePredictInput, so every
    one would resolve to 0.0 and the model would price a repaired car as undamaged —
    HTTP 200, no error, wrong number. A rollback that can't be exercised safely has to
    refuse to load rather than answer confidently.
    """
    path = download_to_tempfile(settings.SERVING_MODEL_KEY, suffix=".pkl")
    try:
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        _assert_bundle_matches_schema(bundle)
        return bundle
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _load_native():
    """Version-resilient: native LightGBM booster (.txt) + encoders pickle → same bundle
    shape as the combined pickle (`encoders.pkl` holds everything except the model)."""
    import lightgbm as lgb
    txt = download_to_tempfile(settings.SERVING_MODEL_TXT_KEY, suffix=".txt")
    enc = download_to_tempfile(settings.SERVING_ENCODERS_KEY, suffix=".pkl")
    try:
        booster = lgb.Booster(model_file=txt)
        with open(enc, "rb") as f:
            encoders = pickle.load(f)
        # feat_cols order is preserved when assembling X → the Booster predicts positionally.
        return {"model": booster, **encoders}
    finally:
        for p in (txt, enc):
            try:
                os.unlink(p)
            except OSError:
                pass


def _load_local_native():
    """Load native LightGBM booster (.txt) + encoders pickle from local disk paths."""
    import lightgbm as lgb
    booster = lgb.Booster(model_file=settings.SERVING_MODEL_TXT_PATH)
    with open(settings.SERVING_ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    return {"model": booster, **encoders}


def _prepare_bundle(bundle: dict) -> dict:
    """Compile bundled LightGBM text model string(s) and case-insensitive lookups once on load."""
    scale_mdl = bundle.get("CONFORMAL_SCALE_MODEL")
    if isinstance(scale_mdl, str):
        import lightgbm as lgb
        bundle["_scale_booster"] = lgb.Booster(model_str=scale_mdl)
    elif hasattr(scale_mdl, "predict"):
        bundle["_scale_booster"] = scale_mdl

    comp_counts = bundle.get("COMPARABLE_COUNTS") or {}
    if comp_counts and "_comp_counts_lower" not in bundle:
        lower_map: dict[tuple[str, int], int] = {}
        for k, cnt in comp_counts.items():
            if isinstance(k, tuple) and len(k) == 2:
                lk = (str(k[0]).strip().lower(), int(k[1]))
                lower_map[lk] = lower_map.get(lk, 0) + int(cnt)
        bundle["_comp_counts_lower"] = lower_map
    return bundle


def load_model(force: bool = False):
    """Load the serving bundle into memory (local disk paths or S3 once). Thread-safe.
    Prefers SERVING_MODEL_TXT_PATH + SERVING_ENCODERS_PATH when both are configured;
    otherwise prefers the S3 native (.txt + encoders.pkl) pair; else combined pickle."""
    global _BUNDLE
    if _BUNDLE is not None and not force:
        return _BUNDLE
    with _LOCK:
        if _BUNDLE is not None and not force:
            return _BUNDLE
        use_local = bool(settings.SERVING_MODEL_TXT_PATH and settings.SERVING_ENCODERS_PATH)
        use_native = bool(settings.SERVING_MODEL_TXT_KEY and settings.SERVING_ENCODERS_KEY)
        if use_local:
            bundle = _load_local_native()
        elif use_native:
            bundle = _load_native()
        else:
            bundle = _load_pickle()
        _assert_bundle_has_interval(bundle)
        _prepare_bundle(bundle)
        _BUNDLE = bundle
    return _BUNDLE


def _assert_bundle_has_interval(bundle) -> None:
    """Ensure the bundle carries either the adaptive scale conformal fields or CONFORMAL_Q."""
    has_scale = bool(
        bundle.get("CONFORMAL_SCALE_MODEL")
        and isinstance(bundle.get("CONFORMAL_K"), (int, float))
        and bundle.get("CONFORMAL_SCALE_COLS")
    )
    q = bundle.get("CONFORMAL_Q")
    if not has_scale and (not isinstance(q, (int, float)) or not 0 < q < 1):
        raise RuntimeError(
            f"Serving bundle has no usable conformal interval fields (CONFORMAL_Q={q!r}). "
            "Point SERVING_ENCODERS_KEY at an encoders.pkl written by 07_final_model."
        )


def unload_model():
    global _BUNDLE
    _BUNDLE = None


def _embed(bundle, col: str, text: str) -> np.ndarray:
    e = bundle["tfidf"][col]
    x = e["vec"].transform([text or ""])
    x = e["svd"].transform(x)
    return np.asarray(x)[0]


def _explain_group(col: str) -> str:
    """Explanation group of one feat_cols column ("other" when none fits)."""
    group = _EXPLAIN_COL_GROUP.get(col)
    if group is not None:
        return group
    if col in ("model", "series") or _EMBED_COL_RE.fullmatch(col):
        return "model_series"
    return "other"


def _round_log(v: float) -> float:
    # `+ 0.0` turns a rounded -0.0 into 0.0, so a zero contribution never ships as "-0.0".
    return round(float(v), EXPLAIN_DECIMALS) + 0.0


def _compute_explanation(model, X, feat_cols, to_price) -> Optional[dict]:
    """Exact TreeSHAP for this one prediction, summed into EXPLAIN_GROUPS. Never raises.

    LightGBM computes it natively, so there is no `shap` dependency: predict(X,
    pred_contrib=True) gives one row of len(feat_cols) + 1 values in log1p(price) space, the
    per-column contributions in feat_cols order followed by the expected value (base_log). The
    native Booster (local / S3 native bundle) and the LGBMRegressor wrapper (combined-pickle
    rollback) both take the flag. Anything else raises here (a fallback model type) or fails
    the additivity guard (an objective whose output isn't the raw score), and returns None.

    X has to be the very frame the price came from (same columns, dtypes and label-encoded
    categoricals), otherwise the contributions explain some other prediction.

    Returns None instead of an explanation that doesn't add up: base_log + Σ group log_contrib
    must reproduce the raw, unclipped model output within EXPLAIN_ADDITIVITY_TOL. The
    explanation is an extra, so failing it must never fail the prediction.
    """
    try:
        n = len(feat_cols)
        contrib = np.asarray(model.predict(X, pred_contrib=True), dtype=float)
        if contrib.shape != (1, n + 1):
            raise ValueError(f"pred_contrib shape {contrib.shape}, expected (1, {n + 1})")
        row = contrib[0]
        if not np.isfinite(row).all():
            raise ValueError("non-finite contribution")
        base_log = float(row[n])

        sums: dict[str, float] = {}
        for col, v in zip(feat_cols, row[:n]):
            key = _explain_group(col)
            sums[key] = sums.get(key, 0.0) + float(v)
        groups = []
        for key, total in sums.items():
            log_contrib = _round_log(total)
            # From the rounded value, so the payload reproduces its own pct_effect exactly.
            pct = round(float(np.expm1(log_contrib)) * 100.0, 1) + 0.0
            groups.append({"key": key, "log_contrib": log_contrib, "pct_effect": pct})
        groups.sort(key=lambda g: abs(g["log_contrib"]), reverse=True)

        base_r = _round_log(base_log)
        pred_raw = float(model.predict(X)[0])
        gap = abs(base_r + sum(g["log_contrib"] for g in groups) - pred_raw)
        if not gap < EXPLAIN_ADDITIVITY_TOL:  # `not <` also catches NaN
            logger.warning(
                "Explanation omitted: base + contributions misses the model output by %.3g "
                "(tolerance %g).", gap, EXPLAIN_ADDITIVITY_TOL,
            )
            return None
        return {
            "method": "exact_treeshap",
            "base_price": to_price(base_log),
            "base_log": base_r,
            "pred_log": _round_log(base_log + float(row[:n].sum())),
            "groups": groups,
        }
    except Exception as e:
        logger.warning("Explanation omitted (%s: %s).", type(e).__name__, e)
        return None


def predict_price(inp: dict) -> dict:
    """inp: dict with CAT_FIELDS + NUM_FIELDS + 'model' + 'series'. Returns price + 90% interval,
    plus an optional exact TreeSHAP `explanation` (see _compute_explanation)."""
    b = load_model()
    cm, feat = b["cat_maps"], b["feat_cols"]
    derived_segment = resolve_segment(inp.get("series"), inp.get("model"))
    row: dict = {}
    for c in b["CAT"]:
        m = cm[c]
        raw_v = derived_segment if (c == "segment" and derived_segment is not None) else inp.get(c)
        v = str(raw_v).strip() if raw_v is not None else ""
        if not v:
            v = "missing"
        key = v.lower() if c == "brand" else v
        row[c] = m.get(key, -1)  # unseen category → -1
    for c in b["NUM"]:
        try:
            row[c] = float(inp.get(c) if inp.get(c) not in (None, "") else 0)
        except (TypeError, ValueError):
            row[c] = 0.0
    me = _embed(b, "model", str(inp.get("model") or ""))
    se = _embed(b, "series", str(inp.get("series") or ""))
    for i in range(len(me)):
        row[f"model_{i}"] = float(me[i])
    for i in range(len(se)):
        row[f"series_{i}"] = float(se[i])

    # Keep the named DataFrame the model was trained with — identical output to the
    # original serving code (verified). Import pandas lazily: LightGBM already pulls it
    # in, so this adds no startup RAM while keeping the serving module import cheap.
    import pandas as pd
    X = pd.DataFrame([[row[c] for c in feat]], columns=feat)
    raw = float(np.clip(b["model"].predict(X)[0], 0.0, PRICE_CAP_LOG))

    # Support vehicle-adaptive scale interval + "N out of 10" confidence when bundled;
    # fall back cleanly to single CONFORMAL_Q for existing bundles.
    scale_booster = b.get("_scale_booster")
    if scale_booster is None and isinstance(b.get("CONFORMAL_SCALE_MODEL"), str):
        _prepare_bundle(b)
        scale_booster = b.get("_scale_booster")
    scale_k = b.get("CONFORMAL_K")
    scale_cols_spec = b.get("CONFORMAL_SCALE_COLS")
    confidence = None
    if scale_booster is not None and isinstance(scale_k, (int, float)) and scale_cols_spec:
        scale_cols = (
            scale_cols_spec["columns"]
            if isinstance(scale_cols_spec, dict)
            else list(scale_cols_spec)
        )
        comp_counts = b.get("COMPARABLE_COUNTS") or {}
        comp_lower = b.get("_comp_counts_lower")
        if comp_lower is None and comp_counts:
            _prepare_bundle(b)
            comp_lower = b.get("_comp_counts_lower") or {}
        car_model = str(inp.get("model") or "").strip()
        car_age = int(round(float(row.get("vehicle_age", 0))))
        n_comp = int(
            comp_counts.get(
                (car_model, car_age),
                (comp_lower or {}).get((car_model.lower(), car_age), 0),
            )
        )
        s_row = {**row, "log_pred": raw, "comparables": float(n_comp)}
        X_s = pd.DataFrame([[s_row[c] for c in scale_cols]], columns=scale_cols)
        s_floor = float(b.get("CONFORMAL_S_FLOOR", 0.02))
        s_val = max(float(scale_booster.predict(X_s)[0]), s_floor)
        q = float(scale_k) * s_val
        scores = b.get("CONFORMAL_SCORES")
        within = float(b.get("CONFIDENCE_WITHIN", 0.10))
        if scores is not None and len(scores) > 0:
            scores_arr = np.asarray(scores, dtype=float)
            p_hit = float(
                np.searchsorted(scores_arr, np.log1p(within) / s_val, side="right")
                / len(scores_arr)
            )
            confidence = {
                "within_percent": int(round(within * 100)),
                "probability_percent": round(100.0 * p_hit, 1),
                "shown": min(int(np.floor(10.0 * p_hit)), 9),
                "comparables": n_comp,
                "interval_kind": "scale",
            }
    else:
        q = float(b["CONFORMAL_Q"])

    def to_price(log_v: float) -> int:
        return int(round(float(np.expm1(np.clip(log_v, 0.0, PRICE_CAP_LOG)))))

    price = to_price(raw)
    out = {
        "price": price,
        "price_range": {
            "min": to_price(raw - q),
            "max": to_price(raw + q),
            "coverage_percent": COVERAGE_PCT,
            "lower_percent": round(float(np.expm1(-q)) * 100, 1),
            "upper_percent": round(float(np.expm1(q)) * 100, 1),
        },
        "model": "LightGBM · TF-IDF+SVD",
        "currency": "TL",
    }
    if confidence is not None:
        out["confidence"] = confidence
    # Same X as the price above → the contributions explain exactly this prediction.
    explanation = _compute_explanation(b["model"], X, feat, to_price)
    if explanation is not None:
        out["explanation"] = explanation
    return out
