from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from app.models.schemas import PricePredictInput
from app.services import lgb_service
from app.services.bi_service import get_bi_meta, get_bi_agg

router = APIRouter()


# ─── Prediction ──────────────────────────────────────────────────────

@router.post(
    "/api/predict",
    tags=["Prediction"],
    summary="Predict car price (best model)",
    description=(
        "Predict a used-car price with the best model (LightGBM · TF-IDF+SVD). The model "
        "+ preprocessing are downloaded from S3 on startup and held in memory. Returns a "
        "point estimate + a 90% conformal interval (the bundle's CONFORMAL_Q, ± q in log "
        "space ≈ −13% / +15%). Categoricals use the training vocabulary (Turkish); "
        "model + series are free text (TF-IDF+SVD embedded server-side). Usually also "
        "returns `explanation`: this prediction's exact TreeSHAP breakdown in log1p(price) "
        "space (base_price, base_log, pred_log, and feature groups sorted by "
        "|log_contrib| with their pct_effect). The key is omitted when it can't be computed."
    ),
    responses={500: {"description": "Prediction error (model unavailable or bad input)"}},
)
def api_predict(input_data: PricePredictInput):
    """Single-model price prediction from the in-memory LightGBM bundle.

    The response may carry an optional `explanation` (exact TreeSHAP from LightGBM's
    pred_contrib, grouped by feature family). No response_model is declared, so the dict
    from predict_price goes out as-is; a failed explanation drops only that key, never the
    prediction.
    """
    try:
        return lgb_service.predict_price(input_data.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Serving model unavailable: {e}")
    except Exception:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Prediction failed.")


# ─── Dashboard & Analytics ───────────────────────────────────────────


@router.get(
    "/api/bi/meta",
    tags=["Dashboard & Analytics"],
    summary="BI dashboard metadata + label dictionaries",
    description=(
        "Static metadata for the client dashboard: meta (counts, brands, fuels, segments, "
        "snapshots, tramer) + the label dictionaries (series/city/district/model/body) used "
        "for the filter dropdowns and chart labels. Fetched once. Derived from cars.duckdb "
        "server-side — the ~30K raw rows never leave the backend."
    ),
)
def api_get_bi_meta():
    """Metadata + dicts for the backend-fed BI dashboard."""
    try:
        return get_bi_meta()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get(
    "/api/bi/agg",
    tags=["Dashboard & Analytics"],
    summary="BI dashboard aggregation for the current filter selection",
    description=(
        "Server-side aggregation for the rich BI dashboard (KPIs, segment/price/fuel/damage/"
        "location charts, Turkey map + districts). Filters, the damage-type toggle, and the "
        "selected province are applied server-side so no row-level data is shipped to the client. "
        "Returns { agg, districts, damage }."
    ),
)
def api_get_bi_agg(
    brand: int = Query(-1, description="Brand index (0 BMW, 1 Audi; -1 = any)"),
    series: int = Query(-1, description="Series dict index (-1 = any)"),
    fuel: int = Query(-1, description="Fuel index (0 Benzin, 1 Dizel, 2 LPG, 3 Hibrit; -1 = any)"),
    seg: int = Query(-1, description="Segment index into B,C,D,E,F,S (-1 = any)"),
    damage: int = Query(-1, description="Damage: -1 any, 0 clean, 1 heavy-damaged"),
    yearMin: Optional[int] = Query(None),
    yearMax: Optional[int] = Query(None),
    priceMin: Optional[int] = Query(None, description="Min price (TL)"),
    priceMax: Optional[int] = Query(None, description="Max price (TL)"),
    kmMin: Optional[int] = Query(None),
    kmMax: Optional[int] = Query(None),
    dmgType: int = Query(-1, description="Damage-type toggle: -1 any, 1 local, 2 painted, 3 changed"),
    province: Optional[str] = Query(None, description="Selected province (city) for the district drilldown"),
):
    """Filtered + aggregated BI payload (parity with the old client-side compute.ts)."""
    filters = {
        "brand": brand, "series": series, "fuel": fuel, "seg": seg, "damage": damage,
        "yearMin": yearMin, "yearMax": yearMax, "priceMin": priceMin, "priceMax": priceMax,
        "kmMin": kmMin, "kmMax": kmMax,
    }
    try:
        return get_bi_agg(filters, dmg_type=dmgType, province=province)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
