from __future__ import annotations
from flask import Flask, request, jsonify
from typing import Any, List, Tuple, Union
import os
import pickle
import numpy as np
import pandas as pd

# Optional deps (loaded lazily if available)
_XGB = None
_JOBLIB = None

app = Flask(__name__)

# =========================
# Config
# =========================
CSV_PATH = "data/preprocessed_youtube_data.csv"
MODEL_PATH = "models/xgb_model.pkl"   # change if your model file has a different name
# Supported model formats:
# - scikit/xgboost estimators pickled via pickle or joblib  -> .pkl/.joblib
# - XGBoost native models                                   -> .json/.bin


# =========================
# Load data
# =========================
try:
    df = pd.read_csv(CSV_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load CSV at '{CSV_PATH}': {e}")

required_cols = {"category_id", "avg_view_diff_per_category", "avg_likes_diff_per_category"}
missing = required_cols - set(df.columns)
if missing:
    raise RuntimeError(f"CSV missing required columns: {sorted(missing)}")

# Precompute category-level means for fast lookup
_cat_stats = (
    df.groupby("category_id", as_index=True)
      .agg(
          avg_view_diff=("avg_view_diff_per_category", "mean"),
          avg_likes_diff=("avg_likes_diff_per_category", "mean"),
      )
      .fillna(0.0)
)

GLOBAL_AVG_VIEW_DIFF = float(df["avg_view_diff_per_category"].mean() or 0.0)
GLOBAL_AVG_LIKES_DIFF = float(df["avg_likes_diff_per_category"].mean() or 0.0)


# =========================
# Model loading (robust)
# =========================
def _lazy_imports():
    global _XGB, _JOBLIB
    if _XGB is None:
        try:
            import xgboost as xgb  # type: ignore
            _XGB = xgb
        except Exception:
            _XGB = None
    if _JOBLIB is None:
        try:
            import joblib  # type: ignore
            _JOBLIB = joblib
        except Exception:
            _JOBLIB = None

class ModelWrapper:
    """
    Unifies predict() for:
      - scikit-learn/XGB* estimators with .predict(X)
      - XGBoost Booster with .predict(DMatrix)
    """
    def __init__(self, model: Any, kind: str):
        self.model = model
        self.kind = kind  # "sklearn" or "booster"

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "booster":
            if _XGB is None:
                raise RuntimeError("xgboost is required to use Booster models.")
            dmat = _XGB.DMatrix(X)
            pred = self.model.predict(dmat)
            return np.asarray(pred)
        else:
            pred = self.model.predict(X)
            return np.asarray(pred)

def load_model(path: str) -> ModelWrapper:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    _lazy_imports()
    _, ext = os.path.splitext(path)
    ext = ext.lower()

    # XGBoost native formats
    if ext in {".json", ".bin"}:
        if _XGB is None:
            raise RuntimeError("xgboost is not installed. `pip install xgboost` to load .json/.bin models.")
        booster = _XGB.Booster()
        booster.load_model(path)
        return ModelWrapper(booster, kind="booster")

    # Try pickle first for .pkl; if that fails, try joblib
    if ext == ".pkl":
        # Detect if it's actually a text JSON accidentally named .pkl
        with open(path, "rb") as f:
            head = f.read(8)
        # A valid pickle usually begins with \x80\x04 (protocol 4+) or similar
        is_probably_pickle = len(head) >= 2 and head[0] == 0x80

        if is_probably_pickle:
            try:
                with open(path, "rb") as f:
                    model = pickle.load(f)
                return ModelWrapper(model, kind="sklearn")
            except Exception:
                # Fall through to joblib try
                pass

        if _JOBLIB is None:
            raise RuntimeError(
                "Model file is not a valid pickle. It may be a joblib file. "
                "Install joblib: `pip install joblib`."
            )
        try:
            model = _JOBLIB.load(path)
            return ModelWrapper(model, kind="sklearn")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model '{path}' via pickle or joblib. "
                f"Original error: {e}"
            )

    # Explicit .joblib
    if ext == ".joblib":
        if _JOBLIB is None:
            raise RuntimeError("joblib is not installed. `pip install joblib` to load .joblib models.")
        model = _JOBLIB.load(path)
        return ModelWrapper(model, kind="sklearn")

    raise RuntimeError(f"Unsupported model extension '{ext}'. Use .pkl, .joblib, .json, or .bin")

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model from '{MODEL_PATH}': {e}")

print("✅ Data & model loaded")


# =========================
# Feature engineering
# =========================
def get_category_stats(category_id: Any) -> Tuple[float, float]:
    try:
        row = _cat_stats.loc[category_id]
        avd = float(row["avg_view_diff"])
        ald = float(row["avg_likes_diff"])
        if not np.isfinite(avd):
            avd = GLOBAL_AVG_VIEW_DIFF
        if not np.isfinite(ald):
            ald = GLOBAL_AVG_LIKES_DIFF
        return avd, ald
    except KeyError:
        return GLOBAL_AVG_VIEW_DIFF, GLOBAL_AVG_LIKES_DIFF

def as_float(x: Any, name: str) -> float:
    try:
        val = float(x)
    except Exception:
        raise ValueError(f"Feature '{name}' must be numeric, got: {x!r}")
    if not np.isfinite(val):
        raise ValueError(f"Feature '{name}' must be finite, got: {val}")
    return val

# Expected positions in the inbound "features" array
IDX = {
    "category_id": 0,
    "definition": 1,
    "initial_views": 2,
    "year": 3,
    "month": 4,
    "day_of_week": 5,
    "subscribers": 11,
    "logged_initial": 14,
    "logged_final": 15,
    "published_hour": 16,
    "published_minute": 17,
    "country_encoded": 18,
}
MIN_FEATURES_LEN = max(IDX.values()) + 1  # 19

def build_feature_vector(features: List[Any]) -> List[float]:
    category_id     = as_float(features[IDX["category_id"]], "category_id")
    definition      = as_float(features[IDX["definition"]], "definition")
    initial_views   = as_float(features[IDX["initial_views"]], "initial_views")
    year            = as_float(features[IDX["year"]], "year")
    month           = as_float(features[IDX["month"]], "month")
    day_of_week     = as_float(features[IDX["day_of_week"]], "day_of_week")
    subscribers     = as_float(features[IDX["subscribers"]], "subscribers")
    logged_initial  = as_float(features[IDX["logged_initial"]], "logged_initial")
    logged_final    = as_float(features[IDX["logged_final"]], "logged_final")
    published_hour  = as_float(features[IDX["published_hour"]], "published_hour")
    published_minute= as_float(features[IDX["published_minute"]], "published_minute")
    country_encoded = as_float(features[IDX["country_encoded"]], "country_encoded")

    # Category stats
    avg_view_diff, avg_likes_diff = get_category_stats(category_id)

    # Derived features
    with np.errstate(divide="ignore", invalid="ignore"):
        log_subscribers = np.log1p(max(subscribers, 0.0))

        denom_views = (np.log1p(max(subscribers, 0.0)) + 1.0)
        channel_avg_views = initial_views / denom_views if denom_views != 0 else 0.0

        channel_growth = log_subscribers * channel_avg_views
        channel_virality = log_subscribers ** 2

        relative_views = initial_views / (avg_view_diff + 1.0)
        relative_likes = log_subscribers / (avg_likes_diff + 1.0)

    # Final feature order (keep consistent with training)
    return [
        category_id,
        definition,
        initial_views,
        year,
        month,
        day_of_week,
        avg_view_diff,
        avg_likes_diff,
        channel_avg_views,
        channel_growth,
        channel_virality,
        log_subscribers,
        relative_views,
        relative_likes,
        logged_initial,
        logged_final,
        published_hour,
        published_minute,
        country_encoded,
    ]


# =========================
# Routes
# =========================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if not request.is_json:
            return jsonify({"status": "error", "message": "Content-Type must be application/json"}), 400

        payload = request.get_json(silent=True)
        if not payload or "features" not in payload:
            return jsonify({"status": "error", "message": "Missing 'features' in JSON body"}), 400

        features = payload["features"]
        if not isinstance(features, list):
            return jsonify({"status": "error", "message": "'features' must be a list"}), 400

        if len(features) < MIN_FEATURES_LEN:
            return jsonify({
                "status": "error",
                "message": f"'features' must have at least {MIN_FEATURES_LEN} items (0..{MIN_FEATURES_LEN-1})"
            }), 400
        # Build features & predict
        final_features = build_feature_vector(features)
        X = np.asarray(final_features, dtype=float).reshape(1, -1)
        pred = model.predict(X)

        # Un-log (inverse of log1p) and round to whole numbers
        pred_unlogged = np.expm1(pred)                # exp(x) - 1
        pred_unlogged = np.rint(pred_unlogged).astype(int)  # round & convert to int

        # Return
        return jsonify({
            "status": "success",
            "predictions": pred_unlogged.tolist()
        }), 200




    except ValueError as ve:
        return jsonify({"status": "error", "message": str(ve)}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": f"Inference failed: {str(e)}"}), 500


# =========================
# Entrypoint
# =========================
if __name__ == "__main__":
    # In production use a WSGI server (gunicorn/uvicorn) and set debug=False
    app.run(host="0.0.0.0", port=5001, debug=True)
