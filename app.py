from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd 

app = Flask(__name__)

# === Load CSV data ===
df = pd.read_csv("data/preprocessed_youtube_data.csv")

# === Load Models ===
with open("models/XGB_Blend_Model.pkl", "rb") as f:
    xgb_model = pickle.load(f)

with open("models/LGBM_Blend_Model.pkl", "rb") as f:
    lgbm_model = pickle.load(f)

with open("models/LGBM_Blend_Model.pkl", "rb") as f:
    catboost_model = pickle.load(f)

with open("models/Blending_with_Lasso.pkl", "rb") as f:
    meta_model = pickle.load(f)

print("✅ Models loaded")

# === API Route ===
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        features = data["features"]

        category_id = features[0]
        definition = features[1]
        initial_views = features[2]
        year = features[3]
        month = features[4]
        day_of_week = features[5]
        subscribers = features[11]
        logged_initial = features[14]
        logged_final = features[15]
        published_hour = features[16]
        published_minute = features[17]
        country_encoded = features[18]

        # === Category-based averages ===
        filtered = df[df['category_id'] == category_id]
        avg_view_diff = float(filtered['avg_view_diff_per_category'].mean())
        avg_likes_diff = float(filtered['avg_likes_diff_per_category'].mean())

        # === Derived features ===
        channel_avg_views = initial_views / (np.log1p(subscribers) + 1)
        channel_growth = np.log1p(subscribers) * channel_avg_views
        channel_virality = np.log1p(subscribers) ** 2
        log_subscribers = np.log1p(subscribers)
        relative_views = initial_views / (avg_view_diff + 1)
        relative_likes = log_subscribers / (avg_likes_diff + 1)

        final_features = [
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
            country_encoded
        ]

        input_array = np.array(final_features).reshape(1, -1)

        xgb_pred = xgb_model.predict(input_array)
        lgbm_pred = lgbm_model.predict(input_array)
        catboost_pred = catboost_model.predict(input_array)

        meta_input = np.hstack([xgb_pred, lgbm_pred, catboost_pred])
        final_pred = meta_model.predict(meta_input)

        return jsonify({
            "status": "success",
            "predictions": final_pred[0].tolist()
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# === Run ===
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
