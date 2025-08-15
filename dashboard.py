import streamlit as st
import calendar
import numpy as np
import requests
import pandas as pd
import datetime

# ===== Backend URL ====
BACKEND_URL = "http://127.0.0.1:5001/predict"

# --- Category Mapping ---
category_map = {
    "Film & Animation": 1, "Autos & Vehicles": 2, "Music": 10, "Pets & Animals": 15,
    "Sports": 17, "Travel & Events": 19, "Gaming": 20, "People & Blogs": 22, "Comedy": 23,
    "Entertainment": 24, "News & Politics": 25, "Howto & Style": 26, "Education": 27,
    "Science & Technology": 28, "Nonprofits & Activism": 29
}
category_names = list(category_map.keys())
definition_map = {"SD": 0, "HD": 1, "UHD": 2}

# --- Session state init ---
if "submitted" not in st.session_state:
    st.session_state.submitted = False

def reset_form():
    st.session_state.submitted = False

st.markdown("<h1 style='text-align: center;'>YouTube Analytics Dashboard</h1>", unsafe_allow_html=True)

# === Result Screen ===
if st.session_state.submitted:
    input_summary = {
        "Field": [
            "📅 Published Date",
            "🕒 Time",
            "📺 Definition",
            "🎬 Category",
            "👥 Subscribers",
            "👁️ Initial Views",
        ],
        "Value": [
            f"{st.session_state.year}-{st.session_state.month_index:02}-{st.session_state.day:02}",
            f"{st.session_state.hour:02}:{st.session_state.minute:02}",
            st.session_state.definition,
            f"{st.session_state.category_name} (ID: {st.session_state.category_id})",
            st.session_state.subscribers,
            st.session_state.initial_views,
        ],
    }
    df_summary = pd.DataFrame(input_summary).astype(str)
    st.markdown("## Input Summary")
    

    st.table(df_summary)

    # ---------- Predicted Engagement (show growth metrics) ----------
    st.markdown("## Predicted Engagement")
    preds = st.session_state.get("predictions", [])

    def coerce_numeric_list(values):
        nums = []
        for v in values:
            try:
                nums.append(float(v))
            except Exception:
                return None
        return nums

    if isinstance(preds, list) and preds:
        nums = coerce_numeric_list(preds[0])  # backend returns a flat list
        if nums is not None and len(nums) >= 4:
            # first = x1 - x0 (Like growth), second = x3 - x2 (View growth)
            like_growth = nums[1] - nums[0]
            view_growth = nums[3] - nums[2]

            labels = ["👍 Like Growth", "👁️ View Growth"]
            formatted = [f"{like_growth:,.0f}", f"{view_growth:,.0f}"]
            st.table(pd.DataFrame({"Metric": labels, "Predicted Value": formatted}).astype(str))
        else:
            # Non-numeric or incomplete: render raw response in a table
            st.table(pd.DataFrame([{"Response": str(preds)}]))
    else:
        st.error("❌ Prediction failed. Please check the input or server.")

    if st.button("Predict Another", use_container_width=True):
        reset_form()
        st.rerun()

# === Input Form ===
else:
    # --- Date Fields ---
    col1, col2, col3 = st.columns(3)
    with col1:
        year_default = st.session_state.get("year", datetime.datetime.now().year)
        year_options = list(range(2024, 2027))
        year_safe = year_default if 2024 <= year_default <= 2026 else 2025
        year = st.selectbox("Year", year_options, index=year_options.index(year_safe))
    with col2:
        month_names = list(calendar.month_name)[1:]
        default_month = st.session_state.get("month_index", datetime.datetime.now().month)
        month = st.selectbox("Month", month_names, index=min(max(default_month, 1), 12) - 1)
        month_index = month_names.index(month) + 1
    with col3:
        max_day = calendar.monthrange(year, month_index)[1]
        default_day = min(st.session_state.get("day", datetime.datetime.now().day), max_day)
        day = st.selectbox("Day", list(range(1, max_day + 1)), index=default_day - 1)

    # --- Time Fields ---
    col4, col5 = st.columns(2)
    with col4:
        hour = st.selectbox("Hour (0-23)", list(range(0, 24)),
                            index=min(st.session_state.get("hour", datetime.datetime.now().hour), 23))
    with col5:
        minute = st.selectbox("Minute (0-59)", list(range(0, 60)),
                              index=min(st.session_state.get("minute", datetime.datetime.now().minute), 59))

    # --- Definition & Category ---
    col6, col7 = st.columns(2)
    with col6:
        definition = st.selectbox("Definition", ["SD", "HD", "UHD"],
                                  index=["SD", "HD", "UHD"].index(st.session_state.get("definition", "HD")))
    with col7:
        category_name = st.selectbox("Category", category_names,
                                     index=category_names.index(st.session_state.get("category_name", "Music")))
        category_id = category_map[category_name]

    # --- Subscribers & Initial Views ---
    col8, col9 = st.columns(2)
    with col8:
        subscribers = st.number_input("Current Subscribers", min_value=0,
                                      value=st.session_state.get("subscribers", 1000), step=100)
    with col9:
        initial_views = st.number_input("Initial Views", min_value=0,
                                        value=st.session_state.get("initial_views", 100), step=10)

    # --- Submit ---
    if st.button("Predict", use_container_width=True):
        # Persist selections
        st.session_state.update(dict(
            submitted=True, year=year, month_index=month_index, day=day,
            hour=hour, minute=minute, definition=definition,
            category_name=category_name, category_id=category_id,
            subscribers=subscribers, initial_views=initial_views
        ))

        # Compute weekday (Mon=0..Sun=6)
        day_of_week = datetime.date(year, month_index, day).weekday()

        # Prepare features aligning with backend indices:
        # 0:category_id, 1:definition, 2:initial_views, 3:year, 4:month, 5:day_of_week,
        # 6..10: placeholders, 11:subscribers, 12..13: placeholders,
        # 14:logged_initial, 15:logged_final, 16:published_hour, 17:published_minute, 18:country_encoded
        logged_initial = float(np.log1p(initial_views))
        logged_final = logged_initial  # same if unknown

        feature_vector = [
            category_id,                           # 0
            definition_map[definition],            # 1
            float(initial_views),                  # 2
            int(year),                             # 3
            int(month_index),                      # 4
            int(day_of_week),                      # 5
            0.0, 0.0, 0.0, 0.0, 0.0,              # 6..10 placeholders
            float(subscribers),                    # 11
            0.0, 0.0,                              # 12..13 placeholders
            logged_initial,                        # 14 (logged_initial)
            logged_final,                          # 15 (logged_final)
            int(hour),                             # 16 (published_hour)
            int(minute),                           # 17 (published_minute)
            62                                     # 18 (country_encoded)
        ]

        # Call API
        try:
            with st.spinner("Contacting prediction API..."):
                res = requests.post(BACKEND_URL, json={"features": feature_vector}, timeout=15)
            if res.status_code != 200:
                st.session_state.predictions = [f"API Error {res.status_code}: {res.text}"]
            else:
                payload = res.json()
                if payload.get("status") == "success":
                    st.session_state.predictions = payload.get("predictions", [])
                else:
                    st.session_state.predictions = [f"API Error: {payload.get('message')}"]
        except Exception as e:
            st.session_state.predictions = [f"API Error: {e}"]

        st.rerun()

# --- Footer ---
st.markdown("---")
st.markdown(
    "<div style='text-align: center; font-size: 14px; color: gray;'>© 2025 YouTube Analytics Dashboard</div>",
    unsafe_allow_html=True
)
