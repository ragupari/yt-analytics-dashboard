import streamlit as st
import calendar
import numpy as np
import requests
import pandas as pd

# --- Category Mapping ---
category_map = {
    "Film & Animation": 1,
    "Autos & Vehicles": 2,
    "Music": 10,
    "Pets & Animals": 15,
    "Sports": 17,
    "Travel & Events": 19,
    "Gaming": 20,
    "People & Blogs": 22,
    "Comedy": 23,
    "Entertainment": 24,
    "News & Politics": 25,
    "Howto & Style": 26,
    "Education": 27,
    "Science & Technology": 28,
    "Nonprofits & Activism": 29
}
category_names = list(category_map.keys())
definition_map = {"SD": 0, "HD": 1, "UHD": 2}

# --- Session state init ---
if "submitted" not in st.session_state:
    st.session_state.submitted = False

def reset_form():
    st.session_state.submitted = False

# === Result Screen ===
if st.session_state.submitted:
    st.markdown("<h1 style='text-align: center;'>YouTube Analytics Dashboard</h1>", unsafe_allow_html=True)

    input_summary = {
        "Field": [
            "📅 Published Date",
            "🕒 Time",
            "📺 Definition",
            "🎬 Category",
            "👥 Subscribers",
            "👍 Initial Likes",
            "👁️ Initial Views"
        ],
        "Value": [
            f"{st.session_state.year}-{st.session_state.month_index:02}-{st.session_state.day:02}",
            f"{st.session_state.hour:02}:{st.session_state.minute:02}",
            st.session_state.definition,
            f"{st.session_state.category_name} (ID: {st.session_state.category_id})",
            st.session_state.subscribers,
            st.session_state.initial_likes,
            st.session_state.initial_views
        ]
    }

    df_summary = pd.DataFrame(input_summary)
    df_summary["Value"] = df_summary["Value"].astype(str)
    st.markdown("## Input Summary")
    st.table(df_summary)

    st.markdown("## Predicted Engagement")
    try:
        preds = st.session_state.predictions
        prediction_table = {
            "Metric": [
                "👍 Like Count Initial",
                "❤️ Like Count Final",
                "👁️ View Count Initial",
                "👁️ View Count Final"
            ],
            "Predicted Value": [
                f"{preds[0]:,.0f}",
                f"{preds[1]:,.0f}",
                f"{preds[2]:,.0f}",
                f"{preds[3]:,.0f}"
            ]
        }
        df_preds = pd.DataFrame(prediction_table)
        df_preds["Predicted Value"] = df_preds["Predicted Value"].astype(str)
        st.table(df_preds)
    except:
        st.error("❌ Prediction failed. Please check the input or server.")

    if st.button("Predict Another", use_container_width=True):
        reset_form()
        st.rerun()

# === Input Form ===
else:
    st.markdown("<h1 style='text-align: center;'>YouTube Analytics Dashboard</h1>", unsafe_allow_html=True)

    # --- Date Fields ---
    col1, col2, col3 = st.columns(3)
    with col1:
        year = st.selectbox("Year", list(range(2024, 2026)),
                            index=list(range(2024, 2026)).index(st.session_state.get("year", 2024)))
    with col2:
        month_names = list(calendar.month_name)[1:]
        default_month = st.session_state.get("month_index", 1)
        month = st.selectbox("Month", month_names, index=default_month - 1)
        month_index = month_names.index(month) + 1
    with col3:
        default_day = st.session_state.get("day", 1)
        day = st.selectbox("Day", list(range(1, calendar.monthrange(year, month_index)[1] + 1)),
                           index=default_day - 1)

    # --- Time Fields ---
    col4, col5 = st.columns(2)
    with col4:
        hour = st.selectbox("Hour (0-23)", list(range(0, 24)), index=st.session_state.get("hour", 14))
    with col5:
        minute = st.selectbox("Minute (0-59)", list(range(0, 60)), index=st.session_state.get("minute", 30))

    # --- Definition & Category ---
    col6, col7 = st.columns(2)
    with col6:
        definition = st.selectbox("Definition", ["SD", "HD", "UHD"],
                                  index=["SD", "HD", "UHD"].index(st.session_state.get("definition", "HD")))
    with col7:
        category_name = st.selectbox("Category", category_names,
                                     index=category_names.index(st.session_state.get("category_name", "Music")))
        category_id = category_map[category_name]

    # --- Subscribers, Likes, Views ---
    col8, col9, col10 = st.columns(3)
    with col8:
        subscribers = st.number_input("Current Subscribers", min_value=0,
                                      value=st.session_state.get("subscribers", 1000), step=100)
    with col9:
        initial_likes = st.number_input("Current Likes", min_value=0,
                                        value=st.session_state.get("initial_likes", 100), step=10)
    with col10:
        initial_views = st.number_input("Current Views", min_value=0,
                                        value=st.session_state.get("initial_views", 100), step=10)

    # --- Submit ---
    if st.button("Predict", use_container_width=True):
        st.session_state.submitted = True
        st.session_state.year = year
        st.session_state.month_index = month_index
        st.session_state.day = day
        st.session_state.hour = hour
        st.session_state.minute = minute
        st.session_state.definition = definition
        st.session_state.category_name = category_name
        st.session_state.category_id = category_id
        st.session_state.subscribers = subscribers
        st.session_state.initial_likes = initial_likes
        st.session_state.initial_views = initial_views

        feature_vector = [
            category_id,
            definition_map[definition],
            initial_views,
            year,
            month_index,
            day % 7,
            0.0, 0.0, 0.0, 0.0, 0.0,  # Placeholder for backend computation
            subscribers,
            0.0, 0.0,
            hour,
            hour + 1 if hour < 23 else 0,
            hour,
            minute,
            62  # Country code for LK
        ]

        try:
            res = requests.post("http://127.0.0.1:5000/predict", json={"features": feature_vector})
            result = res.json()
            if result["status"] == "success":
                st.session_state.predictions = result["predictions"]
            else:
                st.session_state.predictions = ["Error:", result["message"]]
        except Exception as e:
            st.session_state.predictions = [f"API Error: {e}"]

        st.rerun()

# --- Footer ---
st.markdown("---")
st.markdown(
    "<div style='text-align: center; font-size: 14px; color: gray;'>© 2025 YouTube Analytics Dashboard</div>",
    unsafe_allow_html=True
)
