"""Entrypoint and shared navigation for the Streamlit dashboard."""

import pandas as pd
import streamlit as st

import manual_prediction
import weather_prediction
from config import MODEL_LABELS, RECOMMENDED_MODEL, ROOT, TIMEZONE

_navigation_controls = st.components.v2.component(
    "navigation_drawer_controls", js=(ROOT / "assets" / "navigation.js").read_text(encoding="utf-8"),
)


def show_model_selector(update_automatic: bool) -> None:
    models = list(MODEL_LABELS)
    previous = st.session_state.get("selected_prediction_model", RECOMMENDED_MODEL)
    with st.container(key="prediction-model-control"):
        selected = st.selectbox(
            "Prediction model", models, index=models.index(previous), key="prediction-model-picker",
            format_func=lambda name: f"{MODEL_LABELS[name]} (Recommended)" if name == RECOMMENDED_MODEL else MODEL_LABELS[name],
        )
    st.session_state.selected_prediction_model = selected
    if selected == previous:
        return

    manual_prediction.clear_prediction()
    for key in ("current_prediction", "latest_prediction", "comparison_result", "current_request"):
        st.session_state.pop(key, None)
    if update_automatic and "current_weather" in st.session_state:
        location = st.session_state.forecast_location
        weather_prediction.update_current(location, pd.Timestamp.now(tz=TIMEZONE), False, selected)


def about() -> None:
    st.title("About")
    st.write("This university project predicts next-hour rainfall to help people decide where to dry their clothes.")
    left, right = st.columns(2)
    with left:
        st.subheader("How it works")
        st.write("The app turns the selected hour and three preceding hours into the same inputs used by the training notebook. "
                 "The selected model estimates the chance of more than 0.1 mm of rain during the next hourly interval. "
                 "A current report of rain or showers takes priority in the laundry recommendation.")
    with right:
        st.subheader("Coverage and limitations")
        st.write("The models were trained on seven Malaysian locations. Historical selections use archived weather, "
                 "and future estimates depend on the weather forecast. Open-Meteo reports grid-level conditions. "
                 "The notebook did not verify probability calibration.")
    st.caption("Weather data from [Open-Meteo](https://open-meteo.com/en/docs). All times are Malaysia Time (MYT).")


def app() -> None:
    st.set_page_config(page_title="Smart Laundry", page_icon="☀️", layout="wide", initial_sidebar_state="collapsed")
    st.html(ROOT / "assets" / "dashboard.css")
    automatic = st.Page(weather_prediction.main, title="Weather Prediction", icon=":material/rainy:", default=True)
    manual = st.Page(manual_prediction.main, title="Manual Prediction", url_path="manual-prediction", visibility="hidden")
    page = st.navigation([
        automatic,
        manual,
        st.Page("prediction_comparison.py", title="Prediction Comparison", icon=":material/compare:", url_path="prediction-comparison"),
        st.Page("model_performance.py", title="Model Performance", icon=":material/analytics:", url_path="model-performance"),
        st.Page("weather_trends.py", title="Weather Trends", icon=":material/show_chart:", url_path="weather-trends"),
        st.Page(about, title="About", icon=":material/info:", url_path="about"),
    ], position="sidebar")
    _navigation_controls(key="navigation-drawer-controls")
    if page in (automatic, manual):
        st.html('<div class="smart-laundry-brand"><h1>Smart Laundry</h1>'
                '<p>Rainfall Prediction-Based Smart Clothes Drying System</p></div>')
        show_model_selector(update_automatic=page == manual)
        with st.container(key="prediction-modes", horizontal=True, gap="small"):
            st.page_link(automatic, label="Automatic Prediction", icon=":material/cloud:")
            st.page_link(manual, label="Manual Prediction", icon=":material/edit_note:")
    page.run()


if __name__ == "__main__":
    app()
