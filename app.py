"""Streamlit dashboard for the Smart Clothes Drying System."""

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import LOCATIONS, MODEL_FILES, TIMEZONE, TREND_HOURS
from laundry_animation import show_recommendation
from prediction import ModelError, RainPrediction, load_comparison_models, load_model, predict_rain
from preprocessing import CLOUD, HUMIDITY, RAIN, TEMPERATURE, FeatureError, current_features
from weather_api import WeatherError, fetch_weather

st.set_page_config(
    page_title="Smart Clothes Drying System", page_icon="☀️",
    layout="wide", initial_sidebar_state="collapsed",
)

st.html("""
<style>
.block-container { max-width: 1160px; padding-top: 2.8rem; padding-bottom: 2.5rem; }
.page-intro { display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem; }
.page-icon { display: grid; place-items: center; flex: 0 0 3.4rem; height: 3.4rem;
  border: 1px solid #c9e4fc; border-radius: 16px; background: #e3f2ff; font-size: 1.6rem; }
.page-intro h1 { padding: 0; margin: 0; font-size: clamp(1.6rem, 4vw, 2.45rem); letter-spacing: -.04em; }
.page-intro p { margin: .25rem 0 0; color: #46637b; }
.st-key-current-weather {
  background: linear-gradient(145deg, #e8f5ff, #f7fbff 65%); border-color: #cddff0; border-radius: 20px; }
.st-key-rain-prediction {
  background: #fff; border-color: #d5e3ef; border-radius: 20px; }
.section-title { margin: 0; font-size: 1.25rem; font-weight: 680; letter-spacing: -.02em; }
.weather-summary { display: flex; align-items: center; gap: .75rem; margin-top: .35rem; }
.weather-symbol { font-size: 2.1rem; line-height: 1; }
.weather-place { font-weight: 700; font-size: 1.45rem; letter-spacing: -.025em; }
.weather-time { font-size: .86rem; color: #48667d; }
.weather-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .5rem; }
.weather-tile { padding: .57rem .62rem; background: #ffffffde; border: 1px solid #d9e8f5;
  border-radius: 12px; min-width: 0; }
.weather-label { color: #46637b; font-size: .77rem; }
.weather-reading { white-space: nowrap; font-size: 1.08rem; font-weight: 700; margin-top: .12rem; }
.risk-value { font-size: 3.15rem; font-weight: 750; line-height: 1.05; letter-spacing: -.055em; }
.risk-value.high { color: #8a4309; }
.comparison-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 215px), 1fr)); gap: .8rem; }
.comparison-card { display: flex; flex-direction: column; gap: .36rem; background: #fff; border: 1px solid #d5e3ef;
  border-radius: 16px; padding: 1rem; }
.comparison-card.selected { background: #edf8ff; border-color: #73abc8; }
.comparison-card h3 { font-size: 1.07rem; margin: 0; padding: 0; }
.comparison-card p { font-size: .87rem; margin: 0; color: #425d72; }
.comparison-score { font-size: 1.55rem; font-weight: 720; }
.comparison-card progress { width: 100%; height: .65rem; accent-color: #2177b9; }
.selected-tag { color: #125a87; background: #d8eefb; padding: .18rem .55rem; border-radius: 99px;
  font-size: .77rem; font-weight: 650; width: fit-content; }
[data-testid="stCaptionContainer"] p { color: #526b82; }
[data-testid="stPlotlyChart"] { border: 1px solid #dce8f2; background: #fff; border-radius: 15px; overflow: hidden; }
@media (max-width: 640px) {
  .block-container { padding-top: 3.65rem; }
  .weather-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .page-icon { flex-basis: 2.7rem; height: 2.7rem; border-radius: 11px; }
}
</style>
<div class="page-intro">
  <div class="page-icon" aria-hidden="true">☀️</div>
  <div><h1>Smart Clothes Drying System</h1>
  <p>Local weather and next-hour rain risk for outdoor laundry.</p></div>
</div>
""")


def weather_icon(weather) -> str:
    if weather.reports_rain:
        return "🌧️"
    cloud = weather.current.get("cloud_cover")
    if cloud is None:
        return "🌡️"
    if cloud >= 75:
        return "☁️"
    if weather.current.get("is_day") == 0:
        return "🌙"
    return "⛅" if cloud >= 30 else "☀️"


def reading(value: float | None, unit: str, decimals: int = 0) -> str:
    return f"{value:.{decimals}f}{unit}" if value is not None else "—"


def show_current_weather(weather, location_name: str) -> None:
    current = weather.current
    rainfall_label = "Rainfall"
    if weather.current_interval_minutes:
        rainfall_label += f" · {weather.current_interval_minutes} min"

    # No missing reading is shown as zero, especially current rainfall.
    metrics = [
        ("Temperature", reading(current.get("temperature_2m"), " °C", 1)),
        ("Relative humidity", reading(current.get("relative_humidity_2m"), "%")),
        ("Wind speed", reading(current.get("wind_speed_10m"), " km/h", 1)),
        ("Cloud cover", reading(current.get("cloud_cover"), "%")),
        (rainfall_label, reading(weather.current_rain, " mm", 2)),
        ("Surface pressure", reading(current.get("surface_pressure"), " hPa", 1)),
    ]
    when = (weather.current_at.strftime("%d %b %Y · %H:%M MYT")
            if weather.current_at is not None else "Current readings unavailable")
    tiles = "".join(
        f'<div class="weather-tile"><div class="weather-label">{escape(label)}</div>'
        f'<div class="weather-reading">{escape(value)}</div></div>'
        for label, value in metrics
    )
    with st.container(border=True, key="current-weather"):
        st.html(
            '<h2 class="section-title">Current conditions</h2>'
            f'<div class="weather-summary"><span class="weather-symbol" aria-hidden="true">{weather_icon(weather)}</span>'
            f'<div><div class="weather-place">{escape(location_name)}</div>'
            f'<div class="weather-time">{escape(when)}</div></div></div>'
        )
        st.html(f'<div class="weather-grid">{tiles}</div>')
        st.caption(f"Weather last fetched at {weather.fetched_at:%H:%M MYT}")


def show_prediction(risk: RainPrediction, row: pd.DataFrame) -> None:
    with st.container(border=True, key="rain-prediction"):
        st.html('<h2 class="section-title">Next-hour rainfall risk</h2><span class="selected-tag">Selected Model</span>')
        css_class = "risk-value high" if risk.high_risk else "risk-value"
        st.html(f'<div class="{css_class}">{risk.probability:.1%}</div>')
        st.progress(risk.probability, text="Estimated probability of next-hour rain")
        start = row.index[0]
        end = start + pd.Timedelta(hours=1)
        period = f"{start:%H:%M}–{end:%H:%M}" if start.date() == end.date() else f"{start:%d %b %H:%M}–{end:%d %b %H:%M}"
        st.caption(f"{period} MYT · {risk.model_name} · {prediction_class(risk)} · threshold {risk.threshold:.2%}")
        if row.isna().any(axis=None):
            st.caption("Some weather inputs are missing. The trained pipeline used its saved median values.")


def prediction_class(risk: RainPrediction) -> str:
    return "Rain" if risk.high_risk else "No Rain"


def laundry_advice(risk: RainPrediction) -> str:
    return "Bring your clothes indoors." if risk.high_risk else "Consider drying clothes outdoors."


def show_comparison(predictions: dict[str, RainPrediction], selected: str | None, issues: dict[str, str]) -> None:
    st.subheader("Model predictions")
    if len({prediction.high_risk for prediction in predictions.values()}) > 1:
        st.warning("The models have produced different predictions. The selected model guides the main forecast recommendation.")

    cards, rows = [], []
    for name in MODEL_FILES:
        risk = predictions.get(name)
        badge = '<span class="selected-tag">Selected Model</span>' if name == selected else ""
        css = "comparison-card selected" if name == selected else "comparison-card"
        if risk is None:
            detail = issues.get(name, "Prediction unavailable.")
            card = f'<p>{escape(detail)}</p>'
            rows.append({"Model": name, "Rainfall risk": None, "Predicted class": "Unavailable",
                         "Threshold": None, "Laundry recommendation": "—"})
        else:
            label, advice = prediction_class(risk), laundry_advice(risk)
            card = (f'<div class="comparison-score">{risk.probability:.1%}</div>'
                    f'<progress value="{risk.probability}" max="1" aria-label="{escape(name)} rainfall risk"></progress>'
                    f'<p><strong>{label}</strong> · Threshold {risk.threshold:.2%}</p><p>{advice}</p>')
            rows.append({"Model": f"{name} (Selected Model)" if name == selected else name,
                         "Rainfall risk": risk.probability * 100, "Predicted class": label,
                         "Threshold": risk.threshold * 100, "Laundry recommendation": advice})
        cards.append(f'<article class="{css}"><h3>{escape(name)}</h3>{badge}{card}</article>')
    st.html('<div class="comparison-grid">' + "".join(cards) + '</div>')

    st.subheader("Prediction comparison")
    st.dataframe(rows, hide_index=True, column_config={
        name: st.column_config.NumberColumn(format="%.2f%%") for name in ("Rainfall risk", "Threshold")
    })
    if not predictions:
        return

    st.subheader("Estimated rainfall risk by model")
    scored = [predictions[name] for name in MODEL_FILES if name in predictions]
    chart = go.Figure(go.Bar(
        x=[risk.probability * 100 for risk in scored], y=[risk.model_name for risk in scored],
        orientation="h", text=[f"{risk.probability:.1%}" for risk in scored], textposition="outside",
        marker_color=["#2177b9" if risk.model_name == selected else "#80b4d4" for risk in scored],
        cliponaxis=False, hovertemplate="%{y}<br>Rainfall risk %{x:.2f}%<extra></extra>",
    ))
    chart.update_layout(height=260, margin={"l": 12, "r": 55, "t": 16, "b": 34}, paper_bgcolor="#fff",
                        plot_bgcolor="#fff", xaxis={"range": [0, 100], "ticksuffix": "%", "gridcolor": "#e6eef7"},
                        yaxis={"autorange": "reversed", "automargin": True})
    st.plotly_chart(chart, config={"displayModeBar": False})


def plot_trend(hourly: pd.DataFrame, column: str, title: str, unit: str, color: str) -> None:
    x = hourly.index.tz_localize(None)
    hover = f"%{{x|%d %b %H:%M}} MYT<br>%{{y:.2f}} {unit}<extra></extra>"
    if column == RAIN:
        trace = go.Bar(x=x, y=hourly[column], marker_color=color, hovertemplate=hover)
    else:
        trace = go.Scatter(x=x, y=hourly[column], mode="lines", line={"color": color, "width": 2.4},
                           connectgaps=False, hovertemplate=hover)
    chart = go.Figure(trace)
    chart.update_layout(
        title={"text": title, "x": 0.05, "font": {"size": 16, "color": "#173653"}},
        height=215, margin={"l": 48, "r": 18, "t": 48, "b": 30},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        xaxis={"tickformat": "%H:%M", "nticks": 7, "showgrid": False},
        yaxis={"title": unit, "gridcolor": "#e6eef7", "zeroline": False},
        font={"color": "#48667d", "size": 11},
    )
    if column in (CLOUD, HUMIDITY):
        chart.update_yaxes(range=[0, 105])
    elif column == RAIN:
        chart.update_yaxes(rangemode="tozero")
    st.plotly_chart(chart, width="stretch", theme=None, config={"displaylogo": False})


def show_trends(weather) -> None:
    st.subheader("Recent weather")
    st.caption("Last 24 hourly readings in Malaysia time. Hourly rain uses Open-Meteo’s rain series.")
    hours = pd.date_range(end=weather.fetched_at.floor("h"), periods=TREND_HOURS, freq="h")
    recent = weather.hourly.reindex(hours)
    left, right = st.columns(2)
    with left:
        plot_trend(recent, TEMPERATURE, "Temperature", "°C", "#e28942")
        plot_trend(recent, RAIN, "Rainfall", "mm", "#4293d9")
    with right:
        plot_trend(recent, HUMIDITY, "Relative humidity", "%", "#257bb8")
        plot_trend(recent, CLOUD, "Cloud cover", "%", "#627da6")


def show_about(package) -> None:
    with st.expander("About the system"):
        model_name = "Unavailable" if isinstance(package, ModelError) else package["model_name"]
        rain_amount = 0.1 if isinstance(package, ModelError) else float(package["rain_threshold_mm"])
        st.markdown(
            "This university project estimates short-term rainfall risk to help people decide when to dry laundry outdoors. "
            "The notebook compares Logistic Regression, Random Forest, LightGBM and a multilayer perceptron using "
            "chronological cross-validation. It exports the selected pipeline and the threshold chosen on validation data."
        )
        st.write(f"**Selected model** · {model_name}")
        st.write(f"**Prediction horizon** · Rainfall greater than {rain_amount:g} mm in the hour after the latest hourly input.")
        st.write(
            "Open-Meteo supplies grid-level weather estimates. Rain at an individual home can differ, and the live feed may "
            "differ from the historical dataset. The percentage is a model score. The notebook did not verify its probability "
            "calibration. Missing hourly history can make a prediction unavailable."
        )


def score_weather(package, weather, location_id):
    if isinstance(package, ModelError):
        return None, {}, dict.fromkeys(MODEL_FILES, str(package))
    try:
        row = current_features(weather.hourly, location_id, pd.Timestamp.now(tz=TIMEZONE))
        comparisons, issues = load_comparison_models(package)
    except (FeatureError, ModelError) as exc:
        return None, {}, dict.fromkeys(MODEL_FILES, str(exc))

    predictions = {}
    for name, model_package in {package["model_name"]: package, **comparisons}.items():
        try:
            predictions[name] = predict_rain(model_package, row)
        except ModelError as exc:
            issues[name] = str(exc)
    return row, predictions, issues


def main() -> None:
    cache_hour = pd.Timestamp.now(tz=TIMEZONE).floor("h")
    selector, action = st.columns([3, 1], vertical_alignment="bottom")
    with selector:
        location = st.selectbox("Location", LOCATIONS, format_func=lambda item: item.name)
    with action:
        if st.button("Refresh weather", icon=":material/refresh:", width="stretch"):
            fetch_weather.clear(location, cache_hour)

    result_header = st.empty()
    headline = st.empty()
    recommendation = st.container()

    try:
        package = load_model()
    except ModelError as exc:
        package = exc

    try:
        with st.spinner("Analysing weather conditions..."):
            weather = fetch_weather(location, cache_hour)
            row, predictions, issues = score_weather(package, weather, location.id)
    except WeatherError as exc:
        with recommendation:
            show_recommendation("unavailable")
        st.error(str(exc))
        if isinstance(package, ModelError):
            st.warning(str(package))
        st.button("Predict Again", icon=":material/replay:", on_click=refresh_prediction, args=(location,))
        show_about(package)
        return

    selected = None if isinstance(package, ModelError) else package["model_name"]

    result_header.markdown(f"### {location.name}\nPrediction time · {pd.Timestamp.now(tz=TIMEZONE):%d %b %Y, %H:%M:%S} MYT"
                           if predictions else f"### {location.name}")
    risk = predictions.get(selected)
    with headline.container():
        if risk is not None:
            show_prediction(risk, row)
        else:
            message = str(package) if isinstance(package, ModelError) else issues.get(selected)
            st.warning(message or "The selected model prediction is unavailable.")

    if weather.reports_rain:
        scene = "currently_raining"
    elif risk is not None:
        scene = "warning_transition" if risk.high_risk else "outside_safe"
    else:
        scene = "unavailable"
    with recommendation:
        show_recommendation(scene)

    show_comparison(predictions, selected, issues)
    st.button("Predict Again", icon=":material/replay:", on_click=refresh_prediction, args=(location,))

    show_current_weather(weather, location.name)
    show_trends(weather)
    show_about(package)
    st.caption("Weather data from [Open-Meteo](https://open-meteo.com/en/docs). All times are Malaysia Time (MYT).")


def refresh_prediction(location) -> None:
    fetch_weather.clear(location, pd.Timestamp.now(tz=TIMEZONE).floor("h"))


if __name__ == "__main__":
    st.navigation([
        st.Page(main, title="Prediction Result", default=True),
        st.Page("model_performance.py", title="Model Performance", url_path="model-performance"),
    ], position="top").run()
