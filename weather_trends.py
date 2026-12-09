"""Recent Open-Meteo readings, separated from the prediction dashboard."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import LOCATIONS, TIMEZONE, TREND_HOURS
from preprocessing import CLOUD, HUMIDITY, RAIN, TEMPERATURE, WIND
from weather_api import WeatherError, fetch_weather

TRENDS = (
    (TEMPERATURE, "Temperature", "°C", "#d47739"),
    (HUMIDITY, "Relative humidity", "%", "#257bb8"),
    (RAIN, "Rainfall", "mm", "#4293d9"),
    (CLOUD, "Cloud cover", "%", "#627da6"),
    (WIND, "Wind speed", "km/h", "#268780"),
)


def plot_trend(hourly: pd.DataFrame, column: str, title: str, unit: str, color: str) -> None:
    x = hourly.index.tz_localize(None)
    hover = f"%{{x|%d %b %H:%M}} MYT<br>%{{y:.2f}} {unit}<extra></extra>"
    if column == RAIN:
        trace = go.Bar(x=x, y=hourly[column], marker_color=color, hovertemplate=hover)
    else:
        trace = go.Scatter(x=x, y=hourly[column], mode="lines", line={"color": color, "width": 2.4},
                           connectgaps=False, hovertemplate=hover)
    chart = go.Figure(trace)
    chart.update_layout(title={"text": title, "x": .05, "font": {"size": 16}},
                        height=205, margin={"l": 48, "r": 18, "t": 42, "b": 28},
                        paper_bgcolor="#fff", plot_bgcolor="#fff",
                        xaxis={"tickformat": "%H:%M", "nticks": 6, "showgrid": False},
                        yaxis={"title": unit, "gridcolor": "#e6eef7", "zeroline": False})
    if column in (CLOUD, HUMIDITY):
        chart.update_yaxes(range=[0, 105])
    elif column in (RAIN, WIND):
        chart.update_yaxes(rangemode="tozero")
    st.plotly_chart(chart, width="stretch", theme=None, config={"displayModeBar": False})


def main() -> None:
    st.title("Weather Trends")
    prediction = st.session_state.get("current_prediction")
    preferred = prediction.location if prediction else st.session_state.get("forecast_location", LOCATIONS[0])
    selector, controls = st.columns([2, 1], vertical_alignment="bottom")
    with selector:
        location = st.selectbox("Location", LOCATIONS, index=LOCATIONS.index(preferred),
                                format_func=lambda item: item.name, key="trends-location")
    with controls:
        refresh = st.button("Load Weather Trends", width="stretch")

    cached = st.session_state.get("trend_weather")
    options = []
    if cached and cached[0] == location:
        options.append((cached[1], "Recent weather · Open-Meteo"))
    if prediction and prediction.location == location:
        options.append((prediction.weather, prediction.source))
    weather, source = max(options, key=lambda reading: reading[0].fetched_at) if options else (None, "")
    if refresh:
        try:
            with st.spinner("Loading recent weather…"):
                weather = fetch_weather(location, pd.Timestamp.now(tz=TIMEZONE).floor("h"))
                source = "Recent weather · Open-Meteo"
                st.session_state.trend_weather = (location, weather)
        except WeatherError as exc:
            st.error(str(exc))
    if weather is None:
        st.info("Load recent readings for the selected location.")
        return

    end = weather.hourly.index.max()
    st.caption(f"{location.name} · {TREND_HOURS} hours ending {end:%d %b %Y, %H:%M} MYT · {source}")
    hours = pd.date_range(end=end, periods=TREND_HOURS, freq="h")
    recent = weather.hourly.reindex(hours)
    for start in range(0, len(TRENDS), 2):
        for column, trend in zip(st.columns(2), TRENDS[start:start + 2]):
            with column:
                plot_trend(recent, *trend)
    with st.expander("Hourly readings"):
        readings = recent[[column for column, *_ in TRENDS]].copy()
        readings.index = readings.index.strftime("%d %b, %H:%M")
        st.dataframe(readings.rename_axis("Time (MYT)"), height=250)


if __name__ == "__main__":
    main()
