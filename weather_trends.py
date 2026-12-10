"""Recent Open-Meteo readings, separated from the prediction dashboard."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import HOURLY_FIELDS, LOCATIONS, TIMEZONE, TREND_HOURS, WEATHER_CACHE_SECONDS, Location
from preprocessing import CLOUD, HUMIDITY, RAIN, TEMPERATURE, WIND
from weather_api import Weather, WeatherError, fetch_weather_batch

TRENDS = (
    (TEMPERATURE, "Temperature", "°C", "#d47739"),
    (HUMIDITY, "Relative humidity", "%", "#257bb8"),
    (RAIN, "Rainfall", "mm", "#4293d9"),
    (CLOUD, "Cloud cover", "%", "#627da6"),
    (WIND, "Wind speed", "km/h", "#268780"),
)
TREND_COLUMNS = [column for column, *_ in TRENDS]
TREND_FIELDS = {key: field for key, field in HOURLY_FIELDS.items() if field[0] in TREND_COLUMNS}


@st.cache_data(ttl=WEATHER_CACHE_SECONDS, max_entries=1, show_spinner="Loading weather for all seven locations…")
def load_trends() -> dict[Location, Weather | str]:
    hour = pd.Timestamp.now(tz=TIMEZONE).floor("h")
    return fetch_weather_batch(hour, past_hours=TREND_HOURS - 1, hourly_fields=TREND_FIELDS)


def plot_trend(hourly: pd.DataFrame, column: str, title: str, unit: str, color: str, *, key: str) -> None:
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
    st.plotly_chart(chart, width="stretch", theme=None, config={"displayModeBar": False}, key=key)


def show_location(location: Location, weather: Weather | str) -> None:
    st.subheader(location.name)
    if isinstance(weather, str):
        st.warning(weather)
        return

    end = weather.hourly.index.max()
    st.caption(f"{TREND_HOURS} hours ending {end:%d %b %Y, %H:%M} MYT · Open-Meteo")
    hours = pd.date_range(end=end, periods=TREND_HOURS, freq="h")
    recent = weather.hourly.reindex(hours)
    for start in range(0, len(TRENDS), 2):
        for column, trend in zip(st.columns(2), TRENDS[start:start + 2]):
            with column:
                plot_trend(recent, *trend, key=f"trend-{location.id}-{trend[0]}")
    with st.expander("Hourly readings"):
        readings = recent[TREND_COLUMNS].copy()
        readings.index = readings.index.strftime("%d %b, %H:%M")
        st.dataframe(readings.rename_axis("Time (MYT)"), height=250)


def main() -> None:
    st.title("Weather Trends")
    try:
        batch = load_trends()
    except WeatherError as exc:
        st.error(str(exc))
        return
    for index, location in enumerate(LOCATIONS):
        if index:
            st.divider()
        with st.container(key=f"weather-trends-{location.id}"):
            show_location(location, batch.get(location, "No recent weather readings are available."))


if __name__ == "__main__":
    main()
