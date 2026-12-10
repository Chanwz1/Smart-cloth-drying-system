"""Automatic prediction and the shared weather overview."""

from dataclasses import dataclass
from datetime import time
from html import escape

import pandas as pd
import streamlit as st

from config import LOCATIONS, RECOMMENDED_MODEL, TIMEZONE, WEATHER_CACHE_SECONDS, Location
from laundry_animation import show_recommendation
from prediction import ModelError, RainPrediction, load_model, predict_rain
from preprocessing import FeatureError, current_features
from weather_api import CURRENT_SOURCE, Weather, WeatherError, fetch_weather

HOURS = tuple(time(hour) for hour in range(24))
CONDITIONS = {
    0: ("Clear sky", "☀"), 1: ("Mainly clear", "🌤"), 2: ("Partly cloudy", "⛅"), 3: ("Overcast", "☁"),
    45: ("Fog", "🌫"), 48: ("Fog", "🌫"),
    **{code: ("Drizzle", "🌦") for code in (51, 53, 55, 56, 57)},
    **{code: ("Rain", "🌧") for code in (61, 63, 65, 66, 67)},
    **{code: ("Rain showers", "🌧") for code in (80, 81, 82)},
    **{code: ("Snow", "🌨") for code in (71, 73, 75, 77, 85, 86)},
    **{code: ("Thunderstorm", "⛈") for code in (95, 96, 97, 99)},
}


@dataclass(frozen=True)
class PredictionSnapshot:
    location: Location
    weather: Weather | None
    selected_at: pd.Timestamp
    source: str
    row: pd.DataFrame
    risk: RainPrediction
    generated_at: pd.Timestamp


def prediction_class(risk: RainPrediction) -> str:
    return "Rain" if risk.high_risk else "No Rain"


def forecast_period(start: pd.Timestamp) -> str:
    end = start + pd.Timedelta(hours=1)
    end_label = f"{end:%H:%M}" if start.date() == end.date() else f"{end:%d %b %H:%M}"
    return f"{start:%d %b %Y, %H:%M}–{end_label} MYT"


def predict_hour(location: Location, selected: pd.Timestamp, weather: Weather, source: str, model_name: str) -> PredictionSnapshot:
    row = current_features(weather.hourly, location.id, selected)
    if row.isna().any(axis=None):
        raise FeatureError("Open-Meteo is missing required readings for this hour or its preceding three hours.")
    risk = predict_rain(load_model(model_name), row)
    return PredictionSnapshot(location, weather, selected, source, row, risk, pd.Timestamp.now(tz=TIMEZONE))


def save_result(key: str, snapshot: PredictionSnapshot) -> None:
    st.session_state[key] = snapshot
    st.session_state.latest_prediction = snapshot
    st.session_state.pop("comparison_result", None)


def update_current(location: Location, now: pd.Timestamp, refresh: bool, model_name: str) -> None:
    hour = now.floor("h")
    request = (location.id, hour, model_name)
    recent = st.session_state.get("current_request")
    if (not refresh and recent and recent[0] == request
            and (now - recent[1]).total_seconds() < WEATHER_CACHE_SECONDS):
        return
    st.session_state.current_request = (request, now)
    st.session_state.current_error = None
    try:
        with st.spinner("Updating current weather…"):
            weather = fetch_weather(location, hour, refresh=refresh)
            st.session_state.current_weather = (location, weather)
            st.session_state.current_request = (request, weather.fetched_at)
            # A failed score for fresh weather must not appear beside an older score.
            st.session_state.pop("current_prediction", None)
            save_result("current_prediction", predict_hour(location, hour, weather, CURRENT_SOURCE, model_name))
    except (FeatureError, ModelError, WeatherError) as exc:
        st.session_state.current_error = str(exc)


def show_risk(snapshot: PredictionSnapshot) -> None:
    risk = snapshot.risk
    css = "forecast-score high" if risk.high_risk else "forecast-score"
    st.html(f'<p class="forecast-overline">Next-hour rainfall risk</p>'
            f'<div class="forecast-line"><span class="{css}">{risk.probability:.1%}</span>'
            f'<strong>{prediction_class(risk)}</strong></div>')
    st.caption(f"Prediction period · {forecast_period(snapshot.row.index[0])}")


def reading(value: float | None, unit: str, decimals: int = 0) -> str:
    if value is None:
        return "—"
    separator = "" if unit in ("%", "°") else " "
    return f"{value:.{decimals}f}{separator}{unit}"


def show_weather_strip(values: dict, rainfall: float | None, rain_label: str) -> None:
    items = (
        ("Relative humidity", reading(values.get("relative_humidity_2m"), "%")),
        ("Wind speed", reading(values.get("wind_speed_10m"), "km/h", 1)),
        ("Cloud cover", reading(values.get("cloud_cover"), "%")),
        (rain_label, reading(rainfall, "mm", 2)),
    )
    st.html('<dl class="weather-strip">' + "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in items) + '</dl>')


def scene_for(snapshot: PredictionSnapshot | None, *, reported_rain: str | None = None,
              empty: str = "unavailable") -> str:
    if reported_rain:
        return reported_rain
    if snapshot is None:
        return empty
    return "warning_transition" if snapshot.risk.high_risk else "outside_safe"


def show_overview(location: Location, timestamp: pd.Timestamp, values: dict, condition: tuple[str, str],
                  snapshot: PredictionSnapshot | None, scene: str, *, rainfall: float | None = None,
                  rain_label: str, note: str | None = None, error: str | None = None,
                  result_note: str | None = None, live: bool = False,
                  recommendation: tuple[str, str] | None = None) -> None:
    detail, illustration = st.columns([1, 2.05], gap="medium", vertical_alignment="center")
    with detail:
        label, icon = condition
        temperature = reading(values.get("temperature_2m"), "°")
        temperature_label = "Temperature unavailable" if temperature == "—" else f"{temperature} Celsius"
        st.html(f'<div class="live-observation"><div class="live-place">{escape(location.name)}</div>'
                f'<time datetime="{timestamp.isoformat()}">{timestamp:%d %b %Y · %H:%M} MYT</time>'
                f'<div class="live-temperature" aria-label="{escape(temperature_label)}">{temperature}</div>'
                f'<div class="live-condition"><span aria-hidden="true">{icon}</span>{label}</div></div>')
        if note:
            st.caption(note)
        if error:
            st.error(error)
        if snapshot:
            if result_note:
                st.caption(result_note)
            show_risk(snapshot)
    with illustration:
        show_recommendation(scene, timestamp, live=live, text=recommendation)
    show_weather_strip(values, rainfall, rain_label)


def show_current_section(now: pd.Timestamp, model_name: str) -> None:
    with st.container(key="live-weather"):
        st.subheader("Current Weather Prediction")
        with st.container(key="weather-controls"):
            location_column, refresh_column = st.columns([2.5, 1], vertical_alignment="bottom")
            with location_column:
                default = st.session_state.get("forecast_location", LOCATIONS[0])
                location = st.selectbox("Location", LOCATIONS, index=LOCATIONS.index(default),
                                        format_func=lambda item: item.name, key="forecast-location-widget")
                st.session_state.forecast_location = location
            with refresh_column:
                refresh = st.button("Refresh", icon=":material/refresh:", width="stretch")
        update_current(location, now, refresh, model_name)

        stored_weather = st.session_state.get("current_weather")
        weather = stored_weather[1] if stored_weather and stored_weather[0] == location else None
        snapshot = st.session_state.get("current_prediction")
        if snapshot is not None and (snapshot.location != location or snapshot.risk.model_name != model_name):
            snapshot = None
        values = weather.current if weather else {}
        rain_reported = bool(weather and weather.reports_rain)
        code = values.get("weather_code")
        condition = CONDITIONS.get(code, ("Rain reported", "🌧") if rain_reported else ("Conditions unavailable", "☁"))
        if code in (0, 1) and values.get("is_day") == 0:
            condition = (condition[0], "☾")
        rain_label = "Current rainfall"
        if weather and weather.current_interval_minutes:
            rain_label += f" · {weather.current_interval_minutes} min"
        error = st.session_state.get("current_error")
        fresh_rain = rain_reported and weather.fetched_at.floor("h") == now.floor("h")
        show_overview(
            location, now, values, condition, snapshot,
            scene_for(snapshot, reported_rain="currently_raining" if fresh_rain else None),
            rainfall=weather.current_rain if weather else None, rain_label=rain_label,
            note=f"Open-Meteo reading at {weather.current_at:%H:%M} MYT" if weather and weather.current_at else None,
            error=error, result_note="Last successful current prediction"
            if snapshot and (error or snapshot.selected_at != now.floor("h")) else None,
            live=True,
        )


def main() -> None:
    model_name = st.session_state.get("selected_prediction_model", RECOMMENDED_MODEL)
    show_current_section(pd.Timestamp.now(tz=TIMEZONE), model_name)
