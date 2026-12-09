"""Current weather and independent time-based laundry planning."""

from dataclasses import dataclass
from datetime import datetime, time
from html import escape

import pandas as pd
import streamlit as st

from config import LOCATIONS, TIMEZONE, WEATHER_CACHE_SECONDS, Location
from laundry_animation import show_recommendation
from prediction import ModelError, RainPrediction, load_model, predict_rain
from preprocessing import FeatureError, current_features
from weather_api import CURRENT_SOURCE, Weather, WeatherError, fetch_selected_weather, fetch_weather, selectable_dates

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
    weather: Weather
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


def predict_hour(location: Location, selected: pd.Timestamp, weather: Weather, source: str) -> PredictionSnapshot:
    row = current_features(weather.hourly, location.id, selected)
    if row.isna().any(axis=None):
        raise FeatureError("Open-Meteo is missing required readings for this hour or its preceding three hours.")
    risk = predict_rain(load_model(), row)
    return PredictionSnapshot(location, weather, selected, source, row, risk, pd.Timestamp.now(tz=TIMEZONE))


def save_result(key: str, snapshot: PredictionSnapshot) -> None:
    st.session_state[key] = snapshot
    st.session_state.latest_prediction = snapshot
    st.session_state.pop("comparison_result", None)


def update_current(location: Location, now: pd.Timestamp, refresh: bool) -> None:
    hour = now.floor("h")
    request = (location.id, hour)
    recent = st.session_state.get("current_request")
    if (not refresh and recent and recent[0] == request
            and (now - recent[1]).total_seconds() < WEATHER_CACHE_SECONDS):
        return
    st.session_state.current_request = (request, now)
    st.session_state.current_error = None
    try:
        with st.spinner("Updating current weather…"):
            if refresh:
                fetch_weather.clear(location, hour)
            weather = fetch_weather(location, hour)
            st.session_state.current_weather = (location, weather)
            # A failed score for fresh weather must not appear beside an older score.
            st.session_state.pop("current_prediction", None)
            save_result("current_prediction", predict_hour(location, hour, weather, CURRENT_SOURCE))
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


def show_current_conditions(location: Location, weather: Weather | None, now: pd.Timestamp) -> None:
    current = weather.current if weather else {}
    code = current.get("weather_code")
    condition, icon = CONDITIONS.get(code, ("Conditions unavailable", "☁"))
    if code in (0, 1) and current.get("is_day") == 0:
        icon = "☾"
    elif code not in CONDITIONS and weather and weather.reports_rain:
        condition, icon = "Rain reported", "🌧"
    temperature = reading(current.get("temperature_2m"), "°")
    st.html(f'<div class="live-observation"><div class="live-place">{escape(location.name)}</div>'
            f'<time datetime="{now.isoformat()}">{now:%d %b %Y · %H:%M} MYT</time>'
            f'<div class="live-temperature" aria-label="{escape(temperature)} Celsius">{escape(temperature)}</div>'
            f'<div class="live-condition"><span aria-hidden="true">{icon}</span>{condition}</div></div>')
    if weather and weather.current_at is not None:
        st.caption(f"Open-Meteo reading at {weather.current_at:%H:%M} MYT")


def show_weather_strip(weather: Weather) -> None:
    rain_label = "Current rainfall"
    if weather.current_interval_minutes:
        rain_label += f" · {weather.current_interval_minutes} min"
    items = (
        ("Relative humidity", reading(weather.current.get("relative_humidity_2m"), "%")),
        ("Wind speed", reading(weather.current.get("wind_speed_10m"), "km/h", 1)),
        ("Cloud cover", reading(weather.current.get("cloud_cover"), "%")),
        (rain_label, reading(weather.current_rain, "mm", 2)),
    )
    st.html('<dl class="weather-strip">' + "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in items) + '</dl>')


def scene_for(snapshot: PredictionSnapshot | None, now: pd.Timestamp) -> str:
    if snapshot is None:
        return "unavailable"
    if (snapshot.source == CURRENT_SOURCE and snapshot.row.index[0] == now.floor("h")
            and snapshot.weather.reports_rain):
        return "currently_raining"
    return "warning_transition" if snapshot.risk.high_risk else "outside_safe"


def show_current_section(now: pd.Timestamp) -> Location:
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
        update_current(location, now, refresh)

        stored_weather = st.session_state.get("current_weather")
        weather = stored_weather[1] if stored_weather and stored_weather[0] == location else None
        snapshot = st.session_state.get("current_prediction")
        if snapshot is not None and snapshot.location != location:
            snapshot = None
        detail, illustration = st.columns([1, 2.05], gap="medium", vertical_alignment="center")
        with detail:
            show_current_conditions(location, weather, now)
            error = st.session_state.get("current_error")
            if error:
                st.error(error)
            if snapshot:
                if error or snapshot.row.index[0] != now.floor("h"):
                    st.caption("Last successful current prediction")
                show_risk(snapshot)
        with illustration:
            show_recommendation(scene_for(snapshot, now), key="live-laundry-recommendation")
        if weather:
            show_weather_strip(weather)
    return location


def show_planner(location: Location, now: pd.Timestamp) -> None:
    with st.container(key="laundry-planner"):
        st.subheader("Plan Your Laundry")
        st.caption(f"Choose a date and hour for {location.name}.")
        first, last = selectable_dates(now.date())
        with st.container(key="planner-inputs"):
            dates, times, action = st.columns([1.2, 1, 1.04], vertical_alignment="bottom")
            with dates:
                day = st.date_input("Date", value=st.session_state.get("forecast_date", now.date()),
                                    min_value=first, max_value=last, format="DD/MM/YYYY", key="forecast-date-widget")
                if day is not None:
                    st.session_state.forecast_date = day
            with times:
                hour = st.selectbox("Time (MYT)", HOURS, index=st.session_state.get("plan_hour", now.hour),
                                    format_func=lambda slot: f"{slot:%H:%M}", key="planner-hour")
                st.session_state.plan_hour = hour.hour
            with action:
                submit = st.button("Predict Rainfall", type="primary", width="stretch", disabled=day is None)

        if submit:
            selected = pd.Timestamp(datetime.combine(day, hour), tz=TIMEZONE)
            try:
                with st.spinner("Checking weather for your plan…"):
                    weather, source = fetch_selected_weather(location, selected, now)
                    save_result("custom_prediction", predict_hour(location, selected, weather, source))
            except (FeatureError, ModelError, WeatherError) as exc:
                st.error(str(exc))
        planned = st.session_state.get("custom_prediction")
        if planned:
            details, illustration = st.columns([1, 1.8], gap="medium", vertical_alignment="center")
            with details:
                if planned.location != location or planned.selected_at.date() != day or planned.selected_at.time() != hour:
                    st.caption("Last successful plan")
                st.markdown(f"**{planned.location.name}** · {planned.selected_at:%d %b %Y, %H:%M} MYT")
                st.caption(planned.source)
                show_risk(planned)
            with illustration:
                show_recommendation(scene_for(planned, now), key="planned-laundry-recommendation")


def main() -> None:
    st.html('<div class="smart-laundry-brand"><h1>Smart Laundry</h1>'
            '<p>Rainfall Prediction-Based Smart Clothes Drying System</p></div>')
    now = pd.Timestamp.now(tz=TIMEZONE)
    location = show_current_section(now)
    show_planner(location, now)
