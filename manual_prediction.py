"""Manual model inputs using the dataset's raw weather schema and hourly history."""

import json
from datetime import date, datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st

from config import FEATURES, HOURLY_FIELDS, LOCATIONS, RECOMMENDED_MODEL, ROOT, TIMEZONE, Location
from laundry_animation import time_of_day
from manual_weather import ManualWeather, load_weather, selection_period
from prediction import ModelError, load_model, predict_rain, score_comparison
from preprocessing import RAW_COLUMNS, FeatureError, current_features
from weather_prediction import HOURS, PredictionSnapshot, scene_for, show_overview

GROUPS = {
    "Atmosphere": {
        "temperature_2m": "Temperature at 2 m", "relative_humidity_2m": "Relative humidity at 2 m",
        "dew_point_2m": "Dew point at 2 m", "surface_pressure": "Surface pressure",
    },
    "Cloud cover": {
        "cloud_cover": "Total cloud cover", "cloud_cover_low": "Low cloud cover",
        "cloud_cover_mid": "Mid cloud cover", "cloud_cover_high": "High cloud cover",
    },
    "Wind, sunlight and rain": {
        "wind_speed_10m": "Wind speed at 10 m", "wind_gusts_10m": "Wind gusts at 10 m",
        "shortwave_radiation": "Shortwave solar radiation", "rain": "Rainfall",
    },
}
HISTORY = {
    "temperature_2m": "Temperature", "relative_humidity_2m": "Humidity", "cloud_cover": "Total cloud",
    "wind_speed_10m": "Wind speed", "surface_pressure": "Pressure", "rain": "Rainfall",
}
HISTORY_INDEX = ["3 hours before", "2 hours before", "1 hour before"]
ENGINEERED = [name for name in FEATURES if name not in RAW_COLUMNS and name != "location_id"]


@lru_cache(maxsize=1)
def read_bounds() -> dict:
    """Read observed weather ranges from the training CSV."""
    path = ROOT / "assets" / "manual_weather_bounds.json"
    return json.loads(path.read_text(encoding="utf-8"))


def missing_inputs(readings: dict, previous: pd.DataFrame) -> str | None:
    if not np.isfinite(np.asarray(list(readings.values()), dtype=float)).all():
        return "Enter all twelve weather readings for the selected hour."
    if not np.isfinite(previous.to_numpy(dtype=float)).all():
        return "Fill in all six weather readings for each of the three preceding hours under Advanced Weather Inputs."
    return None


def input_bounds(observed: dict, readings: list[dict] | None) -> dict:
    # Display out-of-range API readings at their original values.
    bounds = {}
    for key, limits in observed.items():
        values = [*limits, *(row[key] for row in readings or [] if key in row)]
        bounds[key] = (min(values), max(values))
    return bounds


def make_manual_row(location: Location, selected_at: pd.Timestamp, readings: dict,
                    previous: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    if problem := missing_inputs(readings, previous):
        raise FeatureError(problem)

    hours = pd.date_range(end=selected_at, periods=4, freq="h")
    hourly = pd.DataFrame(index=hours, columns=RAW_COLUMNS, dtype=float)
    for key, (header, _) in HOURLY_FIELDS.items():
        values = [*previous[key], readings[key]] if key in HISTORY else [readings[key]]
        lower, upper = bounds[key]
        if not all(np.isfinite(value) and lower <= value <= upper for value in values):
            raise FeatureError(f"{header} must be within the dataset range {lower:g} to {upper:g}.")
        hourly.loc[hours[-len(values):], header] = values
    return current_features(hourly, location.id, selected_at)


def set_weather(weather: ManualWeather) -> None:
    st.session_state.pop("manual_draft", None)
    st.session_state.manual_weather = weather
    st.session_state.manual_form_defaults = weather.readings
    st.session_state.manual_revision = st.session_state.get("manual_revision", 0) + 1


def clear_prediction() -> None:
    for key in ("manual_prediction", "manual_comparison_result", "manual_result_readings", "manual_result_source"):
        st.session_state.pop(key, None)


def reset_inputs() -> None:
    st.session_state.pop("manual_input_context", None)
    clear_prediction()


def weather_fields(bounds: dict, defaults: list[dict] | None, revision: int, editable: bool) -> dict:
    readings = {}
    for column, (heading, fields) in zip(st.columns(3), GROUPS.items()):
        with column:
            st.markdown(f"**{heading}**")
            for key, label in fields.items():
                _, unit = HOURLY_FIELDS[key]
                low, high = bounds[key]
                widget_key = f"manual-{revision}-{key}"
                value = defaults[-1].get(key) if defaults else None
                if value is not None and widget_key not in st.session_state:
                    st.session_state[widget_key] = float(value)
                entered = st.number_input(
                    f"{label} ({unit})", min_value=low, max_value=high,
                    value=None, step=0.1, format="%.1f", placeholder="Enter reading" if editable else "Unavailable", key=widget_key,
                    disabled=not editable,
                )
                readings[key] = entered if editable else value
    return readings


def previous_weather_fields(bounds: dict, defaults: list[dict] | None, revision: int, editable: bool) -> pd.DataFrame:
    rows = defaults[:3] if defaults else [{} for _ in HISTORY_INDEX]
    values = pd.DataFrame(rows, columns=list(HISTORY), index=HISTORY_INDEX, dtype=float)
    columns = {key: st.column_config.NumberColumn(
        f"{label} ({HOURLY_FIELDS[key][1]})", min_value=bounds[key][0], max_value=bounds[key][1],
        step=0.1, format="%.1f",
    ) for key, label in HISTORY.items()}
    if not editable:
        st.dataframe(values, column_config=columns, width="stretch")
        return values
    return st.data_editor(values, column_config=columns, disabled=["_index"], hide_index=False,
                          num_rows="fixed", key=f"manual-history-{revision}", width="stretch")


def submit_prediction(location: Location, selected_at: pd.Timestamp, readings: dict, previous: pd.DataFrame,
                      bounds: dict, source: str, model_name: str) -> None:
    row = make_manual_row(location, selected_at, readings, previous, bounds)
    package = load_model(model_name)
    risk = predict_rain(package, row)
    predictions, issues = score_comparison(row, package, risk)
    st.session_state.manual_prediction = PredictionSnapshot(
        location, None, selected_at, "Manual weather inputs", row, risk, pd.Timestamp.now(tz=TIMEZONE),
    )
    st.session_state.manual_comparison_result = (predictions, issues)
    st.session_state.manual_result_readings = readings
    st.session_state.manual_result_source = source


def recommendation_text(period: str, timestamp: pd.Timestamp, scene: str) -> tuple[str, str]:
    daytime = time_of_day(timestamp)
    context = {
        "historical": f"For the selected {daytime} hour, the model estimated",
        "current": f"For this {daytime} hour, the model estimates",
        "future": f"For your {daytime} scenario, the model estimates",
    }
    if scene == "currently_raining":
        return "Keep laundry indoors", "Open-Meteo reports rain now. Wait for the rain to clear before drying clothes outside."
    if scene == "entered_rain":
        details = {
            "historical": f"The record shows rain during the selected {daytime} hour. Indoor drying would have reduced exposure to rain.",
            "current": f"The current hourly reading shows rain. Check conditions before hanging clothes outside this {daytime}.",
            "future": f"Your {daytime} scenario includes rainfall. Plan to dry indoors if those conditions occur.",
        }
        return "Rain in the selected weather", details[period]
    if scene == "warning_transition":
        heading = "Indoor drying was preferable" if period == "historical" else "Bring laundry indoors"
        return heading, f"{context[period]} a high chance of rain in the following hour. Use a covered drying area when rain risk is high."
    if scene == "outside_safe":
        advice = {
            "historical": "Drying conditions can still vary.",
            "current": "Check conditions while the laundry is outside.",
            "future": "Check live weather before hanging clothes outside.",
        }[period]
        if daytime in ("evening", "night"):
            advice += " Drying can be slower after sunset."
        return "Outdoor drying may be an option", f"{context[period]} a low chance of rain in the following hour. {advice}"
    if scene == "unavailable":
        return "Weather readings unavailable", f"Choose another hour to get a recommendation for your {daytime} laundry plan."
    waiting = {
        "historical": f"Use the recorded {daytime} weather to estimate rainfall risk for the following hour.",
        "current": f"Use the current {daytime} weather to check rainfall risk before hanging clothes outside.",
        "future": f"Enter the expected {daytime} weather and the three preceding hours to check your laundry plan.",
        "undated": "Choose a date and time to check rainfall risk for your laundry plan.",
    }
    return "Check the next hour", waiting[period]


def main() -> None:
    now = pd.Timestamp.now(tz=TIMEZONE)
    default = st.session_state.get("forecast_location", LOCATIONS[0])
    model_name = st.session_state.get("selected_prediction_model", RECOMMENDED_MODEL)
    with st.container(key="manual-weather"):
        st.subheader("Manual Rainfall Prediction")
        st.caption("Choose an hour and review the weather readings for that hour and the three preceding hours.")
        try:
            observed_bounds = read_bounds()
        except (OSError, ValueError):
            st.error("The manual input ranges could not be loaded.")
            return

        returning = "manual-location" not in st.session_state
        location_column, date_column, time_column = st.columns(3)
        with location_column:
            preferred = st.session_state.get("manual_selected_location", default)
            location = st.selectbox("Manual location", LOCATIONS, index=LOCATIONS.index(preferred),
                                    format_func=lambda item: item.name, key="manual-location")
            st.session_state.manual_selected_location = location
        with date_column:
            initial_date = st.session_state.get("manual_selected_date", now.date())
            day = st.date_input("Date", value=initial_date, min_value=date(1940, 1, 1),
                                max_value=(now + pd.DateOffset(years=10)).date(), format="DD/MM/YYYY", key="manual-date")
            st.session_state.manual_selected_date = day
        with time_column:
            default_hour = st.session_state.get("manual_selected_hour", now.floor("h").time())
            hour = st.selectbox("Time (MYT)", HOURS, index=HOURS.index(default_hour),
                                format_func=lambda slot: f"{slot:%H:%M}", key="manual-hour")
            st.session_state.manual_selected_hour = hour

        selected_at = pd.Timestamp(datetime.combine(day, hour), tz=TIMEZONE) if day else None
        period = selection_period(selected_at, now)
        editable = period == "future"
        context = (location.id, selected_at, period)
        if st.session_state.get("manual_input_context") != context:
            set_weather(load_weather(location, selected_at, now, period))
            st.session_state.manual_input_context = context
        elif editable and returning and "manual_draft" in st.session_state:
            st.session_state.manual_form_defaults = st.session_state.manual_draft

        weather = st.session_state.manual_weather
        bounds = input_bounds(observed_bounds, weather.readings)
        revision = st.session_state.manual_revision
        defaults = st.session_state.get("manual_form_defaults")
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap="small"):
            st.button("Reset Inputs", type="secondary", icon=":material/restart_alt:", on_click=reset_inputs, width="content")
            predict_button = st.container(width="content")
        if weather.unavailable:
            st.warning(weather.message)
        else:
            st.caption(f":material/lock: {weather.message}" if weather.readings and not editable else weather.message)
        if weather.source:
            st.caption(weather.source)
        readiness = st.empty()
        overview = st.container()
        readings = weather_fields(bounds, defaults, revision, editable)
        with st.container(border=True, key="advanced-weather-inputs"):
            st.markdown("#### Advanced Weather Inputs")
            st.caption("The three consecutive hours before the selected time are shown oldest first. "
                       "Lags, rolling statistics, weather changes, dew point depression and month features are calculated automatically.")
            previous = previous_weather_fields(bounds, defaults, revision, editable)
            st.caption("Rainfall features use the preceding hours. Rainfall entered for the selected hour is recorded separately.")
            derived = st.empty()
        if editable:
            st.session_state.manual_draft = [*previous.to_dict("records"), readings]
        problem = missing_inputs(readings, previous)
        if editable and problem:
            readiness.caption(problem)
        with predict_button:
            submitted = st.button("Predict Rainfall", type="primary", width="content", disabled=selected_at is None or problem is not None)

        error = None
        if submitted:
            try:
                with st.spinner("Scoring the manual readings…"):
                    submit_prediction(location, selected_at, readings, previous, bounds, weather.source, model_name)
            except (FeatureError, ModelError) as exc:
                error = str(exc)

        saved = st.session_state.get("manual_prediction")
        saved_source = st.session_state.get("manual_result_source", "")
        result = saved if (saved and saved.location == location and saved.selected_at == selected_at
                           and saved_source == weather.source and not weather.unavailable and not error) else None
        values = st.session_state.manual_result_readings if result else weather.readings[-1] if weather.readings else {}
        rainfall = values.get("rain")
        reported_rain = "currently_raining" if weather.rain_now else "entered_rain" if (rainfall or 0) > 0 else None
        result_source = saved_source if result else None
        scene = scene_for(result, reported_rain=reported_rain, empty="unavailable" if weather.unavailable else "waiting")
        timestamp = selected_at if selected_at is not None else now
        if reported_rain == "currently_raining":
            condition = ("Rain reported now", "🌧")
        elif reported_rain == "entered_rain":
            rain_conditions = {"historical": "Rain in the historical record", "current": "Rain in the hourly reading",
                               "future": "Rain assumed in this scenario"}
            condition = (rain_conditions[period], "🌧")
        else:
            condition = ("Selected weather", "☁") if values else ("Manual weather inputs", "✎")
        with overview:
            show_overview(
                location, timestamp, values, condition, result, scene,
                rainfall=rainfall, rain_label="Scenario rainfall · 1 hour" if editable else "Hourly rainfall", error=error,
                note=f"Submitted readings · {result_source}" if result_source
                else "Weather from the last submission" if result else None,
                recommendation=recommendation_text(period, timestamp, scene),
            )
            if saved:
                st.page_link("prediction_comparison.py", label="Compare model results", icon=":material/compare:")
        if saved is not None:
            with derived.container():
                st.caption("Features calculated for the last manual prediction")
                calculated = saved.row.loc[:, ENGINEERED].iloc[0].rename("Value").rename_axis("Feature")
                st.dataframe(calculated.reset_index(), hide_index=True, height=230)
