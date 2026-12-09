"""Manual model inputs using the dataset's raw weather schema and hourly history."""

import json
from datetime import date, datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st

from config import FEATURES, HOURLY_FIELDS, LOCATIONS, ROOT, TIMEZONE, Location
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
def read_examples() -> dict:
    """Read the small extract of observed ranges and sample windows from the CSV."""
    path = ROOT / "assets" / "manual_weather_examples.json"
    return json.loads(path.read_text(encoding="utf-8"))


def missing_inputs(readings: dict, previous: pd.DataFrame) -> str | None:
    if not np.isfinite(np.asarray(list(readings.values()), dtype=float)).all():
        return "Enter all twelve weather readings for the selected hour."
    if not np.isfinite(previous.to_numpy(dtype=float)).all():
        return "Fill in all six weather readings for each of the three preceding hours under Advanced Weather Inputs."
    return None


def input_bounds(observed: dict, readings: list[dict] | None) -> dict:
    # Keep legitimate API readings outside the training range editable without clipping them.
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


def load_sample(examples: dict, default: Location) -> None:
    location = st.session_state.get("manual-location", default)
    sample = examples[str(location.id)]
    timestamp = pd.Timestamp(sample["time"])
    label = f"Sample weather conditions · {location.name} · {timestamp:%d %b %Y, %H:%M} MYT"
    set_weather(ManualWeather(sample["readings"], label, "Editable dataset example with three preceding hours."))


def set_weather(weather: ManualWeather) -> None:
    st.session_state.pop("manual_draft", None)
    st.session_state.manual_weather = weather
    st.session_state.manual_form_defaults = weather.readings
    st.session_state.manual_revision = st.session_state.get("manual_revision", 0) + 1


def reset_inputs() -> None:
    st.session_state.pop("manual_input_context", None)


def weather_fields(bounds: dict, defaults: list[dict] | None, revision: int) -> dict:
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
                readings[key] = st.number_input(
                    f"{label} ({unit})", min_value=low, max_value=high,
                    value=None, step=0.1, format="%.1f", placeholder="Enter reading", key=widget_key,
                )
    return readings


def previous_weather_fields(bounds: dict, defaults: list[dict] | None, revision: int) -> pd.DataFrame:
    rows = defaults[:3] if defaults else [{} for _ in HISTORY_INDEX]
    values = pd.DataFrame(rows, columns=list(HISTORY), index=HISTORY_INDEX, dtype=float)
    columns = {key: st.column_config.NumberColumn(
        f"{label} ({HOURLY_FIELDS[key][1]})", min_value=bounds[key][0], max_value=bounds[key][1],
        step=0.1, format="%.1f",
    ) for key, label in HISTORY.items()}
    return st.data_editor(values, column_config=columns, disabled=["_index"], hide_index=False,
                          num_rows="fixed", key=f"manual-history-{revision}", width="stretch")


def submit_prediction(location: Location, selected_at: pd.Timestamp, readings: dict, previous: pd.DataFrame,
                      bounds: dict, source: str) -> None:
    row = make_manual_row(location, selected_at, readings, previous, bounds)
    package = load_model()
    risk = predict_rain(package, row)
    predictions, issues = score_comparison(row, package, risk)
    st.session_state.manual_prediction = PredictionSnapshot(
        location, None, selected_at, "Manual weather inputs", row, risk, pd.Timestamp.now(tz=TIMEZONE),
    )
    st.session_state.manual_comparison_result = (predictions, issues)
    st.session_state.manual_result_readings = readings
    st.session_state.manual_result_source = source


def main() -> None:
    now = pd.Timestamp.now(tz=TIMEZONE)
    default = st.session_state.get("forecast_location", LOCATIONS[0])
    with st.container(key="manual-weather"):
        st.subheader("Manual Rainfall Prediction")
        st.caption("Choose an hour and review the weather readings for that hour and the three preceding hours.")
        try:
            metadata = read_examples()
            observed_bounds = metadata["observed_bounds"]
            examples = metadata["examples"]
        except (OSError, ValueError, KeyError):
            st.error("The manual input ranges and dataset samples could not be loaded.")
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
        context = (location.id, selected_at, period)
        if st.session_state.get("manual_input_context") != context:
            set_weather(load_weather(location, selected_at, now, period))
            st.session_state.manual_input_context = context
        elif returning and "manual_draft" in st.session_state:
            st.session_state.manual_form_defaults = st.session_state.manual_draft

        weather = st.session_state.manual_weather
        bounds = input_bounds(observed_bounds, weather.readings)
        revision = st.session_state.manual_revision
        defaults = st.session_state.get("manual_form_defaults")
        sample_button, reset_button, predict_button = st.columns(3)
        with sample_button:
            st.button("Load Sample Data", on_click=load_sample, args=(examples, default), width="stretch")
        with reset_button:
            st.button("Reset Inputs", on_click=reset_inputs, width="stretch")
        if weather.unavailable:
            st.warning(weather.message)
        else:
            st.caption(weather.message)
        if weather.source:
            st.caption(weather.source)
        readiness = st.empty()
        overview = st.container()
        readings = weather_fields(bounds, defaults, revision)
        with st.expander("Advanced Weather Inputs"):
            st.caption("Enter the three consecutive hours before the selected time, oldest first. "
                       "Lags, rolling statistics, weather changes, dew point depression and month features are calculated automatically.")
            previous = previous_weather_fields(bounds, defaults, revision)
            st.caption("Rainfall features use the preceding hours. Rainfall entered for the selected hour is recorded separately.")
            derived = st.empty()
        st.session_state.manual_draft = [*previous.to_dict("records"), readings]
        problem = missing_inputs(readings, previous)
        if selected_at is not None and problem:
            readiness.caption(problem)
        with predict_button:
            submitted = st.button("Predict Rainfall", type="primary", width="stretch", disabled=selected_at is None or problem is not None)

        error = None
        if submitted:
            try:
                with st.spinner("Scoring the manual readings…"):
                    submit_prediction(location, selected_at, readings, previous, bounds, weather.source)
            except (FeatureError, ModelError) as exc:
                error = str(exc)

        saved = st.session_state.get("manual_prediction")
        result = saved if saved and saved.location == location and saved.selected_at == selected_at and not error else None
        values = st.session_state.manual_result_readings if result else {}
        rainfall = values.get("rain")
        reports_rain = rainfall is not None and rainfall > 0
        result_source = st.session_state.get("manual_result_source") if result else None
        with overview:
            show_overview(
                location, selected_at if selected_at is not None else now, values,
                ("Rain in entered readings", "🌧") if reports_rain else ("Manual weather readings", "✎"),
                result, scene_for(result, reported_rain="entered_rain" if reports_rain else None, empty="waiting"),
                rainfall=rainfall, rain_label="Entered rainfall · 1 hour", error=error,
                note=f"Submitted readings · {result_source}" if result_source
                else "Weather from the last submission" if result else None,
            )
            if saved:
                st.page_link("prediction_comparison.py", label="Compare model results", icon=":material/compare:")
        if saved is not None:
            with derived.container():
                st.caption("Features calculated for the last manual prediction")
                calculated = saved.row.loc[:, ENGINEERED].iloc[0].rename("Value").rename_axis("Feature")
                st.dataframe(calculated.reset_index(), hide_index=True, height=230)
