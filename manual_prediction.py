"""Manual model inputs using the dataset's raw weather schema and hourly history."""

import json
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st

from config import FEATURES, HOURLY_FIELDS, LOCATIONS, ROOT, TIMEZONE, Location
from laundry_animation import show_recommendation
from prediction import ModelError, load_model, predict_rain, score_comparison
from preprocessing import RAW_COLUMNS, FeatureError, current_features
from weather_prediction import HOURS, PredictionSnapshot, scene_for, show_risk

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


def make_manual_row(location: Location, selected_at: pd.Timestamp,
                    readings: dict[str, float | None], previous: pd.DataFrame) -> pd.DataFrame:
    if set(readings) != set(HOURLY_FIELDS) or any(value is None for value in readings.values()):
        raise FeatureError("Enter all twelve weather readings for the selected hour.")
    if list(previous.index) != HISTORY_INDEX or previous[list(HISTORY)].isna().any(axis=None):
        raise FeatureError("Fill in all six weather readings for each of the three preceding hours under Advanced Weather Inputs.")

    hours = pd.date_range(end=selected_at, periods=4, freq="h")
    hourly = pd.DataFrame(index=hours, columns=RAW_COLUMNS, dtype=float)
    bounds = read_examples()["observed_bounds"]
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
    st.session_state.manual_sample = sample
    st.session_state.manual_sample_label = f"{location.name} · {timestamp:%d %b %Y, %H:%M} MYT"
    st.session_state.manual_selected_date = timestamp.date()
    st.session_state.manual_selected_hour = timestamp.time()
    st.session_state.manual_revision = st.session_state.get("manual_revision", 0) + 1


def reset_inputs(now: pd.Timestamp) -> None:
    st.session_state.pop("manual_sample", None)
    st.session_state.pop("manual_sample_label", None)
    st.session_state.manual_selected_date = now.date()
    st.session_state.manual_selected_hour = now.floor("h").time()
    st.session_state.manual_revision = st.session_state.get("manual_revision", 0) + 1


def weather_fields(bounds: dict, sample: dict | None, revision: int) -> dict:
    readings = {}
    for column, (heading, fields) in zip(st.columns(3), GROUPS.items()):
        with column:
            st.markdown(f"**{heading}**")
            for key, label in fields.items():
                _, unit = HOURLY_FIELDS[key]
                low, high = bounds[key]
                readings[key] = st.number_input(
                    f"{label} ({unit})", min_value=low, max_value=high,
                    value=float(sample["readings"][-1][key]) if sample else None,
                    step=0.1, format="%.1f", placeholder="Enter reading", key=f"manual-{revision}-{key}",
                )
    return readings


def previous_weather_fields(bounds: dict, sample: dict | None, revision: int) -> pd.DataFrame:
    rows = sample["readings"][:3] if sample else [{} for _ in HISTORY_INDEX]
    values = pd.DataFrame(rows, columns=list(HISTORY), index=HISTORY_INDEX, dtype=float)
    columns = {key: st.column_config.NumberColumn(
        f"{label} ({HOURLY_FIELDS[key][1]})", min_value=bounds[key][0], max_value=bounds[key][1],
        step=0.1, format="%.1f",
    ) for key, label in HISTORY.items()}
    return st.data_editor(values, column_config=columns, disabled=["_index"], hide_index=False,
                          num_rows="fixed", key=f"manual-history-{revision}", width="stretch")


def submit_prediction(location: Location, selected_at: pd.Timestamp, readings: dict, previous: pd.DataFrame) -> None:
    row = make_manual_row(location, selected_at, readings, previous)
    package = load_model()
    risk = predict_rain(package, row)
    predictions, issues = score_comparison(row, package, risk)
    st.session_state.manual_prediction = PredictionSnapshot(
        location, None, selected_at, "Manual weather inputs", row, risk, pd.Timestamp.now(tz=TIMEZONE),
    )
    st.session_state.manual_comparison_result = (predictions, issues)


def show_manual_prediction(default: Location, now: pd.Timestamp) -> None:
    with st.container(key="laundry-planner"):
        st.subheader("Manual Rainfall Prediction")
        st.caption("Enter weather readings for one hour and the three hours before it. You can start with a dataset example.")
        try:
            metadata = read_examples()
            bounds = metadata["observed_bounds"]
            examples = metadata["examples"]
        except (OSError, ValueError, KeyError):
            st.error("The manual input ranges and dataset samples could not be loaded.")
            return

        revision = st.session_state.get("manual_revision", 0)
        location_column, date_column, time_column = st.columns(3)
        with location_column:
            preferred = st.session_state.get("manual_selected_location", default)
            location = st.selectbox("Manual location", LOCATIONS, index=LOCATIONS.index(preferred),
                                    format_func=lambda item: item.name, key="manual-location")
            st.session_state.manual_selected_location = location
        with date_column:
            day = st.date_input("Date", value=st.session_state.get("manual_selected_date", now.date()),
                                format="DD/MM/YYYY", key=f"manual-date-{revision}")
            st.session_state.manual_selected_date = day
        with time_column:
            default_hour = st.session_state.get("manual_selected_hour", now.floor("h").time())
            hour = st.selectbox("Time (MYT)", HOURS, index=HOURS.index(default_hour),
                                format_func=lambda slot: f"{slot:%H:%M}", key=f"manual-hour-{revision}")
            st.session_state.manual_selected_hour = hour

        sample_button, reset_button, _ = st.columns([1, 1, 1.5])
        with sample_button:
            st.button("Load Sample Data", on_click=load_sample, args=(examples, default), width="stretch")
        with reset_button:
            st.button("Reset Inputs", on_click=reset_inputs, args=(now,), width="stretch")
        sample = st.session_state.get("manual_sample")
        if sample is not None:
            st.caption(f"Loaded dataset example · {st.session_state.manual_sample_label}. All readings are editable.")

        with st.form("manual-rainfall", border=False):
            readings = weather_fields(bounds, sample, revision)
            with st.expander("Advanced Weather Inputs"):
                st.caption("Enter the three consecutive hours before the selected time, oldest first. "
                           "Lags, rolling statistics, weather changes, dew point depression and month features are calculated automatically.")
                previous = previous_weather_fields(bounds, sample, revision)
                st.caption("Rainfall features use the preceding hours. Rainfall entered for the selected hour is recorded separately.")
                derived = st.empty()
            submitted = st.form_submit_button("Predict Rainfall", type="primary", disabled=day is None or hour is None)

        if submitted:
            selected_at = pd.Timestamp(datetime.combine(day, hour), tz=TIMEZONE)
            try:
                with st.spinner("Scoring the manual readings…"):
                    submit_prediction(location, selected_at, readings, previous)
            except (FeatureError, ModelError) as exc:
                st.error(str(exc))

        result = st.session_state.get("manual_prediction")
        if result is not None:
            with derived.container():
                st.caption("Features calculated for the last manual prediction")
                calculated = result.row.loc[:, ENGINEERED].iloc[0].rename("Value").rename_axis("Feature")
                st.dataframe(calculated.reset_index(), hide_index=True, height=230)
            details, illustration = st.columns([1, 1.8], gap="medium", vertical_alignment="center")
            with details:
                st.markdown(f"**Last manual prediction** · {result.location.name} · {result.selected_at:%d %b %Y, %H:%M} MYT")
                show_risk(result)
                st.page_link("prediction_comparison.py", label="Compare model results", icon=":material/compare:")
            with illustration:
                show_recommendation(scene_for(result, now), key="manual-laundry-recommendation")
