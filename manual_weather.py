"""Exact weather windows used to prefill Manual Prediction."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import weather_api
from config import HOURLY_FIELDS, ROOT, Location
from preprocessing import RAW_COLUMNS

HISTORY_FIELDS = ("temperature_2m", "relative_humidity_2m", "cloud_cover", "wind_speed_10m", "surface_pressure", "rain")
HISTORY_COLUMNS = [HOURLY_FIELDS[key][0] for key in HISTORY_FIELDS]
CSV_PATHS = (ROOT / "malaysia_weather_last_v2.csv", ROOT / "malaysia_weather_last_v2(1).csv")


@dataclass(frozen=True)
class ManualWeather:
    readings: list[dict] | None = None
    source: str = ""
    message: str = ""
    unavailable: bool = False
    rain_now: bool = False


def selection_period(selected: pd.Timestamp | None, now: pd.Timestamp) -> str:
    if selected is None:
        return "undated"
    if selected > now:
        return "future"
    return "current" if selected == now.floor("h") else "historical"


@lru_cache(maxsize=1)
def read_dataset(path: Path, _modified_ns: int) -> pd.DataFrame:
    """Keep one indexed copy of the raw dataset columns for exact lookups."""
    data = pd.read_csv(path, usecols=["location_id", "time", *RAW_COLUMNS], parse_dates=["time"])
    indexed = data.set_index(["location_id", "time"]).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("The weather dataset has duplicate rows for a location and time.")
    return indexed


def exact_window(hourly: pd.DataFrame, selected: pd.Timestamp) -> list[dict] | None:
    """Validate the full target row and only the required fields of the three lag rows."""
    hours = pd.date_range(end=selected, periods=4, freq="h")
    window = hourly.reindex(hours)
    preceding = window.iloc[:3][HISTORY_COLUMNS]
    selected_row = window.iloc[-1][RAW_COLUMNS]
    if not np.isfinite(preceding.to_numpy(dtype=float)).all() or not np.isfinite(selected_row.to_numpy(dtype=float)).all():
        return None
    by_key = {header: key for key, (header, _) in HOURLY_FIELDS.items()}
    return [*preceding.rename(columns=by_key).to_dict("records"), selected_row.rename(index=by_key).to_dict()]


def dataset_window(location: Location, selected: pd.Timestamp) -> list[dict] | None:
    for path in CSV_PATHS:
        if path.is_file():
            try:
                hourly = read_dataset(path, path.stat().st_mtime_ns).loc[location.id]
                lookup = selected.tz_localize(None) if hourly.index.tz is None else selected.tz_convert(hourly.index.tz)
                if (readings := exact_window(hourly, lookup)) is not None:
                    return readings
            except (OSError, KeyError, ValueError, AttributeError, TypeError):
                continue
    return None


def load_weather(location: Location, selected: pd.Timestamp | None, now: pd.Timestamp, period: str) -> ManualWeather:
    if period == "undated":
        return ManualWeather(message="Select a date and time to load weather or enter a scenario.")
    if period == "future":
        return ManualWeather(message="Enter your expected weather conditions for the selected time.")

    historical = period == "historical"
    if historical:
        readings = dataset_window(location, selected)
        if readings is not None:
            return ManualWeather(readings, "Historical dataset CSV", "Historical weather data — Read only.")
    try:
        if historical:
            weather, source = weather_api.fetch_historical_weather(location, selected, now)
        else:
            weather, source = weather_api.fetch_weather(location, selected), "Open-Meteo current hourly weather"
        readings = exact_window(weather.hourly, selected)
    except weather_api.WeatherError:
        readings = None

    if readings is not None:
        message = "Historical weather data — Read only." if historical else "Current weather data — Read only."
        return ManualWeather(readings, source, message, rain_now=not historical and weather.reports_rain)
    label = "Historical weather" if historical else "Current weather"
    return ManualWeather(message=f"{label} is unavailable for this hour or its three preceding hours. Choose another hour or use Reset Inputs to try again.",
                         unavailable=True)
