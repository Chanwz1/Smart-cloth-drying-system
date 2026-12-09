"""Fetch and validate current and hourly Open-Meteo weather data."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd
import requests
import streamlit as st

from config import (
    CURRENT_FIELDS, FORECAST_URL, HISTORY_HOURS, HOURLY_FIELDS, TIMEZONE,
    WEATHER_CACHE_SECONDS, Location,
)


class WeatherError(RuntimeError):
    """Weather could not be retrieved or safely interpreted."""


@dataclass(frozen=True)
class Weather:
    hourly: pd.DataFrame
    current: dict[str, float | None]
    current_at: pd.Timestamp | None
    current_interval_minutes: int | None
    fetched_at: pd.Timestamp

    @property
    def current_rain(self) -> float | None:
        rain, showers = self.current.get("rain"), self.current.get("showers")
        return rain + showers if rain is not None and showers is not None else None

    @property
    def reports_rain(self) -> bool:
        return any((self.current.get(key) or 0) > 0 for key in ("rain", "showers"))


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def parse_weather(payload: dict, fetched_at: pd.Timestamp) -> Weather:
    """Convert the API response to local timestamps and CSV column names."""
    try:
        if payload["utc_offset_seconds"] != 8 * 3600:
            raise ValueError("Unexpected timezone offset")
        hourly = payload["hourly"]
        units = payload["hourly_units"]
        hours = pd.DatetimeIndex(pd.to_datetime(hourly["time"])).tz_localize(TIMEZONE)
        if hours.hasnans or hours.has_duplicates or not hours.equals(hours.floor("h")):
            raise ValueError("Invalid hourly timestamps")
        columns = {}
        for key, (header, unit) in HOURLY_FIELDS.items():
            if units.get(key) != unit or not isinstance(hourly[key], list):
                raise ValueError(f"Invalid hourly field: {key}")
            values = pd.to_numeric(pd.Series(hourly[key], dtype=object), errors="coerce")
            columns[header] = values.where(values.abs().lt(float("inf"))).to_numpy()
        frame = pd.DataFrame(columns, index=hours).sort_index()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise WeatherError("Open-Meteo returned unexpected hourly data or units.") from exc

    frame = frame.loc[frame.index <= fetched_at.floor("h")]
    if frame.empty or frame.isna().all().all():
        raise WeatherError("Open-Meteo returned no usable recent hourly weather.")

    current = payload.get("current")
    current_units = payload.get("current_units")
    current = current if isinstance(current, dict) else {}
    current_units = current_units if isinstance(current_units, dict) else {}
    try:
        current_at = pd.Timestamp(current["time"]).tz_localize(TIMEZONE)
        if pd.isna(current_at) or current_at > fetched_at:
            current_at = None
    except (KeyError, TypeError, ValueError):
        current_at = None
    readings = {
        key: _number(current.get(key))
        for key, unit in CURRENT_FIELDS.items()
        if current_at is not None and (key == "is_day" or current_units.get(key) == unit)
    }
    interval = _number(current.get("interval"))
    interval_minutes = int(interval / 60) if interval and interval >= 60 else None
    return Weather(frame, readings, current_at, interval_minutes, fetched_at)


@st.cache_data(ttl=WEATHER_CACHE_SECONDS, max_entries=14, show_spinner=False)
def fetch_weather(location: Location, cache_hour: pd.Timestamp) -> Weather:
    # The hour is part of the cache key so an old snapshot does not cross into a new hour.
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "current": ",".join(CURRENT_FIELDS),
        "hourly": ",".join(HOURLY_FIELDS),
        "past_hours": HISTORY_HOURS,
        "forecast_hours": 1,
    }
    try:
        response = requests.get(FORECAST_URL, params=params, timeout=(5, 15))
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        raise WeatherError("Open-Meteo took too long to respond. Refresh to try again.") from exc
    except (requests.RequestException, ValueError) as exc:
        raise WeatherError("Could not load Open-Meteo weather. Refresh to try again.") from exc
    return parse_weather(payload, pd.Timestamp.now(tz=TIMEZONE))
