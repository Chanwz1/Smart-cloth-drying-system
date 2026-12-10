"""Fetch and validate current and hourly Open-Meteo weather data."""

from dataclasses import dataclass, replace
from datetime import date, timedelta
from math import isfinite

import pandas as pd
import requests
import streamlit as st

from config import (
    CURRENT_FIELDS, FORECAST_URL, HISTORY_HOURS, HOURLY_FIELDS, LOCATIONS, TIMEZONE,
    WEATHER_CACHE_SECONDS, Location,
)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FIRST_WEATHER_DATE = date(2015, 1, 1)
FORECAST_DAYS = 7
RECENT_DAYS = 7
CURRENT_SOURCE = "Current weather · Open-Meteo"
RECENT_SOURCE = "Historical · Open-Meteo past weather estimates"
ARCHIVE_SOURCE = "Historical · Open-Meteo ERA5 archive"
FUTURE_SOURCE = "Future forecast · Open-Meteo"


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


def parse_weather(payload: dict, fetched_at: pd.Timestamp, *, through: pd.Timestamp | None = None,
                  hourly_fields: dict = HOURLY_FIELDS) -> Weather:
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
        for key, (header, unit) in hourly_fields.items():
            if units.get(key) != unit or not isinstance(hourly[key], list):
                raise ValueError(f"Invalid hourly field: {key}")
            values = pd.to_numeric(pd.Series(hourly[key], dtype=object), errors="coerce")
            columns[header] = values.where(values.abs().lt(float("inf"))).to_numpy()
        frame = pd.DataFrame(columns, index=hours).sort_index()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise WeatherError("Open-Meteo returned unexpected hourly data or units.") from exc

    cutoff = fetched_at.floor("h") if through is None else through
    frame = frame.loc[frame.index <= cutoff]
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
        if current_at is not None and (key == "is_day" or str(current_units.get(key)).lower() == unit.lower())
    }
    interval = _number(current.get("interval"))
    interval_minutes = int(interval / 60) if interval and interval >= 60 else None
    return Weather(frame, readings, current_at, interval_minutes, fetched_at)


def _request_payload(url: str, latitude: float | str, longitude: float | str, window: dict) -> dict | list:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "hourly": ",".join(HOURLY_FIELDS),
        **window,
    }
    try:
        response = requests.get(url, params=params, timeout=(5, 15))
        response.raise_for_status()
        return response.json()
    except requests.Timeout as exc:
        raise WeatherError("Open-Meteo took too long to respond. Try again.") from exc
    except (requests.RequestException, ValueError) as exc:
        raise WeatherError("Could not load Open-Meteo weather for the requested time. Try again.") from exc


def _request_weather(location: Location, url: str, window: dict, *, through: pd.Timestamp | None = None) -> Weather:
    payload = _request_payload(url, location.latitude, location.longitude, window)
    return parse_weather(payload, pd.Timestamp.now(tz=TIMEZONE), through=through)


def fetch_weather_batch(hour: pd.Timestamp, *, past_hours: int, include_current: bool = False,
                        hourly_fields: dict = HOURLY_FIELDS) -> dict[Location, Weather | str]:
    """Request the same hourly window for the seven locations in one call."""
    window = {"past_hours": past_hours, "forecast_hours": 1}
    if include_current:
        window["current"] = ",".join(CURRENT_FIELDS)
    return _request_weather_batch(FORECAST_URL, window, hour, hourly_fields)


def fetch_weather_range_batch(start: pd.Timestamp, end: pd.Timestamp, *, archived: bool,
                              hourly_fields: dict) -> dict[Location, Weather | str]:
    """Request an explicit past window for Weather Trends."""
    if archived:
        window = {"start_date": start.date().isoformat(), "end_date": end.date().isoformat(), "models": "era5"}
        return _request_weather_batch(ARCHIVE_URL, window, end, hourly_fields)
    window = {"start_hour": start.strftime("%Y-%m-%dT%H:%M"), "end_hour": end.strftime("%Y-%m-%dT%H:%M")}
    return _request_weather_batch(FORECAST_URL, window, end, hourly_fields)


def _request_weather_batch(url: str, window: dict, hour: pd.Timestamp,
                           hourly_fields: dict) -> dict[Location, Weather | str]:
    latitudes = ",".join(str(location.latitude) for location in LOCATIONS)
    longitudes = ",".join(str(location.longitude) for location in LOCATIONS)
    payload = _request_payload(url, latitudes, longitudes, {**window, "hourly": ",".join(hourly_fields)})
    if not isinstance(payload, list) or len(payload) != len(LOCATIONS):
        raise WeatherError("Open-Meteo returned an incomplete response for the seven locations.")

    fetched_at = pd.Timestamp.now(tz=TIMEZONE)
    through = min(hour, fetched_at.floor("h"))
    weather = {}
    for location, result in zip(LOCATIONS, payload, strict=True):
        try:
            weather[location] = parse_weather(result, fetched_at, through=through, hourly_fields=hourly_fields)
        except WeatherError as exc:
            weather[location] = str(exc)
    return weather


@st.cache_data(ttl=WEATHER_CACHE_SECONDS, max_entries=2, show_spinner=False)
def _fetch_current_batch(cache_hour: pd.Timestamp) -> dict[Location, Weather | str]:
    # The hour in the cache key prevents a snapshot crossing into a new hour.
    return fetch_weather_batch(cache_hour, past_hours=HISTORY_HOURS, include_current=True)


def fetch_weather(location: Location, cache_hour: pd.Timestamp, *, refresh: bool = False) -> Weather:
    """Get a city's current and recent weather from the shared seven-city batch."""
    if location not in LOCATIONS:
        raise WeatherError("Select one of the seven supported weather locations.")
    if refresh:
        _fetch_current_batch.clear(cache_hour)
    result = _fetch_current_batch(cache_hour)[location]
    if isinstance(result, str):
        raise WeatherError(result)
    return result


@st.cache_data(ttl=WEATHER_CACHE_SECONDS, max_entries=14, show_spinner=False)
def _forecast_window(location: Location, cache_hour: pd.Timestamp) -> Weather:
    # One additional past day supplies the lag window at the recent/archive boundary.
    end = cache_hour.normalize() + pd.Timedelta(days=FORECAST_DAYS - 1, hours=23)
    return _request_weather(location, FORECAST_URL, {
        "past_days": RECENT_DAYS + 1, "forecast_days": FORECAST_DAYS,
    }, through=end)


@st.cache_data(ttl=86400, max_entries=48, show_spinner=False)
def _archive_day(location: Location, day: date) -> Weather:
    end = pd.Timestamp(day, tz=TIMEZONE) + pd.Timedelta(hours=23)
    return _request_weather(location, ARCHIVE_URL, {
        "start_date": (day - timedelta(days=1)).isoformat(), "end_date": day.isoformat(), "models": "era5",
    }, through=end)


def selectable_dates(today: date) -> tuple[date, date]:
    return FIRST_WEATHER_DATE, today + timedelta(days=FORECAST_DAYS - 1)


def fetch_historical_weather(location: Location, selected: pd.Timestamp, now: pd.Timestamp) -> tuple[Weather, str]:
    """Load past weather through the selected hour, using recent estimates or ERA5."""
    if selected >= now.floor("h"):
        raise WeatherError("Historical weather requires an hour before the current weather period.")
    if selected.date() < now.date() - timedelta(days=RECENT_DAYS):
        weather, source = _archive_day(location, selected.date()), ARCHIVE_SOURCE
    else:
        weather, source = _forecast_window(location, now.floor("h")), RECENT_SOURCE
    return replace(weather, hourly=weather.hourly.loc[:selected]), source


def fetch_selected_weather(location: Location, selected: pd.Timestamp, now: pd.Timestamp) -> tuple[Weather, str]:
    """Return the selected hour and earlier source readings without later data."""
    anchor, current_hour = selected.floor("h"), now.floor("h")
    first, last = selectable_dates(now.date())
    if not first <= anchor.date() <= last:
        raise WeatherError(f"Select a date from {first:%d %b %Y} to {last:%d %b %Y}.")
    if anchor == current_hour:
        weather, source = fetch_weather(location, current_hour), CURRENT_SOURCE
    elif anchor < current_hour:
        weather, source = fetch_historical_weather(location, anchor, now)
    else:
        weather, source = _forecast_window(location, current_hour), FUTURE_SOURCE

    hourly = weather.hourly.loc[:anchor]
    if anchor not in hourly.index:
        raise WeatherError("Open-Meteo has no weather reading for that hour. Choose a different time.")
    return replace(weather, hourly=hourly), source
