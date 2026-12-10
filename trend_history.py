"""Load and reuse hourly data windows for Weather Trends."""

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from config import HOURLY_FIELDS, TIMEZONE, WEATHER_CACHE_SECONDS, Location
from weather_api import Weather, WeatherError, fetch_weather_batch, fetch_weather_range_batch

TREND_FIELDS = {key: HOURLY_FIELDS[key] for key in
                ("temperature_2m", "relative_humidity_2m", "rain", "cloud_cover", "wind_speed_10m")}
RECENT_HOURS = 7 * 24
HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class WeatherWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    weather: dict[Location, Weather | str]

    @property
    def updated_at(self) -> pd.Timestamp:
        return max(data.fetched_at for data in self.weather.values() if isinstance(data, Weather))


def weather_window(start: pd.Timestamp, end: pd.Timestamp, weather: dict[Location, Weather | str]) -> WeatherWindow:
    if not any(isinstance(data, Weather) for data in weather.values()):
        raise WeatherError("Open-Meteo returned no usable weather for the selected period.")
    return WeatherWindow(start, end, weather)


@st.cache_data(ttl=WEATHER_CACHE_SECONDS, max_entries=1, show_spinner="Loading recent weather…")
def load_recent_trends() -> WeatherWindow:
    end = pd.Timestamp.now(tz=TIMEZONE).floor("h")
    weather = fetch_weather_batch(end, past_hours=RECENT_HOURS - 1, hourly_fields=TREND_FIELDS)
    return weather_window(end - (RECENT_HOURS - 1) * HOUR, end, weather)


@st.cache_data(ttl=WEATHER_CACHE_SECONDS, max_entries=32, show_spinner=False)
def load_trend_range(start: pd.Timestamp, end: pd.Timestamp, archived: bool) -> WeatherWindow:
    weather = fetch_weather_range_batch(start, end, archived=archived, hourly_fields=TREND_FIELDS)
    return weather_window(start, end, weather)


def missing_ranges(start: pd.Timestamp, end: pd.Timestamp, windows: list[WeatherWindow]):
    """Yield only uncovered hours, including gaps between saved windows."""
    cursor = start
    for window in sorted(windows, key=lambda item: item.start):
        if window.end < cursor:
            continue
        if window.start > end:
            break
        if window.start > cursor:
            yield cursor, window.start - HOUR
        cursor = max(cursor, window.end + HOUR)
        if cursor > end:
            return
    if cursor <= end:
        yield cursor, end


def source_ranges(start: pd.Timestamp, end: pd.Timestamp, now: pd.Timestamp):
    # The forecast endpoint accepts recent past hours. Use ERA5 beyond its past-day window.
    boundary = now.normalize() - pd.Timedelta(days=91)
    if start < boundary:
        archive_end = min(end, boundary - HOUR)
        yield start.normalize(), archive_end.normalize() + 23 * HOUR, True
    if end >= boundary:
        yield max(start, boundary), end, False


def hourly_readings(location: Location, start: pd.Timestamp, end: pd.Timestamp,
                    windows: list[WeatherWindow]) -> pd.DataFrame | None:
    # On partial API failures, keep any previously loaded readings for the same city and hour.
    readings = []
    for window in windows:
        if window.start <= end and window.end >= start and isinstance(weather := window.weather.get(location), Weather):
            hourly = weather.hourly.loc[start:end]
            if not hourly.empty:
                readings.append(hourly)
    if not readings:
        return None
    hourly = readings[0] if len(readings) == 1 else pd.concat(readings).groupby(level=0).last()
    return hourly.reindex(pd.date_range(start, end, freq="h")) if hourly.notna().any(axis=None) else None
