"""Recent Open-Meteo readings, separated from the prediction dashboard."""

from datetime import date, datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import LOCATIONS, TIMEZONE, TREND_HOURS, WEATHER_CACHE_SECONDS, Location
from preprocessing import CLOUD, HUMIDITY, RAIN, TEMPERATURE, WIND
from trend_history import HOUR, hourly_readings, load_recent_trends, load_trend_range, missing_ranges, source_ranges
from weather_api import WeatherError

TRENDS = (
    (TEMPERATURE, "Temperature", "°C", "#d47739"),
    (HUMIDITY, "Relative humidity", "%", "#257bb8"),
    (RAIN, "Rainfall", "mm", "#4293d9"),
    (CLOUD, "Cloud cover", "%", "#627da6"),
    (WIND, "Wind speed", "km/h", "#268780"),
)
TREND_COLUMNS = [column for column, *_ in TRENDS]
RANGES = {"Last 6 hours": 6, "Last 12 hours": 12, "Last 24 hours": TREND_HOURS, "Last 3 days": 72, "Last 7 days": 168}
CUSTOM = "Custom Range"


def custom_dates(now: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    defaults = (now - (TREND_HOURS - 1) * HOUR, now)
    points = []
    columns = st.columns(4)
    for label, default, date_column, time_column in zip(("Start", "End"), defaults, columns[::2], columns[1::2]):
        saved = st.session_state.get(f"trends_custom_{label}", default)
        with date_column:
            day = st.date_input(f"{label} date", value=saved.date(), min_value=date(1940, 1, 1),
                                max_value=now.date(), format="DD/MM/YYYY")
        with time_column:
            clock = st.time_input(f"{label} time (MYT)", value=saved.time(), step=3600)
        if day is not None and clock is not None:
            point = pd.Timestamp(datetime.combine(day, clock), tz=TIMEZONE)
            st.session_state[f"trends_custom_{label}"] = point
            points.append(point)
    if len(points) == 2 and points[0].ceil("h") <= points[1].floor("h") <= now:
        return points[0].ceil("h"), points[1].floor("h")
    st.warning("Choose a range containing at least one past or current hourly reading in Malaysia Time.")
    return None


def resolve_range(now: pd.Timestamp, preset: int | None, selected: tuple[pd.Timestamp, pd.Timestamp],
                  refresh: bool) -> tuple[pd.Timestamp, pd.Timestamp]:
    windows = st.session_state.setdefault("trends_windows", [])
    recent = st.session_state.get("trends_recent")
    if recent is None or (preset is not None and (refresh or now - recent.updated_at >= pd.Timedelta(seconds=WEATHER_CACHE_SECONDS))):
        try:
            if refresh and preset is not None:
                load_recent_trends.clear()
            updated = load_recent_trends()
            if recent is None or updated.updated_at > recent.updated_at:
                windows.append(updated)
            st.session_state.trends_recent = recent = updated
        except WeatherError as exc:
            st.warning(str(exc))
    if preset is not None:
        end = recent.end if recent else now.floor("h")
        return end - (preset - 1) * HOUR, end

    start, end = selected
    gaps = [(start, end)] if refresh else list(missing_ranges(start, end, windows))
    if gaps:
        with st.spinner("Loading weather for the selected period…"):
            for first, last in gaps:
                for lower, upper, archived in source_ranges(first, last, now):
                    try:
                        if refresh:
                            load_trend_range.clear(lower, upper, archived)
                        windows.append(load_trend_range(lower, upper, archived))
                    except WeatherError as exc:
                        st.warning(str(exc))
    return selected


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


def show_location(location: Location, recent: pd.DataFrame | None) -> None:
    st.subheader(location.name)
    if recent is None:
        st.warning(f"No weather readings are available for {location.name} in this period.")
        return

    end = recent.index[-1]
    st.caption(f"{len(recent)} hours ending {end:%d %b %Y, %H:%M} MYT · Open-Meteo")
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
    now = pd.Timestamp.now(tz=TIMEZONE)
    selector, actions = st.columns([1, 3], vertical_alignment="bottom")
    choices = [*RANGES, CUSTOM]
    with selector:
        preferred = st.session_state.get("trends_range_choice", "Last 24 hours")
        choice = st.selectbox("Time range", choices, index=choices.index(preferred), key="trends-time-range")
        st.session_state.trends_range_choice = choice
    with actions:
        refresh = st.button("Refresh Data", icon=":material/refresh:", width="content")
    hour = now.floor("h")
    selected = custom_dates(hour) if choice == CUSTOM else (hour - (RANGES[choice] - 1) * HOUR, hour)
    if selected is not None:
        selected = resolve_range(now, RANGES.get(choice), selected, refresh)
    windows = st.session_state.get("trends_windows", [])
    readings = {}
    showing_previous = False
    if selected is not None:
        readings = {city: hourly_readings(city, *selected, windows) for city in LOCATIONS}
    if any(frame is not None for frame in readings.values()):
        st.session_state.trends_last_display = selected
    elif previous := st.session_state.get("trends_last_display"):
        selected = previous
        readings = {city: hourly_readings(city, *previous, windows) for city in LOCATIONS}
        showing_previous = True
    if selected is not None:
        timestamps = [window.updated_at for window in windows if window.start <= selected[1] and window.end >= selected[0]]
        if timestamps:
            note = " · showing the previous range" if showing_previous else ""
            st.caption(f"Last updated {max(timestamps):%d %b %Y, %H:%M:%S} MYT{note}")
    for index, location in enumerate(LOCATIONS):
        if index:
            st.divider()
        with st.container(key=f"weather-trends-{location.id}"):
            show_location(location, readings.get(location))


if __name__ == "__main__":
    main()
