"""Recent Open-Meteo readings, separated from the prediction dashboard."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import HOURLY_FIELDS, LOCATIONS, TIMEZONE
from preprocessing import CLOUD, HUMIDITY, PRESSURE, RAIN, TEMPERATURE, WIND
from weather_api import Weather, WeatherError, fetch_weather_batch

TRENDS = {
    "Temperature": (TEMPERATURE, "°C", "#d47739"),
    "Relative humidity": (HUMIDITY, "%", "#257bb8"),
    "Rainfall": (RAIN, "mm", "#4293d9"),
    "Cloud cover": (CLOUD, "%", "#627da6"),
    "Wind speed": (WIND, "km/h", "#268780"),
    "Atmospheric pressure": (PRESSURE, "hPa", "#845cab"),
}
TREND_COLUMNS = [column for column, _, _ in TRENDS.values()]
TREND_FIELDS = {key: field for key, field in HOURLY_FIELDS.items() if field[0] in TREND_COLUMNS}
DATE_RANGES = {6: "Last 6 hours", 12: "Last 12 hours", 24: "Last 24 hours", 72: "Last 3 days", 168: "Last 7 days"}
ALL_LOCATIONS = "All Locations"
CITY_COLORS = dict(zip((city.name for city in LOCATIONS),
                       ("#257bb8", "#c66529", "#268780", "#845cab", "#a94859", "#697724", "#536684"), strict=True))


@st.cache_data(ttl=15 * 60, max_entries=1, show_spinner="Loading weather for all seven locations…")
def load_trends() -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp] | str:
    """Fetch once and align all cities to a shared Malaysia Time axis."""
    hour = pd.Timestamp.now(tz=TIMEZONE).floor("h")
    count = max(DATE_RANGES)
    try:
        weather = fetch_weather_batch(hour, past_hours=count - 1, hourly_fields=TREND_FIELDS)
    except WeatherError as exc:
        return str(exc)
    available = {city.name: data for city, data in weather.items() if isinstance(data, Weather)}
    if not available:
        return "Open-Meteo returned no usable weather for the seven locations."
    end = max(data.hourly.index.max() for data in available.values())
    hours = pd.date_range(end=end, periods=count, freq="h")
    readings = {city: data.hourly.reindex(index=hours, columns=TREND_COLUMNS) for city, data in available.items()}
    return readings, end, max(data.fetched_at for data in available.values())


def trend_chart(series: dict[str, pd.Series], title: str, compare: bool) -> go.Figure:
    column, unit, color = TRENDS[title]
    chart = go.Figure()
    for city, values in series.items():
        hover = f"{city}<br>%{{x|%d %b %H:%M}} MYT<br>%{{y:.2f}} {unit}<extra></extra>"
        x = values.index.tz_localize(None)
        if column == RAIN and not compare:
            chart.add_bar(x=x, y=values, name=city, marker_color=color, hovertemplate=hover)
        else:
            chart.add_scatter(x=x, y=values, name=city, mode="lines", connectgaps=False,
                              line={"color": CITY_COLORS[city] if compare else color, "width": 2.4}, hovertemplate=hover)
    chart.update_layout(title={"text": title, "x": .05, "font": {"size": 16}},
                        height=360 if compare else 320, margin={"l": 48, "r": 18, "t": 42, "b": 28},
                        paper_bgcolor="#fff", plot_bgcolor="#fff",
                        xaxis={"tickformat": "%H:%M\n%d %b", "nticks": 6, "showgrid": False},
                        showlegend=compare, legend={"orientation": "h", "y": -.2, "itemclick": "toggle", "itemdoubleclick": "toggleothers"},
                        yaxis={"title": unit, "gridcolor": "#e6eef7", "zeroline": False})
    if column in (CLOUD, HUMIDITY):
        chart.update_yaxes(range=[0, 105])
    elif column in (RAIN, WIND):
        chart.update_yaxes(rangemode="tozero")
    return chart


def main() -> None:
    st.title("Weather Trends")
    prediction = st.session_state.get("current_prediction")
    preferred = prediction.location if prediction else st.session_state.get("forecast_location", LOCATIONS[0])
    cities = list(CITY_COLORS)
    locations = [ALL_LOCATIONS, *cities]
    selector, controls = st.columns([2, 1], vertical_alignment="bottom")
    with selector:
        location = st.selectbox("Location", locations, index=locations.index(preferred.name), key="trends-location")
    with controls:
        refresh = st.button("Refresh Data", icon=":material/refresh:", width="stretch")
    attribute, date_range = st.columns(2)
    with attribute:
        title = st.selectbox("Weather attribute", list(TRENDS), key="trends-attribute")
    with date_range:
        range_options = list(DATE_RANGES)
        hours = st.selectbox("Date range", range_options, index=range_options.index(24),
                             format_func=DATE_RANGES.__getitem__, key="trends-date-range")

    if refresh:
        load_trends.clear()
    batch = load_trends()
    if isinstance(batch, str):
        previous = st.session_state.get("trend_batch")
        if previous is None:
            st.error(batch)
            return
        st.warning(f"{batch} Showing the last successful update.")
        batch = previous
    else:
        st.session_state.trend_batch = batch

    all_readings, end, fetched_at = batch
    st.caption(f"{location} · {DATE_RANGES[hours]} ending {end:%d %b %Y, %H:%M} MYT · "
               f"Last updated {fetched_at:%d %b %Y, %H:%M:%S} MYT · Open-Meteo")
    compare = location == ALL_LOCATIONS
    selected = cities if compare else [location]
    column, _, _ = TRENDS[title]
    series = {}
    for city in selected:
        if city in all_readings:
            values = all_readings[city][column].tail(hours)
            if values.notna().any():
                series[city] = values
    missing = [city for city in selected if city not in series]
    if missing:
        st.warning(f"{title} data unavailable for {', '.join(missing)} in the selected date range.")
    if not series:
        return

    st.plotly_chart(trend_chart(series, title, compare), width="stretch", theme=None, config={"displayModeBar": False})
    with st.expander("Hourly readings"):
        readings = pd.DataFrame(series) if compare else all_readings[location].tail(hours).copy()
        readings.index = readings.index.strftime("%d %b, %H:%M")
        st.dataframe(readings.rename_axis("Time (MYT)"), height=250)


if __name__ == "__main__":
    main()
