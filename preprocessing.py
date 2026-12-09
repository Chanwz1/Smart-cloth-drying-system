"""Reconstruct the notebook's precomputed features for one location."""

import numpy as np
import pandas as pd

from config import FEATURES, HOURLY_FIELDS, LOCATIONS


class FeatureError(ValueError):
    """The weather history is insufficient for an hourly prediction."""


TEMPERATURE = "temperature_2m (°C)"
HUMIDITY = "relative_humidity_2m (%)"
PRESSURE = "surface_pressure (hPa)"
CLOUD = "cloud_cover (%)"
RAIN = "rain (mm)"
WIND = "wind_speed_10m (km/h)"
RAW_COLUMNS = [header for header, _ in HOURLY_FIELDS.values()]


def engineer_features(hourly: pd.DataFrame, location_id: int) -> pd.DataFrame:
    """Build a time-indexed feature frame from CSV-shaped hourly weather."""
    if location_id not in {location.id for location in LOCATIONS}:
        raise FeatureError("Unknown location ID.")
    if hourly.empty or not isinstance(hourly.index, pd.DatetimeIndex):
        raise FeatureError("Hourly weather needs a timestamp index.")
    if hourly.index.has_duplicates or not hourly.index.equals(hourly.index.floor("h")):
        raise FeatureError("Weather timestamps must be unique and on the hour.")
    if not set(RAW_COLUMNS).issubset(hourly.columns):
        raise FeatureError("Hourly weather is missing required columns.")

    # Represent gaps as NaN so shifts always refer to elapsed hours.
    features = hourly[RAW_COLUMNS].sort_index().asfreq("h").astype(float)
    features["location_id"] = location_id
    features["dew_point_depression"] = features[TEMPERATURE] - features["dew_point_2m (°C)"]

    for name, column in {
        "pressure": PRESSURE, "temperature": TEMPERATURE, "cloud_cover": CLOUD,
        "humidity": HUMIDITY, "wind_speed": WIND,
    }.items():
        for hours in (1, 3):
            features[f"{name}_change_{hours}h"] = features[column].diff(hours)

    for hours in (1, 2, 3):
        features[f"rain_lag_{hours}h"] = features[RAIN].shift(hours)
    # The three-hour window ends at t-1. Pressure uses sample standard deviation.
    previous = features[[RAIN, HUMIDITY, PRESSURE]].shift(1).rolling(3)
    features["rain_sum_previous_3h"] = previous[RAIN].sum()
    features["humidity_mean_previous_3h"] = previous[HUMIDITY].mean()
    features["pressure_std_previous_3h"] = previous[PRESSURE].std(ddof=1)

    month_angle = 2 * np.pi * (features.index.month - 1) / 12
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)

    # The notebook applies these bounds after loading the precomputed columns.
    bounded_percentages = [HUMIDITY, CLOUD, "cloud_cover_low (%)", "cloud_cover_mid (%)", "cloud_cover_high (%)"]
    features[bounded_percentages] = features[bounded_percentages].clip(0, 100)
    return features[list(FEATURES)]


def current_features(hourly: pd.DataFrame, location_id: int, timestamp: pd.Timestamp) -> pd.DataFrame:
    """Use only the current hourly row and its three preceding hours."""
    anchor = timestamp.floor("h")
    window = pd.date_range(end=anchor, periods=4, freq="h")
    if not set(RAW_COLUMNS).issubset(hourly.columns):
        raise FeatureError("Hourly weather is missing required columns.")
    if not window.isin(hourly.index).all():
        raise FeatureError("The current hour and three preceding hours are required for a prediction.")
    history = hourly.loc[window, RAW_COLUMNS]
    if history.isna().all(axis=1).any():
        raise FeatureError("One or more of the required hours have no weather readings.")
    return engineer_features(history, location_id).loc[[anchor]]
