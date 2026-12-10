"""Shared locations, API settings and the notebook's weather schema."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TIMEZONE = "Asia/Kuala_Lumpur"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TREND_HOURS = 24
HISTORY_HOURS = TREND_HOURS + 3
WEATHER_CACHE_SECONDS = 300
MODEL_FILENAME = "Assignment_Final_best_model.joblib"
RECOMMENDED_MODEL = "LightGBM"
NOTEBOOK_OUTPUT = ROOT / "Assignment_Final_outputs_v2"
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "LightGBM": "lightgbm.joblib",
    "MLP": "mlp.joblib",
}
MODEL_LABELS = {name: "Multi-Layer Perceptron (MLP)" if name == "MLP" else name for name in MODEL_FILES}
TAB10 = (
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
)


@dataclass(frozen=True)
class Location:
    id: int
    name: str
    latitude: float
    longitude: float


# Locations use representative city coordinates. Penang is represented by George Town.
LOCATIONS = (
    Location(0, "Kuala Lumpur", 3.1390, 101.6869),
    Location(1, "Johor Bahru", 1.4927, 103.7414),
    Location(2, "Penang", 5.4141, 100.3288),
    Location(3, "Kota Bharu", 6.1254, 102.2381),
    Location(4, "Kuantan", 3.8077, 103.3260),
    Location(5, "Kota Kinabalu", 5.9804, 116.0735),
    Location(6, "Kuching", 1.5533, 110.3592),
)

# Maps Open-Meteo keys to the exact CSV headers and expected units.
HOURLY_FIELDS = {
    "temperature_2m": ("temperature_2m (°C)", "°C"),
    "relative_humidity_2m": ("relative_humidity_2m (%)", "%"),
    "dew_point_2m": ("dew_point_2m (°C)", "°C"),
    "surface_pressure": ("surface_pressure (hPa)", "hPa"),
    "cloud_cover": ("cloud_cover (%)", "%"),
    "cloud_cover_low": ("cloud_cover_low (%)", "%"),
    "cloud_cover_mid": ("cloud_cover_mid (%)", "%"),
    "cloud_cover_high": ("cloud_cover_high (%)", "%"),
    "wind_speed_10m": ("wind_speed_10m (km/h)", "km/h"),
    "wind_gusts_10m": ("wind_gusts_10m (km/h)", "km/h"),
    "shortwave_radiation": ("shortwave_radiation (W/m²)", "W/m²"),
    "rain": ("rain (mm)", "mm"),
}

CURRENT_FIELDS = {
    "temperature_2m": "°C",
    "relative_humidity_2m": "%",
    "wind_speed_10m": "km/h",
    "cloud_cover": "%",
    "surface_pressure": "hPa",
    "rain": "mm",
    "showers": "mm",
    "weather_code": "wmo code",
    "is_day": "",
}

FEATURES = (
    "location_id",
    *(header for key, (header, _) in HOURLY_FIELDS.items() if key != "rain"),
    "dew_point_depression",
    "pressure_change_1h", "pressure_change_3h",
    "temperature_change_1h", "temperature_change_3h",
    "cloud_cover_change_1h", "cloud_cover_change_3h",
    "humidity_change_1h", "humidity_change_3h",
    "wind_speed_change_1h", "wind_speed_change_3h",
    "rain_lag_1h", "rain_lag_2h", "rain_lag_3h",
    "rain_sum_previous_3h", "humidity_mean_previous_3h", "pressure_std_previous_3h",
    "month_sin", "month_cos",
)
