"""Verify CSV parity, model inference, API handling, and dashboard flows."""

import json
import os
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from config import CURRENT_FIELDS, FEATURES, HOURLY_FIELDS, LOCATIONS, MODEL_FILES, ROOT, TIMEZONE
from prediction import ModelError, RainPrediction, load_comparison_models, load_model, predict_rain
from preprocessing import FeatureError, RAW_COLUMNS, current_features, engineer_features
from weather_api import WeatherError, fetch_weather, parse_weather

CSV_PATHS = (ROOT / "malaysia_weather_last_v2.csv", ROOT / "malaysia_weather_last_v2(1).csv")


def sample_payload(now):
    hours = pd.date_range(end=now.floor("h") + pd.Timedelta(hours=1), periods=28, freq="h")
    readings = {
        "temperature_2m": 27, "relative_humidity_2m": 84, "dew_point_2m": 24,
        "surface_pressure": 1005, "cloud_cover": 51, "cloud_cover_low": 20,
        "cloud_cover_mid": 18, "cloud_cover_high": 14, "wind_speed_10m": 5,
        "wind_gusts_10m": 9, "shortwave_radiation": 151, "rain": 0.2,
    }
    return {
        "utc_offset_seconds": 28800,
        "hourly": {"time": hours.strftime("%Y-%m-%dT%H:%M").tolist(),
                   **{key: [value] * len(hours) for key, value in readings.items()}},
        "hourly_units": {key: unit for key, (_, unit) in HOURLY_FIELDS.items()},
        "current": {"time": now.isoformat(timespec="minutes")[:16], "interval": 900,
                    **{key: readings[key] for key in CURRENT_FIELDS if key in readings},
                    "showers": 0.1, "is_day": 1},
        "current_units": CURRENT_FIELDS,
    }


class DatasetTests(unittest.TestCase):
    def test_engineered_features_match_entire_csv(self):
        path = next((path for path in CSV_PATHS if path.is_file()), None)
        if path is None:
            self.skipTest("Training CSV is not present")
        fields = [*dict.fromkeys(["location_id", "time", *RAW_COLUMNS, *FEATURES])]
        data = pd.read_csv(path, parse_dates=["time"], usecols=fields)
        self.assertEqual(set(data.location_id), {location.id for location in LOCATIONS})
        for location_id, group in data.groupby("location_id"):
            with self.subTest(location_id=location_id):
                historical = group.set_index("time").sort_index()
                actual = engineer_features(historical, location_id)
                self.assertEqual(tuple(actual.columns), FEATURES)
                np.testing.assert_allclose(actual, historical[list(FEATURES)], rtol=0, atol=1e-9, equal_nan=True)


class WeatherAndModelTests(unittest.TestCase):
    def setUp(self):
        self.now = pd.Timestamp.now(tz=TIMEZONE)
        self.payload = sample_payload(self.now)

    def test_api_parsing_and_time_alignment(self):
        self.payload["hourly"]["temperature_2m"][-1] = 1000
        weather = parse_weather(self.payload, self.now)
        self.assertEqual(weather.hourly.index[-1], self.now.floor("h"))
        self.assertAlmostEqual(weather.current_rain, 0.3)
        features = current_features(weather.hourly, 3, self.now)
        self.assertEqual(features.iloc[0]["location_id"], 3)
        self.assertEqual(features.iloc[0]["temperature_2m (°C)"], 27)
        self.assertAlmostEqual(features.iloc[0]["rain_sum_previous_3h"], 0.6)

    def test_api_rejects_wrong_units_and_handles_network_timeout(self):
        self.payload["hourly_units"]["temperature_2m"] = "°F"
        with self.assertRaises(WeatherError):
            parse_weather(self.payload, self.now)
        # Call the function without its cache to test the request path.
        with patch("weather_api.requests.get", side_effect=requests.Timeout):
            with self.assertRaisesRegex(WeatherError, "too long"):
                fetch_weather.__wrapped__(LOCATIONS[0], self.now.floor("h"))

    def test_missing_hour_and_missing_value_are_distinct(self):
        self.payload["hourly"]["temperature_2m"][-2] = None
        weather = parse_weather(self.payload, self.now)
        row = current_features(weather.hourly, 0, self.now)
        self.assertTrue(pd.isna(row.iloc[0]["temperature_2m (°C)"]))
        with self.assertRaises(FeatureError):
            current_features(weather.hourly.drop(weather.hourly.index[-2]), 0, self.now)

    def test_actual_pipeline_and_classification_threshold(self):
        package = load_model()
        weather = parse_weather(self.payload, self.now)
        features = current_features(weather.hourly, 0, self.now)
        risk = predict_rain(package, features)
        self.assertEqual(risk.probability, package["model"].predict_proba(features)[0, 1])
        self.assertEqual(risk.threshold, package["threshold"])
        self.assertEqual(risk.high_risk, risk.probability >= risk.threshold)
        self.assertTrue(predict_rain({**package, "threshold": risk.probability}, features).high_risk)
        with self.assertRaises(ModelError):
            predict_rain(package, features.loc[:, list(reversed(FEATURES))])

    def test_missing_export(self):
        with patch.dict(os.environ, {"DRYING_MODEL_PATH": "missing-test-model.joblib"}):
            with self.assertRaisesRegex(ModelError, "missing"):
                load_model()


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        # Each AppTest instance owns a new Streamlit component registry.
        sys.modules.pop("laundry_animation", None)

    def test_dashboard_location_refresh_charts_and_rain_warning(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        fetch = Mock(return_value=parse_weather(sample_payload(now), now))
        with patch("weather_api.fetch_weather", fetch), patch("prediction.load_comparison_models", return_value=({}, {})):
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox[0].options, [location.name for location in LOCATIONS])
            self.assertEqual(len(app.get("plotly_chart")), 5)
            self.assertEqual(len(app.get("progress")), 1)
            self.assertEqual(json.loads(app.get("bidi_component")[0].proto.json)["state"], "currently_raining")
            app.selectbox[0].select(LOCATIONS[2]).run(timeout=20)
            self.assertEqual(fetch.call_args.args[0], LOCATIONS[2])
            app.button[0].click().run(timeout=20)
            fetch.clear.assert_called_once_with(*fetch.call_args.args)
            app.button[1].click().run(timeout=20)
            self.assertEqual(fetch.clear.call_count, 2)
            self.assertFalse(app.exception)

    def test_animation_switches_with_model_output_and_current_rain(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        payload = sample_payload(now)
        raining = parse_weather(payload, now)
        payload["current"].update(rain=0, showers=0)
        dry = parse_weather(payload, now)
        low = RainPrediction(0.3, 0.6, False, "LightGBM", 0.1)
        high = RainPrediction(0.8, 0.6, True, "LightGBM", 0.1)
        with patch("weather_api.fetch_weather", side_effect=[dry, dry, raining]), \
                patch("prediction.load_comparison_models", return_value=({}, {})), \
                patch("prediction.predict_rain", side_effect=[low, high, low]):
            app = AppTest.from_file(str(ROOT / "app.py"))
            for state, message in (
                ("outside_safe", "Low rainfall risk. Clothes can remain outside."),
                ("warning_transition", "High rainfall risk. Bring the clothes indoors."),
                ("currently_raining", "It is currently raining. Avoid outdoor drying."),
            ):
                app.run(timeout=20)
                self.assertFalse(app.exception)
                components = app.get("bidi_component")
                self.assertEqual(len(components), 1)
                self.assertEqual(json.loads(components[0].proto.json), {"state": state, "message": message})

    def test_disagreement_does_not_change_the_selected_illustration(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        payload = sample_payload(now)
        payload["current"].update(rain=0, showers=0)
        weather = parse_weather(payload, now)
        selected = RainPrediction(0.3, 0.6, False, "LightGBM", 0.1)
        runner_up = RainPrediction(0.9, 0.5, True, "Random Forest", 0.1)
        with patch("weather_api.fetch_weather", return_value=weather), \
                patch("prediction.load_comparison_models", return_value=({"Random Forest": {}}, {})), \
                patch("prediction.predict_rain", side_effect=[selected, runner_up]) as score:
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
        self.assertFalse(app.exception)
        self.assertIs(score.call_args_list[0].args[1], score.call_args_list[1].args[1])
        self.assertTrue(any("different predictions" in warning.value for warning in app.warning))
        self.assertEqual(json.loads(app.get("bidi_component")[0].proto.json)["state"], "outside_safe")
        self.assertEqual(len(app.dataframe[0].value), 4)

    def test_historical_performance_page(self):
        app = AppTest.from_file(str(ROOT / "model_performance.py")).run(timeout=20)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 4)
        self.assertIn("ROC-AUC", app.dataframe[0].value.columns)

    def test_dashboard_recovers_from_api_and_export_errors(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        loaded = parse_weather(sample_payload(now), now)
        fetch = Mock(side_effect=[WeatherError("Weather unavailable"), loaded])
        with patch("weather_api.fetch_weather", fetch):
            with patch.dict(os.environ, {"DRYING_MODEL_PATH": "missing-test-model.joblib"}):
                app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
                self.assertFalse(app.exception)
                self.assertIn("Weather unavailable", app.error[0].value)
                app.button[0].click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("plotly_chart")), 4)
                self.assertTrue(any("model file missing" in item.value for item in app.warning))
                self.assertEqual(len(app.get("progress")), 0)


@unittest.skipUnless(os.environ.get("RUN_LIVE_WEATHER_TESTS") == "1", "Live Open-Meteo test disabled")
class LiveWeatherTests(unittest.TestCase):
    def test_live_api_and_model_for_each_location(self):
        package = load_model()
        comparisons, issues = load_comparison_models(package)
        self.assertEqual(set(comparisons) | {package["model_name"]}, set(MODEL_FILES), issues)
        for location in LOCATIONS:
            with self.subTest(location=location.name):
                weather = fetch_weather(location, pd.Timestamp.now(tz=TIMEZONE).floor("h"))
                self.assertIsNotNone(weather.current_at)
                self.assertGreaterEqual(len(weather.hourly), 24)
                self.assertLessEqual(weather.hourly.index.max(), weather.fetched_at.floor("h"))
                features = current_features(weather.hourly, location.id, weather.fetched_at)
                scores = [predict_rain(model, features) for model in (package, *comparisons.values())]
                print(f"{location.name}: " + ", ".join(f"{risk.model_name} {risk.probability:.1%}" for risk in scores))


if __name__ == "__main__":
    unittest.main()
