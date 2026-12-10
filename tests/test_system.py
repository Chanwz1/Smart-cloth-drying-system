"""Verify CSV parity, model inference, API handling, and dashboard flows."""

import json
import os
import sys
import unittest
from dataclasses import replace
from datetime import date, time
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from config import CURRENT_FIELDS, FEATURES, HOURLY_FIELDS, LOCATIONS, MODEL_FILES, ROOT, TIMEZONE
from prediction import ModelError, RainPrediction, load_comparison_models, load_model, predict_rain
from preprocessing import FeatureError, RAW_COLUMNS, current_features, engineer_features
from weather_api import (ARCHIVE_SOURCE, FUTURE_SOURCE, RECENT_SOURCE, WeatherError, fetch_selected_weather,
                         fetch_weather, parse_weather, selectable_dates)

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
                    "showers": 0.1, "is_day": 1, "weather_code": 2},
        "current_units": CURRENT_FIELDS,
    }


class DatasetTests(unittest.TestCase):
    def test_engineered_features_match_entire_csv(self):
        path = next((path for path in CSV_PATHS if path.is_file()), None)
        if path is None:
            self.skipTest("Training CSV is not present")
        fields = [*dict.fromkeys(["location_id", "time", *RAW_COLUMNS, *FEATURES])]
        data = pd.read_csv(path, parse_dates=["time"], usecols=fields)
        from manual_weather import exact_window

        bounds = json.loads((ROOT / "assets" / "manual_weather_bounds.json").read_text(encoding="utf-8"))
        for key, (header, _) in HOURLY_FIELDS.items():
            self.assertEqual(bounds[key], [data[header].min(), data[header].max()])
        self.assertEqual(set(data.location_id), {location.id for location in LOCATIONS})
        for location_id, group in data.groupby("location_id"):
            with self.subTest(location_id=location_id):
                historical = group.set_index("time").sort_index()
                actual = engineer_features(historical, location_id)
                self.assertEqual(tuple(actual.columns), FEATURES)
                np.testing.assert_allclose(actual, historical[list(FEATURES)], rtol=0, atol=1e-9, equal_nan=True)
                selected = pd.Timestamp("2025-09-01 15:00")
                hours = pd.date_range(end=selected, periods=4, freq="h")
                records = exact_window(historical, selected)
                self.assertEqual([len(record) for record in records], [6, 6, 6, 12])
                for hour, record in zip(hours, records):
                    for key, value in record.items():
                        self.assertEqual(value, historical.loc[hour, HOURLY_FIELDS[key][0]])


class WeatherAndModelTests(unittest.TestCase):
    def setUp(self):
        self.now = pd.Timestamp.now(tz=TIMEZONE)
        self.payload = sample_payload(self.now)

    def test_manual_period_uses_full_local_timestamp(self):
        from manual_weather import selection_period

        now = pd.Timestamp("2026-06-10 12:30", tz=TIMEZONE)
        for hour, expected in ((11, "historical"), (12, "current"), (13, "future")):
            selected = now.normalize() + pd.Timedelta(hours=hour)
            self.assertEqual(selection_period(selected, now), expected)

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
                fetch_weather(LOCATIONS[0], self.now.floor("h"), refresh=True)

    def test_current_weather_batches_cities_and_refreshes_the_shared_cache(self):
        from weather_api import _fetch_current_batch

        hour = self.now.floor("h")
        payload = [sample_payload(self.now) for _ in LOCATIONS]
        for index, record in enumerate(payload):
            record["current"]["temperature_2m"] = 23 + index
        response = Mock()
        response.json.return_value = payload
        self.addCleanup(_fetch_current_batch.clear, hour)
        with patch("weather_api.requests.get", return_value=response) as get:
            first = fetch_weather(LOCATIONS[0], hour, refresh=True)
            self.assertEqual(first.current["temperature_2m"], 23)
            for index, city in enumerate(LOCATIONS):
                weather = fetch_weather(city, hour)
                self.assertEqual(weather.current["temperature_2m"], 23 + index)
                self.assertEqual(weather.hourly.index.max(), hour)
            get.assert_called_once()
            query = get.call_args.kwargs["params"]
            self.assertEqual([float(value) for value in query["latitude"].split(",")], [city.latitude for city in LOCATIONS])
            self.assertEqual([float(value) for value in query["longitude"].split(",")], [city.longitude for city in LOCATIONS])

            payload[0]["current"]["temperature_2m"] = 30
            payload[1]["hourly_units"] = {}
            fetch_weather(LOCATIONS[-1], hour, refresh=True)
            self.assertEqual(fetch_weather(LOCATIONS[0], hour).current["temperature_2m"], 30)
            with self.assertRaisesRegex(WeatherError, "unexpected hourly data"):
                fetch_weather(LOCATIONS[1], hour)
            self.assertEqual(get.call_count, 2)
            response.json.return_value = payload[:-1]
            with self.assertRaisesRegex(WeatherError, "incomplete response"):
                fetch_weather(LOCATIONS[2], hour, refresh=True)

    def test_missing_hour_and_missing_value_are_distinct(self):
        self.payload["hourly"]["temperature_2m"][-2] = None
        weather = parse_weather(self.payload, self.now)
        row = current_features(weather.hourly, 0, self.now)
        self.assertTrue(pd.isna(row.iloc[0]["temperature_2m (°C)"]))
        with self.assertRaises(FeatureError):
            current_features(weather.hourly.drop(weather.hourly.index[-2]), 0, self.now)

    def test_scheduled_weather_uses_the_correct_source_and_excludes_later_hours(self):
        hour = self.now.floor("h")
        past = hour - pd.Timedelta(hours=4)
        future = hour + pd.Timedelta(hours=1)
        old = hour - pd.Timedelta(days=365)
        full = parse_weather(self.payload, self.now, through=future)
        archive = parse_weather(sample_payload(old), self.now, through=old + pd.Timedelta(hours=1))
        with patch("weather_api._forecast_window", return_value=full) as forecast, \
                patch("weather_api._archive_day", return_value=archive) as historical:
            for requested, expected in ((past, RECENT_SOURCE), (old, ARCHIVE_SOURCE), (future, FUTURE_SOURCE)):
                weather, source = fetch_selected_weather(LOCATIONS[0], requested + pd.Timedelta(minutes=17), self.now)
                self.assertEqual(source, expected)
                self.assertEqual(weather.hourly.index.max(), requested)
                self.assertEqual(current_features(weather.hourly, 0, requested).index[0], requested)
            forecast.assert_called_with(LOCATIONS[0], hour)
            historical.assert_called_once_with(LOCATIONS[0], old.date())
        _, last = selectable_dates(self.now.date())
        with self.assertRaisesRegex(WeatherError, "Select a date"):
            fetch_selected_weather(LOCATIONS[0], pd.Timestamp(last, tz=TIMEZONE) + pd.Timedelta(days=1), self.now)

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
        sys.modules.pop("manual_prediction", None)
        sys.modules.pop("weather_prediction", None)
        sys.modules.pop("laundry_animation", None)

    def navigate(self, app, route):
        # AppTest.switch_page() hashes the filename, while these pages use explicit URL paths.
        app._page_hash = calc_hash(route)
        return app.run(timeout=20)

    def scenes(self, app):
        return [item for item in app.get("bidi_component") if item.proto.component_name == "clothesline_scene"]

    def test_shared_model_selector_refreshes_automatic_prediction(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        weather = parse_weather(sample_payload(now), now)
        with patch("weather_api.fetch_weather", return_value=weather):
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            picker = app.selectbox(key="prediction-model-picker")
            self.assertEqual(picker.value, "LightGBM")
            self.assertEqual(picker.options, ["Logistic Regression", "Random Forest", "LightGBM (Recommended)",
                                              "Multi-Layer Perceptron (MLP)"])
            baseline = app.session_state.current_prediction
            for name in MODEL_FILES:
                app.selectbox(key="prediction-model-picker").select(name).run(timeout=30)
                self.assertFalse(app.exception)
                snapshot = app.session_state.current_prediction
                self.assertEqual(snapshot.risk, predict_rain(load_model(name), baseline.row))
            self.navigate(app, "manual-prediction")
            self.assertEqual(app.selectbox(key="prediction-model-picker").value, "MLP")
            self.navigate(app, "prediction-comparison")
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), 4)
            self.assertIn("Selected Model", "".join(item.proto.body for item in app.get("html")))
            self.assertFalse(app.selectbox)
            self.navigate(app, "main")
            self.assertEqual(app.selectbox(key="prediction-model-picker").value, "MLP")

    def test_current_automatically_scores_location_and_can_refresh(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        fetch = Mock(return_value=parse_weather(sample_payload(now), now))
        with patch("weather_api.fetch_weather", fetch):
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="forecast-location-widget").options, [location.name for location in LOCATIONS])
            self.assertEqual(fetch.call_args.args[0], LOCATIONS[0])
            self.assertEqual(fetch.call_count, 1)
            app.selectbox(key="forecast-location-widget").select(LOCATIONS[2]).run(timeout=20)
            self.assertEqual(fetch.call_args.args[0], LOCATIONS[2])
            self.assertEqual(len(app.get("plotly_chart")), 0)
            self.assertTrue(any("forecast-score" in item.proto.body for item in app.get("html")))
            self.assertEqual(json.loads(self.scenes(app)[0].proto.json)["state"], "currently_raining")
            app.button[0].click().run(timeout=20)
            fetch.assert_called_with(LOCATIONS[2], now.floor("h"), refresh=True)
            self.assertEqual(fetch.call_count, 3)

    def test_weather_trends_loads_all_cities_and_reuses_the_batch(self):
        st.cache_data.clear()
        self.addCleanup(st.cache_data.clear)
        now = pd.Timestamp.now(tz=TIMEZONE)
        weather = parse_weather(sample_payload(now), now)
        all_cities = dict.fromkeys(LOCATIONS, weather)
        partial = dict.fromkeys(LOCATIONS, replace(weather, fetched_at=now + pd.Timedelta(seconds=1)))
        partial[LOCATIONS[2]] = "Penang weather is unavailable."
        with patch("trend_history.fetch_weather_batch", side_effect=[all_cities, partial, WeatherError("Refresh failed.")]) as fetch, \
                patch("trend_history.fetch_weather_range_batch", return_value=all_cities) as fetch_range:
            app = AppTest.from_file(str(ROOT / "app.py"))
            self.navigate(app, "weather-trends")
            self.assertFalse(app.exception)
            self.assertEqual([heading.value for heading in app.subheader], [city.name for city in LOCATIONS])
            self.assertEqual(len(app.get("plotly_chart")), 35)
            self.assertEqual(len(app.expander), 7)
            self.assertEqual([widget.label for widget in app.selectbox], ["Time range"])
            self.assertEqual([button.label for button in app.button], ["Refresh Data"])
            self.assertFalse(app.date_input)
            self.assertIn("Last updated", app.caption[0].value)
            fetch.assert_called_once()
            self.assertEqual(fetch.call_args.kwargs["past_hours"], 167)
            self.assertEqual(set(fetch.call_args.kwargs["hourly_fields"]),
                             {"temperature_2m", "relative_humidity_2m", "rain", "cloud_cover", "wind_speed_10m"})

            self.navigate(app, "about")
            self.navigate(app, "weather-trends")
            fetch.assert_called_once()
            self.assertEqual(len(app.get("plotly_chart")), 35)

            app.selectbox(key="trends-time-range").select("Last 6 hours").run(timeout=20)
            self.assertEqual(len(app.dataframe[0].value), 6)
            app.selectbox(key="trends-time-range").select("Custom Range").run(timeout=20)
            self.assertEqual(len(app.date_input), 2)
            self.assertEqual(len(app.time_input), 2)
            fetch_range.assert_not_called()
            app.date_input[0].set_value((now - pd.Timedelta(days=10)).date()).run(timeout=20)
            fetch_range.assert_called_once()
            self.assertEqual(fetch_range.call_args.args[1], now.floor("h") - pd.Timedelta(hours=168))
            app.date_input[0].set_value((now - pd.Timedelta(days=8)).date()).run(timeout=20)
            fetch_range.assert_called_once()
            fetch.assert_called_once()

            app.selectbox(key="trends-time-range").select("Last 24 hours").run(timeout=20)
            app.button[0].click().run(timeout=20)
            self.assertFalse(app.exception)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual([heading.value for heading in app.subheader], [city.name for city in LOCATIONS])
            self.assertEqual(len(app.get("plotly_chart")), 35)
            updated = app.caption[0].value
            app.button[0].click().run(timeout=20)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(app.warning[0].value, "Refresh failed.")
            self.assertEqual(app.caption[0].value, updated)
            self.assertEqual(len(app.get("plotly_chart")), 35)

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
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            for index, (state, message) in enumerate((
                ("outside_safe", "Low rainfall risk. Clothes can remain outside."),
                ("warning_transition", "High rainfall risk. Bring the clothes indoors."),
                ("currently_raining", "It is currently raining. Avoid outdoor drying."),
            )):
                if index:
                    app.button[0].click().run(timeout=20)
                self.assertFalse(app.exception)
                components = self.scenes(app)
                self.assertEqual(len(components), 1)
                from laundry_animation import PERIOD_STARTS, time_of_day
                self.assertEqual(json.loads(components[0].proto.json), {
                    "state": state, "message": message, "period": time_of_day(now),
                    "timezone": TIMEZONE, "periodStarts": [list(period) for period in PERIOD_STARTS],
                })

    def test_laundry_periods_use_malaysia_time(self):
        from laundry_animation import time_of_day

        boundaries = {"05:59": "night", "06:00": "morning", "11:59": "morning", "12:00": "afternoon",
                      "17:59": "afternoon", "18:00": "evening", "19:59": "evening", "20:00": "night"}
        for clock, expected in boundaries.items():
            with self.subTest(clock=clock):
                stamp = pd.Timestamp(f"2025-09-01 {clock}", tz=TIMEZONE).tz_convert("UTC")
                self.assertEqual(time_of_day(stamp), expected)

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
            self.assertEqual(score.call_count, 1)
            self.assertEqual(json.loads(self.scenes(app)[0].proto.json)["state"], "outside_safe")
            self.navigate(app, "prediction-comparison")
            self.assertFalse(app.exception)
            self.assertIs(score.call_args_list[0].args[1], score.call_args_list[1].args[1])
            self.assertTrue(any("Models disagree" in warning.value for warning in app.warning))
            self.assertEqual(len(app.dataframe[0].value), 4)
            app.run(timeout=20)
            self.assertEqual(score.call_count, 2)

    def test_future_manual_inputs_score_all_models_and_reset_only_manual_result(self):
        from manual_weather import HISTORY_FIELDS, exact_window

        now = pd.Timestamp.now(tz=TIMEZONE)
        current = parse_weather(sample_payload(now), now)
        with patch("weather_api.fetch_weather", return_value=current) as live:
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            baseline = app.session_state.current_prediction
            self.assertFalse(app.number_input)
            self.navigate(app, "manual-prediction")
            self.assertFalse(app.exception)
            self.assertIn("Manual Rainfall Prediction", [heading.value for heading in app.subheader])
            self.assertEqual(len(self.scenes(app)), 1)
            self.assertFalse(app.button[-1].proto.disabled)
            app.selectbox(key="manual-location").select(LOCATIONS[2]).run(timeout=20)
            chosen_date, chosen_time = date(now.year + 1, 4, 15), time(22)
            app.date_input[0].set_value(chosen_date).run(timeout=20)
            app.selectbox(key="manual-hour").select(chosen_time).run(timeout=20)
            self.assertTrue(app.button[-1].proto.disabled)
            self.assertEqual([button.label for button in app.button], ["Reset Inputs", "Predict Rainfall"])
            self.assertIn("Enter your expected weather conditions for the selected time.", [caption.value for caption in app.caption])
            self.assertEqual(len(app.number_input), 12)
            self.assertTrue(all(field.value is None and not field.proto.disabled for field in app.number_input))
            earlier = exact_window(current.hourly, now.floor("h"))[:3]
            values = {key: float(current.hourly.iloc[-1][header]) for key, (header, _) in HOURLY_FIELDS.items()}
            values.update(temperature_2m=32.0, dew_point_2m=25.3, rain=0.0)
            for field in app.number_input:
                field.set_value(values[field.key.rsplit("-", 1)[-1]])
            app.run(timeout=20)
            self.assertTrue(app.button[-1].proto.disabled)
            editor_key = f"manual-history-{app.session_state.manual_revision}"
            grid_edits = {
                "edited_rows": {i: {key: record[key] for key in HISTORY_FIELDS} for i, record in enumerate(earlier)},
                "added_rows": [], "deleted_rows": [],
            }
            app.session_state[editor_key] = grid_edits
            app.run(timeout=20)
            self.assertFalse(app.button[-1].proto.disabled)
            # AppTest does not include editable table state in its widget events.
            app.session_state[editor_key] = grid_edits
            app.button[-1].click().run(timeout=45)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            snapshot = app.session_state.manual_prediction
            self.assertEqual(snapshot.selected_at, pd.Timestamp(f"{chosen_date} 22:00", tz=TIMEZONE))
            self.assertEqual(snapshot.location, LOCATIONS[2])
            self.assertEqual(tuple(snapshot.row.columns), FEATURES)
            self.assertEqual(snapshot.row.index[0], snapshot.selected_at)
            self.assertEqual(snapshot.row.iloc[0]["location_id"], LOCATIONS[2].id)
            self.assertAlmostEqual(snapshot.row.iloc[0]["month_sin"], 1.0)
            self.assertAlmostEqual(snapshot.row.iloc[0]["month_cos"], 0.0)
            self.assertEqual(snapshot.row.iloc[0][RAW_COLUMNS[0]], 32.0)
            self.assertAlmostEqual(snapshot.row.iloc[0]["dew_point_depression"], 6.7)
            self.assertAlmostEqual(snapshot.row.iloc[0]["temperature_change_3h"], 32.0 - earlier[0]["temperature_2m"])
            self.assertAlmostEqual(snapshot.row.iloc[0]["rain_sum_previous_3h"], sum(reading["rain"] for reading in earlier))
            predictions, issues = app.session_state.manual_comparison_result
            self.assertEqual(set(predictions), set(MODEL_FILES))
            self.assertEqual(issues, {})
            self.assertIs(app.session_state.current_prediction, baseline)
            result_scene = json.loads(self.scenes(app)[0].proto.json)
            self.assertEqual(result_scene["period"], "night")
            self.assertIn("night scenario", result_scene["description"])
            self.assertEqual(result_scene["state"], "warning_transition" if snapshot.risk.high_risk else "outside_safe")
            self.navigate(app, "prediction-comparison")
            self.assertEqual(len(app.dataframe[0].value), 4)
            self.assertEqual(app.radio[0].value, "Manual prediction")
            self.navigate(app, "main")
            self.assertFalse(app.number_input)
            self.navigate(app, "manual-prediction")
            self.assertEqual(app.number_input[0].value, 32.0)
            app.selectbox(key="prediction-model-picker").select("Logistic Regression").run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(app.number_input[0].value, 32.0)
            self.assertNotIn("manual_prediction", app.session_state)
            self.assertNotIn("manual_comparison_result", app.session_state)
            self.assertFalse(any('class="forecast-score' in item.proto.body for item in app.get("html")))
            automatic = app.session_state.current_prediction
            self.assertEqual(automatic.risk, predict_rain(load_model("Logistic Regression"), baseline.row))
            app.session_state[editor_key] = grid_edits
            app.button[-1].click().run(timeout=45)
            self.assertFalse(app.exception)
            manual = app.session_state.manual_prediction
            self.assertEqual(manual.risk, predict_rain(load_model("Logistic Regression"), snapshot.row))
            app.button[0].click().run(timeout=20)
            self.assertTrue(all(field.value is None for field in app.number_input))
            self.assertEqual(app.date_input[0].value, chosen_date)
            self.assertEqual(app.selectbox(key="manual-hour").value, chosen_time)
            self.assertEqual(app.selectbox(key="manual-location").value, LOCATIONS[2])
            self.assertTrue(app.button[-1].proto.disabled)
            self.assertNotIn("manual_prediction", app.session_state)
            self.assertNotIn("manual_comparison_result", app.session_state)
            self.assertIs(app.session_state.current_prediction, automatic)
            self.navigate(app, "prediction-comparison")
            self.assertFalse(app.exception)
            self.assertFalse(app.radio)
            self.assertTrue(all(call.args[1] == now.floor("h") for call in live.call_args_list))

    def test_manual_weather_refreshes_for_selection_and_requires_complete_inputs(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        current = parse_weather(sample_payload(now), now)

        def history(location, selected, _now):
            if selected.hour == 7:
                raise WeatherError("No record for the exact hour")
            weather = parse_weather(sample_payload(selected), selected)
            return weather, ARCHIVE_SOURCE

        with patch("weather_api.fetch_weather", return_value=current) as live, \
                patch("weather_api.fetch_historical_weather", side_effect=history) as archive:
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            self.navigate(app, "manual-prediction")
            self.assertEqual(app.number_input[0].value, 27)
            self.assertTrue(all(field.proto.disabled for field in app.number_input))
            self.assertIn("Current weather data — Read only.", " ".join(caption.value for caption in app.caption))
            app.date_input[0].set_value(date(2025, 9, 1)).run(timeout=20)
            app.selectbox(key="manual-hour").select(time(15)).run(timeout=20)
            self.assertEqual(app.number_input[0].value, 31.5)
            self.assertIn("Historical weather data — Read only.", " ".join(caption.value for caption in app.caption))
            self.assertTrue(all(field.proto.disabled for field in app.number_input))
            app.selectbox(key="manual-location").select(LOCATIONS[2]).run(timeout=20)
            self.assertEqual(app.number_input[0].value, 31.6)
            archive.assert_not_called()
            app.button[-1].click().run(timeout=30)
            self.assertEqual(app.session_state.manual_prediction.row.iloc[0][RAW_COLUMNS[0]], 31.6)
            app.button[0].click().run(timeout=20)
            self.assertEqual(app.number_input[0].value, 31.6)
            self.assertEqual(app.date_input[0].value, date(2025, 9, 1))
            self.assertEqual(app.selectbox(key="manual-hour").value, time(15))
            self.assertNotIn("manual_prediction", app.session_state)

            app.date_input[0].set_value(date(2014, 12, 31)).run(timeout=20)
            self.assertEqual(archive.call_args.args[1], pd.Timestamp("2014-12-31 15:00", tz=TIMEZONE))
            self.assertEqual(app.number_input[0].value, 27)
            self.assertIn(ARCHIVE_SOURCE, [caption.value for caption in app.caption])
            app.selectbox(key="manual-hour").select(time(7)).run(timeout=20)
            self.assertTrue(all(field.value is None for field in app.number_input))
            self.assertTrue(all(field.proto.disabled for field in app.number_input))
            self.assertIn("Historical weather is unavailable", app.warning[0].value)
            self.assertTrue(app.button[-1].proto.disabled)

            future = now.floor("h") + pd.Timedelta(hours=1)
            app.selectbox(key="manual-hour").select(future.time()).run(timeout=20)
            app.date_input[0].set_value(future.date()).run(timeout=20)
            self.assertTrue(all(field.value is None for field in app.number_input))
            self.assertTrue(all(not field.proto.disabled for field in app.number_input))
            self.assertTrue(app.dataframe[0].value.isna().all(axis=None))
            for field in app.number_input:
                field.set_value(field.min)
            app.run(timeout=20)
            self.assertTrue(app.button[-1].proto.disabled)
            self.assertTrue(all(call.args[1] <= now.floor("h") for call in live.call_args_list))

    def test_historical_performance_page(self):
        app = AppTest.from_file(str(ROOT / "model_performance.py")).run(timeout=20)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 4)
        self.assertIn("ROC-AUC", app.dataframe[0].value.columns)

    def test_dashboard_recovers_from_api_and_export_errors(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        loaded = parse_weather(sample_payload(now), now)
        fetch = Mock(side_effect=[WeatherError("Weather unavailable"), loaded])
        with patch("weather_api.fetch_weather", return_value=loaded):
            with patch.dict(os.environ, {"DRYING_MODEL_PATH": "missing-test-model.joblib"}):
                app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
                self.assertFalse(app.exception)
                self.assertIn("model file missing", app.error[0].value)
                self.assertTrue(any("live-temperature" in item.proto.body for item in app.get("html")))
        with patch("weather_api.fetch_weather", fetch):
            sys.modules.pop("manual_prediction", None)
            sys.modules.pop("weather_prediction", None)
            sys.modules.pop("laundry_animation", None)
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
            self.assertIn("Weather unavailable", app.error[0].value)
            app.button[0].click().run(timeout=20)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertTrue(any("forecast-score" in item.proto.body for item in app.get("html")))


@unittest.skipUnless(os.environ.get("RUN_LIVE_WEATHER_TESTS") == "1", "Live Open-Meteo test disabled")
class LiveWeatherTests(unittest.TestCase):
    def test_live_time_based_predictions_use_complete_inputs(self):
        now = pd.Timestamp.now(tz=TIMEZONE)
        location = LOCATIONS[0]
        first, last = selectable_dates(now.date())
        cases = (
            (pd.Timestamp(first, tz=TIMEZONE), ARCHIVE_SOURCE),
            (now.floor("h") - pd.Timedelta(days=1), RECENT_SOURCE),
            (pd.Timestamp(last, tz=TIMEZONE) + pd.Timedelta(hours=23), FUTURE_SOURCE),
        )
        package = load_model()
        for selected, expected_source in cases:
            with self.subTest(source=expected_source):
                weather, source = fetch_selected_weather(location, selected, now)
                self.assertEqual(source, expected_source)
                self.assertEqual(weather.hourly.index.max(), selected)
                row = current_features(weather.hourly, location.id, selected)
                self.assertFalse(row.isna().any(axis=None))
                risk = predict_rain(package, row)
                print(f"{source}, {selected:%d %b %Y %H:%M}: {risk.probability:.1%}")

    def test_live_api_and_model_for_each_location(self):
        package = load_model()
        comparisons, issues = load_comparison_models(package)
        self.assertEqual(set(comparisons) | {package["model_name"]}, set(MODEL_FILES), issues)
        hour = pd.Timestamp.now(tz=TIMEZONE).floor("h")
        with patch("weather_api.requests.get", wraps=requests.get) as get:
            for index, location in enumerate(LOCATIONS):
                with self.subTest(location=location.name):
                    weather = fetch_weather(location, hour, refresh=index == 0)
                    self.assertIsNotNone(weather.current_at)
                    self.assertGreaterEqual(len(weather.hourly), 24)
                    self.assertLessEqual(weather.hourly.index.max(), hour)
                    features = current_features(weather.hourly, location.id, hour)
                    scores = [predict_rain(model, features) for model in (package, *comparisons.values())]
                    print(f"{location.name}: " + ", ".join(f"{risk.model_name} {risk.probability:.1%}" for risk in scores))
            get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
