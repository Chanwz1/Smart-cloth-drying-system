# Smart Clothes Drying System

A Streamlit prototype for deciding when to dry clothes outdoors in seven Malaysian cities. It displays current Open-Meteo weather, the past 24 hourly readings, and the assignment model's estimated risk of more than 0.1 mm of rain during the next hourly interval.

### Dashboard pages

- The **Prediction model** dropdown above both prediction modes defaults to **LightGBM (Recommended)**. Choosing another model updates the automatic forecast and keeps the manual weather entries. Press **Predict Rainfall** in Manual Prediction to score those entries with the new model's fitted pipeline and saved threshold.
- **Weather Prediction** opens **Automatic Prediction**, which uses current Open-Meteo conditions. In **Manual Prediction**, choose a location, date, and hourly time in Malaysia Time. Past selections use an exact four-hour window from the training CSV or Open-Meteo historical estimates. The current hourly period uses Open-Meteo. Both are read-only. Future selections start blank for manual entry. The app builds the 31 model inputs and runs the four saved pipelines using their saved thresholds.
- **Predict Rainfall** enables when the twelve selected-hour readings and all six weather readings for each of the preceding three hours are present. Use **Advanced Weather Inputs** to review those earlier readings or enter them for a future scenario.
- Both prediction pages use the same animated laundry scene. Its lighting follows Malaysia time. A high next-hour risk brings the laundry inside under dark clouds. Raindrops appear for rain reported by Open-Meteo or in the submitted manual readings.
- **Reset Inputs** clears the manual prediction and keeps the selected location, date, and time. It reloads historical or current weather and clears future manual entries.
- **Prediction Comparison** lets you switch between the saved manual results and the current weather forecast from the same browser session.
- **Model Performance** shows the notebook's held-out evaluation, tuned hyperparameters, confusion matrices and validation permutation importance.
- **Weather Trends** opens with the last 24 hours for all seven cities and preloads a week in one Open-Meteo request. Choose a preset or enter a custom range in Malaysia Time. Each city keeps its original charts and hourly table. The page reuses cached readings, fetches missing periods as needed, and keeps the last successful readings if a request fails.
- **About** explains the forecast horizon, coverage and limitations.

## Install and launch

Run these commands from the project folder using Python 3.13.

```powershell
python -m venv .streamlit-venv
.\.streamlit-venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, install with `.\.streamlit-venv\Scripts\python.exe -m pip install -r requirements.txt` and launch with `.\.streamlit-venv\Scripts\python.exe -m streamlit run app.py`. Open the local address shown by Streamlit. The app requires internet access to Open-Meteo. It does not need an API key or database for this university prototype.

## Trained model

The existing notebook export selects **LightGBM** by chronological cross-validation average precision. Its validation-selected high-risk cutoff is **0.5684127339950363**. The app takes the model name, threshold and feature schema from the exported `.joblib` package. The fitted pipeline median-imputes numeric inputs and one-hot encodes the integer `location_id`. The app does not fit any model at runtime.

The default export path is `Assignment_Final_outputs_v2/Assignment_Final_best_model.joblib`. The app also checks `Assignment_Final_rerun_outputs/` and the project root for the same filename. The default dependency set matches the original export's scikit-learn version. If you specifically use the earlier rerun export, use scikit-learn 1.6.1 in a separate environment. Pickle-based model files should only be loaded from sources you trust, and the training and runtime scikit-learn versions should match. To point the app at another trusted export, set `DRYING_MODEL_PATH` to its path before launching.

### Generate the export when it is missing

1. In the environment used by the app, run `python -m pip install ipykernel matplotlib`.
2. Open `Assignment_Final.ipynb` (or `Assignment_Final(1).ipynb`) in VS Code. Select the environment you installed above as the notebook kernel.
3. Start the notebook from this project folder. If your CSV filename has `(1)` and the notebook expects `malaysia_weather_last_v2.csv`, copy the CSV under the expected filename or update `DATA_PATH` in a working copy of the notebook. Keep the original files.
4. Run all cells through **18. Save the final model and reports**. The notebook trains and tunes its four original models. This can take a long time, and the original validation-threshold code can consume substantial memory. The export cell calls `joblib.dump` and writes the model, feature list, validation threshold and model metadata to the output directory.
5. Refresh the app after the export appears. Current weather and trends remain available while the model file is missing.

### Export the comparison models

With the original notebook reports and selected export available, run this once from the project folder in the app's Python environment:

```powershell
python export_comparison_models.py
```

The script reuses the existing selected model, loads the original preprocessing and estimator definitions from the notebook, and fits only the missing pipelines on the original training split. It uses the saved hyperparameters and validation thresholds from `model_results.csv` without running another search. The additional `.joblib` packages are saved in `Assignment_Final_outputs_v2/comparison_models/`. Random Forest can take several minutes and the file can be large. Use `--jobs 2` to limit parallel fitting on a smaller machine. Use `--notebook` and `--data` if your files have different names.

If the notebook kernel still has the four fitted pipelines in memory, add this cell **after** the existing model export. This saves them without fitting anything again:

```python
from pathlib import Path
from config import MODEL_FILES
from export_comparison_models import save_package

comparison_dir = Path(OUTPUT_DIR) / "comparison_models"
comparison_dir.mkdir(exist_ok=True)
cutoffs = threshold_df.set_index("model")["threshold"]
for name, fitted in fitted_models.items():
    if name != best_model_name:
        package = {**model_package, "model": fitted, "model_name": name, "threshold": float(cutoffs[name])}
        save_package(package, comparison_dir / MODEL_FILES[name])
```

The Model Performance page reads the historical notebook report. It does not recalculate test metrics for refitted pipelines or live requests.

## From weather data to a prediction

- `weather_api.py` requests current conditions and a short hourly history for all seven locations in one [Open-Meteo Forecast API](https://open-meteo.com/en/docs) call. The batch is cached for up to five minutes. Switching cities reuses the batch, and **Refresh** fetches a new batch. Hourly model inputs exclude future timestamps.
- `preprocessing.py` reconstructs the CSV's dew-point depression, 1- and 3-hour weather changes, rain lags, previous-three-hour rain sum, humidity mean and sample pressure standard deviation. The windows exclude the current hour. Month features encode January at angle zero. The CSV also has hour sine and cosine, but the fitted pipeline uses only the month pair.
- `prediction.py` checks all 31 feature names and their order against the exported pipeline, caches the model, and classifies the rain score using the exported threshold. Scoring requires the current hourly timestamp and three preceding hourly timestamps. Partial numeric gaps use the existing pipeline imputer. A missing hourly record prevents scoring.
- `config.py` preserves IDs 0–6 for Kuala Lumpur, Johor Bahru, Penang, Kota Bharu, Kuantan, Kota Kinabalu and Kuching. The weather queries use representative city coordinates, with George Town representing Penang. `app.py` and `.streamlit/config.toml` contain the dashboard and theme.

## What the source files establish

The original data preparation script is absent. All 19 engineered model inputs were reconstructed and checked against the full CSV for all seven locations. The CSV has naive timestamps and no timezone declaration. Its daylight pattern supports Malaysia Time (UTC+8), which the app uses. The exact coordinates, historical weather product and rainfall collection convention are not documented in the two source files.

Hourly `rain` in millimetres is mapped directly to the CSV's `rain (mm)` column for model inputs and trends. Open-Meteo separates large-scale rain and convective showers. The **current conditions** rainfall total includes both over the interval reported by the API, typically 15 minutes. Current conditions and recent hours are grid-level model estimates. The app displays the model's hourly interval explicitly, so a prediction started mid-hour still applies to the interval that began on the latest hour. The output score's calibration and the model's performance on this live feed have not been established.

## Verify

Run the CSV parity, model compatibility, request-handling and Streamlit interaction tests with the trained model available.

```powershell
python -m unittest discover -s tests -v
```

To include a live weather-to-prediction check for all seven configured cities:

```powershell
$env:RUN_LIVE_WEATHER_TESTS = '1'
python -m unittest discover -s tests -v
```
