"""Recover missing comparison pipelines using the notebook's saved search results."""

import argparse
import ast
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from config import FEATURES, MODEL_FILENAME, MODEL_FILES, NOTEBOOK_OUTPUT, ROOT


def notebook_builders(path: Path, seed: int):
    """Reuse the two standalone training definitions from the trusted local notebook."""
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    names = {"make_preprocessor", "model_search_spaces"}
    definitions = []
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(f"def {name}(" in source for name in names):
            definitions.extend(node for node in ast.parse(source).body
                               if isinstance(node, ast.FunctionDef) and node.name in names)
    if {node.name for node in definitions} != names:
        raise ValueError("Could not locate the notebook's original training definitions.")
    namespace = {**globals(), "RANDOM_STATE": seed}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["make_preprocessor"], namespace["model_search_spaces"]()


def training_rows(path: Path, period: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path, usecols=["time", "target_1h", *FEATURES], low_memory=False)
    data["time"] = pd.to_datetime(data["time"])
    data = data.loc[data["time"].between(*period)].dropna(subset=["target_1h"])
    data = data.sort_values(["location_id", "time"])
    data["location_id"] = data["location_id"].astype(int)
    percent_columns = ["relative_humidity_2m (%)", "cloud_cover (%)", "cloud_cover_low (%)",
                       "cloud_cover_mid (%)", "cloud_cover_high (%)"]
    data[percent_columns] = data[percent_columns].clip(0, 100)
    if data.empty:
        raise ValueError("No rows found for the notebook's training period.")
    return data[list(FEATURES)], data["target_1h"].astype(int)


def save_package(package: dict, destination: Path) -> None:
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(package, temporary, compress=3)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=ROOT / "Assignment_Final.ipynb")
    parser.add_argument("--data", type=Path, default=ROOT / "malaysia_weather_last_v2.csv")
    parser.add_argument("--reports", type=Path, default=NOTEBOOK_OUTPUT)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    selected = joblib.load(args.reports / MODEL_FILENAME)
    results = pd.read_csv(args.reports / "model_results.csv", float_precision="round_trip").set_index("model")
    selected_name = selected["model_name"]
    if (tuple(selected["features"]) != FEATURES or set(results.index) != set(MODEL_FILES)
            or not results.index.is_unique or results["best_cv_average_precision"].idxmax() != selected_name):
        raise ValueError("The notebook export and the evaluation report do not match.")

    output = args.reports / "comparison_models"
    output.mkdir(exist_ok=True)
    missing = [name for name, filename in MODEL_FILES.items()
               if name != selected_name and not (output / filename).is_file()]
    if not missing:
        print("All four pipelines are already available.")
        return

    make_preprocessor, candidates = notebook_builders(args.notebook, selected["random_state"])
    x_train, y_train = training_rows(args.data, selected["training_period"])
    print(f"Refitting {len(missing)} missing models on {len(x_train):,} original training rows.", flush=True)
    # Leave the largest fit until last so the smaller exports are available first.
    for name in sorted(missing, key=lambda label: label == "Random Forest"):
        estimator, _, scale = candidates[name]
        pipeline = Pipeline([("preprocessor", make_preprocessor(list(FEATURES), scale)), ("model", estimator)])
        pipeline.set_params(**json.loads(results.at[name, "best_params"]))
        if name == "Random Forest":
            estimator.set_params(n_jobs=args.jobs)
        print(f"Fitting {name} with its recorded parameters...", flush=True)
        with threadpool_limits(limits=2):
            pipeline.fit(x_train, y_train)
        if name == "Random Forest":
            estimator.set_params(n_jobs=1)
        package = {**selected, "model": pipeline, "model_name": name,
                   "threshold": float(results.at[name, "validation_threshold"])}
        save_package(package, output / MODEL_FILES[name])
        print(f"Exported {name} with threshold {package['threshold']:.8f}", flush=True)


if __name__ == "__main__":
    main()
