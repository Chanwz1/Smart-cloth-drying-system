"""Historical held-out evaluation from the notebook's saved report."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import MODEL_FILES, NOTEBOOK_OUTPUT, ROOT

METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-score", "roc_auc": "ROC-AUC", "average_precision": "Average Precision",
}


@st.cache_data(show_spinner=False, max_entries=4)
def read_report(path: Path, modified_ns: int) -> pd.DataFrame:
    report = pd.read_csv(path).set_index("model")
    required = {f"test_{name}" for name in (*METRICS, "TN", "FP", "FN", "TP")}
    if (not report.index.is_unique or not set(MODEL_FILES).issubset(report.index)
            or not (required | {"best_cv_average_precision"}).issubset(report.columns)):
        raise ValueError("The notebook's performance report is incomplete.")
    return report.loc[list(MODEL_FILES)]


def show_confusion_matrix(name: str, report: pd.Series) -> None:
    counts = [[int(report["test_TN"]), int(report["test_FP"])],
              [int(report["test_FN"]), int(report["test_TP"])]]
    labels = ["No Rain", "Rain"]
    chart = go.Figure(go.Heatmap(
        z=counts, x=labels, y=labels, colorscale="Blues", showscale=False,
        texttemplate="%{z:,}", hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:,} hours<extra></extra>",
    ))
    chart.update_layout(title={"text": name}, height=260, margin={"l": 25, "r": 22, "t": 55, "b": 44},
                        xaxis_title="Predicted class", yaxis_title="Actual class", paper_bgcolor="#fff")
    chart.update_yaxes(autorange="reversed")
    st.plotly_chart(chart, key=f"confusion-{name}", config={"displayModeBar": False})


def main() -> None:
    st.header("Model Performance")
    st.caption("Historical evaluation on the notebook’s held-out test period, 2024–2025.")
    paths = [NOTEBOOK_OUTPUT / "model_results.csv", ROOT / "Assignment_Final_rerun_outputs" / "model_results.csv"]
    for path in paths:
        if path.is_file():
            break
    else:
        st.warning("The notebook’s model_results.csv report is missing. Run the notebook to generate it.")
        return
    try:
        report = read_report(path, path.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        st.error("Could not read the notebook’s historical model evaluation report.")
        return

    selected = report["best_cv_average_precision"].idxmax()
    st.info(f"Selected Model · {selected} · Highest chronological cross-validation Average Precision "
            f"({report.at[selected, 'best_cv_average_precision']:.3f})")
    st.subheader("Test metrics")
    st.caption("Precision, recall, F1-score and accuracy use each model’s validation-selected threshold.")
    columns = {f"test_{key}": label for key, label in METRICS.items()}
    metrics = report[list(columns)].rename(columns=columns).rename_axis("Model").reset_index()
    st.dataframe(metrics, hide_index=True, column_config={
        label: st.column_config.NumberColumn(format="%.4f") for label in METRICS.values()
    })
    st.subheader("Test confusion matrices")
    for offset in (0, 2):
        for column, name in zip(st.columns(2), list(MODEL_FILES)[offset:offset + 2]):
            with column:
                show_confusion_matrix(name, report.loc[name])


if __name__ == "__main__":
    main()
