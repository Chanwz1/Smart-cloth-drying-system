"""Historical held-out evaluation from the notebook's saved report."""

import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import MODEL_FILES, MODEL_LABELS, NOTEBOOK_OUTPUT, ROOT

METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-score", "roc_auc": "ROC-AUC", "average_precision": "Average Precision",
}
METRIC_COLORS = {
    "Accuracy": "#2563EB", "Precision": "#0891B2", "Recall": "#059669", "F1-score": "#8B5CF6",
    "ROC-AUC": "#1E40AF", "Average Precision": "#0F766E",
}
CHART_TEXT = "#16324A"
CHART_STYLE = {
    "paper_bgcolor": "#FFFFFF", "plot_bgcolor": "#FFFFFF", "font_color": CHART_TEXT,
    "xaxis_tickfont_color": CHART_TEXT, "yaxis_tickfont_color": CHART_TEXT,
    "xaxis_title_font_color": CHART_TEXT, "yaxis_title_font_color": CHART_TEXT,
}
GRID_COLOR = "#EEF3F8"
DESCRIPTIONS = {
    "Logistic Regression": "A linear classifier that estimates rain risk from a weighted combination of the inputs.",
    "Random Forest": "An ensemble that averages predictions from decision trees trained on bootstrapped samples.",
    "LightGBM": "Gradient-boosted decision trees that learn sequentially from the errors of earlier trees.",
    "MLP": "A feed-forward neural network with hidden layers that learn nonlinear relationships between weather inputs.",
}


@st.cache_data(show_spinner=False, max_entries=4)
def read_report(path: Path, modified_ns: int) -> pd.DataFrame:
    report = pd.read_csv(path).set_index("model")
    required = {f"test_{name}" for name in (*METRICS, "TN", "FP", "FN", "TP")}
    if (not report.index.is_unique or not set(MODEL_FILES).issubset(report.index)
            or not (required | {"best_cv_average_precision", "best_params"}).issubset(report.columns)):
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
    chart.update_layout(title={"text": "Test confusion matrix"}, height=246, margin={"l": 25, "r": 22, "t": 51, "b": 44},
                        xaxis_title="Predicted class", yaxis_title="Actual class", **CHART_STYLE)
    chart.update_yaxes(autorange="reversed")
    st.plotly_chart(chart, key=f"confusion-{name}", config={"displayModeBar": False})


def show_model(name: str, report: pd.Series) -> None:
    st.write(DESCRIPTIONS[name])
    tiles = "".join(f'<div class="reading-tile"><div class="reading-label">{escape(label)}</div>'
                    f'<div class="reading-value">{report[f"test_{key}"]:.3f}</div></div>'
                    for key, label in METRICS.items())
    st.html('<div class="reading-grid">' + tiles + '</div>')
    show_confusion_matrix(name, report)
    with st.expander("Tuned hyperparameters"):
        try:
            st.json(json.loads(report["best_params"]), expanded=True)
        except (TypeError, ValueError):
            st.warning("The report does not contain readable hyperparameters for this model.")


def show_metric_chart(metrics: pd.DataFrame, labels: list[str], selected: str) -> None:
    chart = go.Figure()
    for label in labels:
        chart.add_bar(name=label, x=metrics["Model"], y=metrics[label], marker_color=METRIC_COLORS[label],
                      hovertemplate="%{x}<br>%{y:.3f}<extra>%{fullData.name}</extra>")
    chart.update_layout(height=245, barmode="group", barcornerradius=4, margin={"l": 34, "r": 14, "t": 10, "b": 42},
                        yaxis={"range": [0, 1], "gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR},
                        legend={"orientation": "h", "y": 1.1, "font": {"size": 12, "color": CHART_TEXT}},
                        xaxis={"showgrid": False, "tickmode": "array", "tickvals": metrics["Model"], "ticktext": [
                            f"<b>{name}</b>" if name == selected else name for name in metrics["Model"]
                        ]}, **CHART_STYLE)
    st.plotly_chart(chart, config={"displayModeBar": False}, key=f"metrics-{labels[0]}")


def show_importance(path: Path, selected: str) -> None:
    st.subheader("Feature importance")
    try:
        importance = pd.read_csv(path).sort_values("importance_mean", ascending=False)
        top = importance.head(10).iloc[::-1]
        chart = go.Figure(go.Bar(x=top["importance_mean"], y=top["feature"], orientation="h",
                                 error_x={"array": top["importance_std"]}, marker_color=METRIC_COLORS["Average Precision"]))
    except (OSError, ValueError, KeyError):
        st.info("The matching permutation-importance report is unavailable.")
        return
    st.caption(f"Top 10 features for {selected}. Bars show the mean drop in validation Average Precision "
               "after shuffling each feature. Error bars show the standard deviation across five repeats.")
    chart.update_layout(height=310, barcornerradius=4, margin={"l": 12, "r": 25, "t": 10, "b": 40},
                        xaxis={"title": "Drop in Average Precision", "gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR},
                        yaxis={"automargin": True}, **CHART_STYLE)
    st.plotly_chart(chart, config={"displayModeBar": False})
    with st.expander("All feature importance values"):
        st.dataframe(importance, hide_index=True, height=290)


def main() -> None:
    st.title("Model Performance")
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
    columns = {f"test_{key}": label for key, label in METRICS.items()}
    metrics = report[list(columns)].rename(columns=columns).rename_axis("Model").reset_index()
    left, right = st.columns([1, 1.22], gap="medium")
    with left:
        st.subheader("Individual model analysis")
        names = list(MODEL_FILES)
        name = st.selectbox("Model", names, index=names.index(selected), format_func=MODEL_LABELS.__getitem__)
        show_model(name, report.loc[name])
    with right:
        st.subheader("Model performance comparison")
        st.info(f"Selected Model · {selected} · Cross-validation Average Precision {report.at[selected, 'best_cv_average_precision']:.3f}")
        threshold, ranking = st.tabs(["Classification metrics", "Ranking metrics"])
        with threshold:
            show_metric_chart(metrics, ["Accuracy", "Precision", "Recall", "F1-score"], selected)
        with ranking:
            show_metric_chart(metrics, ["ROC-AUC", "Average Precision"], selected)
        with st.expander("Evaluation metrics table", expanded=True):
            st.dataframe(metrics, hide_index=True, column_config={
                label: st.column_config.NumberColumn(format="%.4f") for label in METRICS.values()
            })
    show_importance(path.with_name("permutation_importance.csv"), selected)


if __name__ == "__main__":
    main()
