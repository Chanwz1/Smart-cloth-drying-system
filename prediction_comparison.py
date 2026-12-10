"""Compare the four fitted pipelines on the latest submitted weather inputs."""

from html import escape

import plotly.graph_objects as go
import streamlit as st

from config import MODEL_FILES, MODEL_LABELS, TAB10
from prediction import ModelError, load_model, score_comparison
from weather_prediction import PredictionSnapshot, forecast_period, prediction_class

MODEL_COLORS = dict(zip(MODEL_FILES, TAB10[:len(MODEL_FILES)], strict=True))


def compare(snapshot: PredictionSnapshot):
    selected = snapshot.risk.model_name
    try:
        package = load_model(selected)
    except ModelError as exc:
        return {selected: snapshot.risk}, {name: str(exc) for name in MODEL_FILES if name != selected}
    return score_comparison(snapshot.row, package, snapshot.risk)


def show_cards(predictions, selected, issues) -> None:
    cards = []
    for name in MODEL_FILES:
        risk = predictions.get(name)
        badge = '<span class="selected-tag">Selected Model</span>' if name == selected else ""
        css = "comparison-card selected" if name == selected else "comparison-card"
        if risk is None:
            body = f'<p>{escape(issues.get(name, "Prediction unavailable."))}</p>'
        else:
            body = (f'<div class="comparison-score">{risk.probability:.1%}</div>'
                    f'<progress value="{risk.probability}" max="1" aria-label="{escape(name)} rainfall risk"></progress>'
                    f'<p><strong>{prediction_class(risk)}</strong> · Threshold {risk.threshold:.2%}</p>')
        cards.append(f'<article class="{css}"><h3>{escape(MODEL_LABELS[name])}</h3>{badge}{body}</article>')
    st.html('<div class="comparison-grid">' + "".join(cards) + '</div>')


def show_comparison(predictions, selected) -> None:
    scored = [predictions[name] for name in MODEL_FILES if name in predictions]
    rain = sum(risk.high_risk for risk in scored)
    dry = len(scored) - rain
    summary = f"{rain} Rain · {dry} No Rain"
    if rain and dry:
        st.warning(f"Models disagree · {summary}")
    elif len(scored) == len(MODEL_FILES):
        st.success(f"All models agree · {summary}")
    else:
        st.info(f"Agreement is incomplete · {summary} · {len(MODEL_FILES) - len(scored)} unavailable")

    chart = go.Figure(go.Bar(
        x=[risk.probability * 100 for risk in scored], y=[risk.model_name for risk in scored],
        orientation="h", text=[f"{risk.probability:.1%}" for risk in scored], textposition="outside",
        marker_color=[MODEL_COLORS[risk.model_name] for risk in scored],
        marker_line={"color": "#16324A", "width": [2 if risk.model_name == selected else 0 for risk in scored]},
        cliponaxis=False, hovertemplate="%{y}<br>Rainfall risk %{x:.2f}%<extra></extra>",
    ))
    chart.update_layout(height=230, margin={"l": 12, "r": 46, "t": 16, "b": 32}, paper_bgcolor="#fff",
                        plot_bgcolor="#fff", xaxis={"range": [0, 100], "ticksuffix": "%", "gridcolor": "#e6eef7"},
                        yaxis={"autorange": "reversed", "automargin": True})
    st.plotly_chart(chart, config={"displayModeBar": False})

    rows = []
    for name in MODEL_FILES:
        risk = predictions.get(name)
        rows.append({"Model": name, "Risk": None if risk is None else risk.probability * 100,
                     "Threshold": None if risk is None else risk.threshold * 100,
                     "Class": "Unavailable" if risk is None else prediction_class(risk)})
    st.dataframe(rows, hide_index=True, column_config={
        name: st.column_config.NumberColumn(format="%.2f%%") for name in ("Risk", "Threshold")
    })


def main() -> None:
    st.title("Prediction Comparison")
    current = st.session_state.get("current_prediction")
    manual = st.session_state.get("manual_prediction")
    results = {}
    if manual is not None:
        results["Manual prediction"] = manual
    if current is not None:
        results["Current weather"] = current
    if not results:
        st.info("Use Predict Rainfall on the Weather Prediction page to start a comparison.")
        return
    source = st.radio("Prediction to compare", list(results), horizontal=True) if len(results) > 1 else next(iter(results))
    snapshot = results[source]
    st.caption(f"{snapshot.location.name} · {snapshot.source} · {forecast_period(snapshot.row.index[0])} · "
               f"Generated {snapshot.generated_at:%H:%M:%S} MYT")
    if snapshot is manual:
        predictions, issues = st.session_state.manual_comparison_result
    else:
        if "comparison_result" not in st.session_state:
            with st.spinner("Comparing the saved models…"):
                st.session_state.comparison_result = compare(snapshot)
        predictions, issues = st.session_state.comparison_result
    selected = snapshot.risk.model_name
    left, right = st.columns([1, 1.22], gap="medium")
    with left:
        st.subheader("Individual model predictions")
        show_cards(predictions, selected, issues)
    with right:
        st.subheader("Rainfall risk comparison")
        show_comparison(predictions, selected)


if __name__ == "__main__":
    main()
