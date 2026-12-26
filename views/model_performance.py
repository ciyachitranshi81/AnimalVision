
from pathlib import Path

import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def show_model_performance():

    st.title("Model Performance")
    st.caption(
        "Evaluation and training analysis of the "
        "AnimalVision MobileNetV3-Large model."
    )

    with open(REPORTS / "test_metrics.json") as file:
        metrics = json.load(file)

    history = pd.read_csv(REPORTS / "training_history.csv")

    with open(REPORTS / "classification_report.json") as file:
        report = json.load(file)

    confusion = np.load(REPORTS / "confusion_matrix.npy")

    # KPI metrics
    st.subheader("Model Evaluation")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Accuracy", f"{metrics['test_accuracy']:.2%}")
    c2.metric(
        "Validation Accuracy",
        f"{metrics['best_validation_accuracy']:.2%}"
    )
    c3.metric("Test Samples", f"{metrics['test_samples']:,}")
    c4.metric("Breed Classes", metrics["classes"])

    st.divider()

    # Training curves
    st.subheader("Training Progress")

    left, right = st.columns(2)

    with left:
        fig = px.line(
            history,
            x="epoch",
            y=["train_loss", "val_loss"],
            markers=True,
            title="Training vs Validation Loss",
            labels={
                "value": "Loss",
                "epoch": "Epoch",
                "variable": "Metric"
            }
        )

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, width="stretch")

    with right:
        fig = px.line(
            history,
            x="epoch",
            y="val_accuracy",
            markers=True,
            title="Validation Accuracy",
            labels={
                "val_accuracy": "Accuracy",
                "epoch": "Epoch"
            }
        )

        fig.update_layout(template="plotly_dark")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    st.divider()

    # Aggregate metrics
    st.subheader("Classification Metrics")

    summary = pd.DataFrame([
        {
            "Metric": "Precision",
            "Macro Average": report["macro avg"]["precision"],
            "Weighted Average": report["weighted avg"]["precision"]
        },
        {
            "Metric": "Recall",
            "Macro Average": report["macro avg"]["recall"],
            "Weighted Average": report["weighted avg"]["recall"]
        },
        {
            "Metric": "F1 Score",
            "Macro Average": report["macro avg"]["f1-score"],
            "Weighted Average": report["weighted avg"]["f1-score"]
        }
    ])

    st.dataframe(
        summary.style.format({
            "Macro Average": "{:.2%}",
            "Weighted Average": "{:.2%}"
        }),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # Breed-level performance
    st.subheader("Breed-Level Performance")

    breed_rows = []

    for breed, values in report.items():
        if isinstance(values, dict) and "f1-score" in values:
            breed_rows.append({
                "Breed": breed.replace("_", " ").title(),
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1 Score": values["f1-score"],
                "Support": values["support"]
            })

    breed_df = pd.DataFrame(breed_rows)

    selected_metric = st.selectbox(
        "Choose performance metric",
        ["Precision", "Recall", "F1 Score"]
    )

    breed_df = breed_df.sort_values(
        selected_metric,
        ascending=True
    )

    fig = px.bar(
        breed_df,
        x=selected_metric,
        y="Breed",
        orientation="h",
        color=selected_metric,
        color_continuous_scale="Purples",
        title=f"Breed-wise {selected_metric}"
    )

    fig.update_layout(
        template="plotly_dark",
        height=900
    )

    fig.update_xaxes(range=[0, 1])

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        breed_df.style.format({
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    with open(ROOT / "models" / "classes.json") as file:
        classes = json.load(file)

    if confusion.shape == (len(classes), len(classes)):

        fig = px.imshow(
            confusion,
            x=classes,
            y=classes,
            color_continuous_scale="Purples",
            labels={
                "x": "Predicted Breed",
                "y": "Actual Breed",
                "color": "Samples"
            },
            title="37-Class Confusion Matrix"
        )

        fig.update_layout(
            template="plotly_dark",
            height=900
        )

        fig.update_xaxes(tickangle=-90)

        st.plotly_chart(fig, width="stretch")

    else:
        st.error(
            "Confusion matrix dimensions do not match "
            "the model's class labels."
        )

    st.caption(
        "Evaluation metrics are based on the saved test-set "
        "classification report."
    )
