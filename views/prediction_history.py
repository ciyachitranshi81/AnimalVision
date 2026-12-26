
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.prediction_history import get_prediction_history


def show_prediction_history():

    st.title("Prediction History")

    st.caption(
        "Explore previously analysed animal images "
        "and their AI prediction results."
    )

    records = get_prediction_history()

    if not records:
        st.info(
            "No predictions recorded yet. "
            "Visit AI Prediction and analyse an image first."
        )
        return

    df = pd.DataFrame(records)

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    df["display_breed"] = (
        df["predicted_breed"]
        .str.replace("_", " ")
        .str.title()
    )

    total = len(df)

    average_confidence = df["confidence"].mean()

    unique_breeds = df["predicted_breed"].nunique()

    # KPI CARDS

    st.subheader("Prediction Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Predictions",
        f"{total:,}"
    )

    c2.metric(
        "Average Confidence",
        f"{average_confidence:.2%}"
    )

    c3.metric(
        "Unique Predicted Breeds",
        unique_breeds
    )

    st.divider()

    # FILTER

    st.subheader("Prediction Filters")

    breeds = sorted(df["display_breed"].unique())

    selected_breed = st.selectbox(
        "Filter by predicted breed",
        ["All Breeds"] + breeds
    )

    filtered = df.copy()

    if selected_breed != "All Breeds":

        filtered = filtered[
            filtered["display_breed"] == selected_breed
        ]

    st.divider()

    # CHARTS

    left, right = st.columns(2)

    with left:

        st.subheader("Most Predicted Breeds")

        breed_counts = (
            filtered["display_breed"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        breed_counts.columns = [
            "Breed",
            "Predictions"
        ]

        fig = px.bar(
            breed_counts.sort_values("Predictions"),
            x="Predictions",
            y="Breed",
            orientation="h",
            color="Predictions",
            color_continuous_scale="Purples",
            title="Prediction Frequency"
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.subheader("Confidence Distribution")

        fig = px.histogram(
            filtered,
            x="confidence",
            nbins=10,
            title="Prediction Confidence",
            color_discrete_sequence=["#b58aff"]
        )

        fig.update_layout(
            template="plotly_dark"
        )

        fig.update_xaxes(
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # RECORD TABLE

    st.subheader("Prediction Records")

    display_df = filtered[
        [
            "id",
            "image_name",
            "display_breed",
            "confidence",
            "created_at"
        ]
    ].copy()

    display_df.columns = [
        "ID",
        "Image",
        "Predicted Breed",
        "Confidence",
        "Date"
    ]

    display_df["Confidence"] = (
        display_df["Confidence"].map(
            lambda value: f"{value:.2%}"
        )
    )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Historical confidence values represent model "
        "probabilities, not guaranteed correctness."
    )
