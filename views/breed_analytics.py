import streamlit as st
import plotly.express as px
import pandas as pd

from modules.analytics import load_dataset


def show_breed_analytics():

    st.title("Breed Analytics")
    st.caption(
        "Explore breed-level distributions, comparisons and dataset balance."
    )

    # Load validated dataset
    df = load_dataset()
    df = df[df["image_valid"] == True].copy()

    # Species filter
    st.subheader("Analytics Filters")

    selected_species = st.selectbox(
        "Select species",
        ["All", "Cat", "Dog"]
    )

    if selected_species != "All":
        df = df[df["species"] == selected_species]

    # Breed statistics
    breed_stats = (
        df.groupby(["species", "breed"])
        .agg(image_count=("image_name", "count"))
        .reset_index()
        .sort_values("image_count", ascending=False)
        .reset_index(drop=True)
    )

    if breed_stats.empty:
        st.warning("No breed records available.")
        return

    total_images = len(df)
    total_breeds = breed_stats["breed"].nunique()
    average_count = breed_stats["image_count"].mean()

    # KPI cards
    st.divider()
    st.subheader("Breed Dataset Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Images",
        f"{total_images:,}"
    )

    col2.metric(
        "Breeds Analysed",
        total_breeds
    )

    col3.metric(
        "Average Images per Breed",
        f"{average_count:.1f}"
    )

    st.divider()

    # Breed distribution chart
    st.subheader("Image Distribution by Breed")

    distribution_fig = px.bar(
        breed_stats.sort_values("image_count"),
        x="image_count",
        y="breed",
        color="species",
        orientation="h",
        color_discrete_map={
            "Cat": "#A78BFA",
            "Dog": "#22D3EE"
        },
        labels={
            "image_count": "Number of Images",
            "breed": "Breed",
            "species": "Species"
        },
        hover_data=["species", "image_count"]
    )

    distribution_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(500, len(breed_stats) * 24),
        margin=dict(l=20, r=20, t=30, b=30),
        legend_title="Species"
    )

    st.plotly_chart(
        distribution_fig,
        width="stretch"
    )

    st.divider()

    # Breed rankings
    st.subheader("Breed Rankings")

    top_col, bottom_col = st.columns(2)

    with top_col:
        st.markdown("#### Top 10 Breeds")

        top_breeds = breed_stats.head(10)

        st.dataframe(
            top_breeds,
            width="stretch",
            hide_index=True
        )

    with bottom_col:
        st.markdown("#### Bottom 10 Breeds")

        bottom_breeds = (
            breed_stats.tail(10)
            .sort_values("image_count")
        )

        st.dataframe(
            bottom_breeds,
            width="stretch",
            hide_index=True
        )

    st.divider()

    # Class distribution analysis
    st.subheader("Class Distribution Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Distribution of Images Across Breeds")

        histogram_fig = px.histogram(
            breed_stats,
            x="image_count",
            nbins=12,
            labels={
                "image_count": "Images per Breed"
            }
        )

        histogram_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=450,
            showlegend=False
        )

        st.plotly_chart(
            histogram_fig,
            width="stretch"
        )

    with col2:

        st.markdown("#### Image Count Spread by Species")

        spread_fig = px.box(
            breed_stats,
            x="species",
            y="image_count",
            color="species",
            points="all",
            hover_name="breed",
            color_discrete_map={
                "Cat": "#A78BFA",
                "Dog": "#22D3EE"
            },
            title="Image Count Distribution Across Species",
            labels={
                "species": "Animal Species",
                "image_count": "Images per Breed",
                "breed": "Breed"
            },
            category_orders={
                "species": ["Cat", "Dog"]
            }
        )

        spread_fig.update_traces(
            jitter=0.35,
            pointpos=0,
            marker=dict(
                size=8,
                opacity=0.8
            )
        )

        spread_fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=450,
            showlegend=False,
            yaxis=dict(
                title="Number of Images per Breed",
                range=[180, 202],
                gridcolor="#263247"
            ),
            xaxis=dict(
                title="Animal Species"
            )
        )

        st.plotly_chart(
            spread_fig,
            width="stretch"
        )

    st.divider()

    # Statistical summary
    st.subheader("Species Statistical Comparison")

    species_summary = (
        breed_stats.groupby("species")["image_count"]
        .agg(
            Total_Breeds="count",
            Mean="mean",
            Median="median",
            Minimum="min",
            Maximum="max",
            Standard_Deviation="std"
        )
        .round(2)
        .reset_index()
    )

    st.dataframe(
        species_summary,
        width="stretch",
        hide_index=True
    )

    st.divider()

    # Dataset insights
    st.subheader("Dataset Insights")

    highest = breed_stats.loc[
        breed_stats["image_count"].idxmax()
    ]

    lowest = breed_stats.loc[
        breed_stats["image_count"].idxmin()
    ]

    st.info(
        f"Most represented breed: {highest['breed']} "
        f"({highest['image_count']} images)."
    )

    st.info(
        f"Least represented breed: {lowest['breed']} "
        f"({lowest['image_count']} images)."
    )

    st.caption(
        "All statistics and visualisations are calculated "
        "from the validated Oxford-IIIT Pet Dataset."
    )
