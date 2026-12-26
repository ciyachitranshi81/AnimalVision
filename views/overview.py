import streamlit as st
import plotly.express as px

from modules.analytics import (
    load_dataset,
    get_overview,
    get_species_distribution,
    get_breed_distribution,
    get_image_dimension_analysis
)


def show_overview():

    st.title("AnimalVision")
    st.caption("Interactive Animal Image Analytics Platform")

    df = load_dataset()
    stats = get_overview(df)

    st.markdown("### Dataset Overview")

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Images", f"{stats['total_images']:,}")
    col2.metric("Animal Breeds", stats["total_breeds"])
    col3.metric("Valid Images", f"{stats['valid_images']:,}")
    col4.metric("Species", stats["total_species"])

    st.divider()

    # Species distribution
    st.subheader("Species Distribution")

    species_df = get_species_distribution(df)

    left, right = st.columns(2)

    with left:
        fig = px.pie(
            species_df,
            names="species",
            values="image_count",
            hole=0.55,
            title="Cat vs Dog Distribution",
            color="species",
            color_discrete_map={
                "Cat": "#A78BFA",
                "Dog": "#22D3EE"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="Species"
        )

        st.plotly_chart(fig, width="stretch")

    with right:
        breed_df = get_breed_distribution(df)

        fig = px.bar(
            breed_df,
            x="image_count",
            y="breed",
            color="species",
            orientation="h",
            title="Images by Breed",
            color_discrete_map={
                "Cat": "#A78BFA",
                "Dog": "#22D3EE"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis={"categoryorder": "total ascending"},
            height=650
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    # Image statistics
    st.subheader("Image Characteristics")

    dimensions = get_image_dimension_analysis(df)

    c1, c2 = st.columns(2)

    with c1:
        fig = px.bar(
            dimensions,
            x="species",
            y="average_width",
            color="species",
            title="Average Image Width",
            color_discrete_map={
                "Cat": "#A78BFA",
                "Dog": "#22D3EE"
            }
        )

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, width="stretch")

    with c2:
        fig = px.bar(
            dimensions,
            x="species",
            y="average_file_size_kb",
            color="species",
            title="Average Image Size (KB)",
            color_discrete_map={
                "Cat": "#A78BFA",
                "Dog": "#22D3EE"
            }
        )

        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("Dataset Health")

    health1, health2, health3 = st.columns(3)

    health1.metric("Valid Images", stats["valid_images"])
    health2.metric("Invalid Images", stats["invalid_images"])
    health3.metric(
        "Average File Size",
        f"{stats['average_file_size_kb']:.2f} KB"
    )

    st.success(
        "Dataset analysis loaded successfully from the processed CSV."
    )
