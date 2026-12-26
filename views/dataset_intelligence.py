
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.analytics import (
    load_dataset,
    get_overview,
    get_species_distribution,
    get_breed_distribution,
    get_image_dimension_analysis,
    get_class_imbalance
)


def show_dataset_intelligence():

    st.title("Dataset Intelligence")

    st.caption(
        "Advanced exploratory data analysis and dataset "
        "quality assessment for AnimalVision AI."
    )

    st.divider()

    # LOAD DATA

    try:
        df = load_dataset()
        overview = get_overview(df)

    except Exception as error:
        st.error(f"Unable to load dataset: {error}")
        return

    valid_df = df[df["image_valid"] == True].copy()

    # KPI SECTION

    st.subheader("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Images",
        f"{overview['total_images']:,}"
    )

    c2.metric(
        "Valid Images",
        f"{overview['valid_images']:,}"
    )

    c3.metric(
        "Breed Classes",
        overview["total_breeds"]
    )

    c4.metric(
        "Invalid Images",
        overview["invalid_images"]
    )

    st.divider()

    # SPECIES ANALYSIS

    st.subheader("Species Distribution")

    left, right = st.columns(2)

    species = get_species_distribution(df)

    with left:

        fig = px.pie(
            species,
            names="species",
            values="image_count",
            hole=0.55,
            title="Cat vs Dog Distribution",
            color_discrete_sequence=[
                "#B58AFF",
                "#7C83FD"
            ]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        species["percentage"] = (
            species["image_count"]
            / species["image_count"].sum()
            * 100
        )

        fig = px.bar(
            species,
            x="species",
            y="image_count",
            color="species",
            text="image_count",
            title="Species Image Count",
            color_discrete_sequence=[
                "#B58AFF",
                "#7C83FD"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # BREED ANALYSIS

    st.subheader("Breed Representation")

    breed_df = get_class_imbalance(df)

    breed_counts = (
        breed_df.groupby("breed", as_index=False)
        ["image_count"].sum()
    )

    breed_counts = breed_counts.sort_values(
        "image_count",
        ascending=False
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            breed_counts.head(15).sort_values(
                "image_count",
                ascending=True
            ),
            x="image_count",
            y="breed",
            orientation="h",
            title="Top 15 Breeds",
            color="image_count",
            color_continuous_scale="Purples"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.bar(
            breed_counts.tail(15),
            x="image_count",
            y="breed",
            orientation="h",
            title="Bottom 15 Breeds",
            color="image_count",
            color_continuous_scale="Purples"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    minimum = int(breed_counts["image_count"].min())
    maximum = int(breed_counts["image_count"].max())
    average = breed_counts["image_count"].mean()

    st.info(
        f"Breed representation ranges from {minimum} "
        f"to {maximum} images per breed. "
        f"Average: {average:.1f} images."
    )

    st.dataframe(
        breed_counts.rename(columns={
            "breed": "Breed",
            "image_count": "Image Count"
        }),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # IMAGE DIMENSION ANALYSIS

    st.subheader("Image Resolution Analysis")

    resolution = get_image_dimension_analysis(df)

    st.dataframe(
        resolution,
        width="stretch",
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            valid_df,
            x="width",
            nbins=30,
            title="Image Width Distribution",
            color_discrete_sequence=["#B58AFF"]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.histogram(
            valid_df,
            x="height",
            nbins=30,
            title="Image Height Distribution",
            color_discrete_sequence=["#7C83FD"]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # ASPECT RATIO

    st.subheader("Image Aspect Ratio Analysis")

    fig = px.histogram(
        valid_df,
        x="aspect_ratio",
        nbins=35,
        title="Image Aspect Ratio Distribution",
        color_discrete_sequence=["#B58AFF"]
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Width / Height",
        yaxis_title="Number of Images"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Aspect ratio below 1 indicates portrait images, "
        "above 1 indicates landscape images."
    )

    st.divider()

    # FILE SIZE

    st.subheader("Image File Size Analysis")

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            valid_df,
            x="file_size_kb",
            nbins=35,
            title="Image File Size Distribution",
            color_discrete_sequence=["#B58AFF"]
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="File Size (KB)"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.box(
            valid_df,
            x="species",
            y="file_size_kb",
            color="species",
            title="File Size by Species",
            color_discrete_sequence=[
                "#B58AFF",
                "#7C83FD"
            ]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # FORMAT AND COLOUR MODE

    st.subheader("Image Technical Properties")

    left, right = st.columns(2)

    with left:

        formats = (
            valid_df["format"]
            .value_counts()
            .reset_index()
        )

        formats.columns = ["Format", "Count"]

        fig = px.pie(
            formats,
            names="Format",
            values="Count",
            hole=0.5,
            title="Image Formats"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        modes = (
            valid_df["mode"]
            .value_counts()
            .reset_index()
        )

        modes.columns = ["Mode", "Count"]

        fig = px.bar(
            modes,
            x="Mode",
            y="Count",
            title="Image Colour Modes",
            color="Count",
            color_continuous_scale="Purples"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # DATASET SUMMARY

    st.subheader("Dataset Quality Summary")

    st.write(
        f"- Total records: {overview['total_images']:,}"
    )

    st.write(
        f"- Valid images: {overview['valid_images']:,}"
    )

    st.write(
        f"- Invalid images: {overview['invalid_images']:,}"
    )

    st.write(
        f"- Average resolution: "
        f"{overview['average_width']:.0f} × "
        f"{overview['average_height']:.0f} pixels"
    )

    st.write(
        f"- Average file size: "
        f"{overview['average_file_size_kb']:.2f} KB"
    )

    st.success(
        "Dataset Intelligence analysis completed."
    )
