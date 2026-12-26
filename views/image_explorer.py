import math
import streamlit as st
import pandas as pd

from modules.analytics import load_dataset


def show_image_explorer():

    st.title("Animal Image Explorer")
    st.caption("Explore real photographs from the Oxford-IIIT Pet Dataset.")

    df = load_dataset()
    df = df[df["image_valid"] == True].copy()

    # Filters
    st.subheader("Find an Animal")

    col1, col2, col3 = st.columns(3)

    with col1:
        species_options = ["All", "Cat", "Dog"]
        selected_species = st.selectbox(
            "Species",
            species_options
        )

    if selected_species == "All":
        available_breeds = sorted(df["breed"].unique())
    else:
        available_breeds = sorted(
            df[df["species"] == selected_species]["breed"].unique()
        )

    with col2:
        selected_breed = st.selectbox(
            "Breed",
            ["All"] + available_breeds
        )

    with col3:
        search = st.text_input(
            "Search breed",
            placeholder="e.g. Persian, Beagle..."
        )

    # Apply filters
    filtered = df.copy()

    if selected_species != "All":
        filtered = filtered[
            filtered["species"] == selected_species
        ]

    if selected_breed != "All":
        filtered = filtered[
            filtered["breed"] == selected_breed
        ]

    if search:
        filtered = filtered[
            filtered["breed"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    st.divider()

    st.markdown(
        f"**{len(filtered):,} images found**"
    )

    # Pagination
    page_size = 12

    total_pages = max(
        1,
        math.ceil(len(filtered) / page_size)
    )

    page = st.number_input(
        "Page",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1
    )

    start = (page - 1) * page_size

    page_data = filtered.iloc[
        start:start + page_size
    ]

    # Image gallery
    if page_data.empty:
        st.warning("No images match your search.")
        return

    columns = st.columns(3)

    for index, (_, animal) in enumerate(page_data.iterrows()):

        with columns[index % 3]:

            st.image(
                animal["image_path"],
                width="stretch"
            )

            st.markdown(f"**{animal['breed']}**")
            st.caption(f"Species: {animal['species']}")

    st.divider()

    st.caption(
        f"Page {page} of {total_pages}"
    )
