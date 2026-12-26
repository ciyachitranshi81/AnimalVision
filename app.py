
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image, ImageDraw

from views.ai_prediction import show_ai_prediction
from views.model_performance import show_model_performance
from views.prediction_history import show_prediction_history
from views.dataset_intelligence import show_dataset_intelligence


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AnimalVision | AI Analytics",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path("data/raw")
CSV = Path("data/processed/animalvision_metadata.csv")
TRIMAP_DIR = ROOT / "annotations/trimaps"


# ============================================================
# GLOBAL THEME
# ============================================================

st.markdown("""
<style>

/* GLOBAL BACKGROUND */

.stApp {
    background:
        radial-gradient(ellipse at top left, #25213b 0%, transparent 42%),
        linear-gradient(135deg, #0b0d17 0%, #111426 55%, #171326 100%);
    color: #f4f0ff;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* TYPOGRAPHY */

h1 {
    color: #f4d9ff !important;
    font-weight: 800 !important;
    letter-spacing: -1.2px;
}

h2, h3 {
    color: #d9b8ff !important;
    font-weight: 700 !important;
}

p, label {
    color: #e5e0f2;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #151629 0%,
        #10111e 100%
    );
    border-right: 1px solid #302c49;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: #e7c5ff !important;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #20243a,
        #191c2d
    );
    border: 1px solid #393653;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    transition: all 0.25s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #b58aff;
    transform: translateY(-3px);
    box-shadow: 0 10px 28px rgba(181, 138, 255, 0.12);
}

[data-testid="stMetricLabel"] {
    color: #b9b5d0 !important;
}

[data-testid="stMetricValue"] {
    color: #f3d9ff !important;
    font-weight: 800;
}

/* CHARTS AND TABLES */

[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"] {
    background: #171a2a;
    border: 1px solid #302e49;
    border-radius: 14px;
    padding: 8px;
}

/* INPUTS */

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #20243a;
    border-color: #45405f;
    border-radius: 10px;
}

.stTextInput input,
.stTextArea textarea {
    background-color: #20243a;
    color: #f4f0ff;
    border-radius: 10px;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        100deg,
        #9874d8,
        #c18bd2
    );
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.2rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        100deg,
        #ad8bea,
        #d39ae3
    );
    border: none;
    transform: translateY(-2px);
}

/* DIVIDERS */

hr {
    border-color: #35314d;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: #191c2e;
    border: 1px dashed #71608e;
    border-radius: 14px;
    padding: 12px;
}

/* CAPTIONS */

[data-testid="stCaptionContainer"] {
    color: #aaa6c3;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* SIDEBAR NAVIGATION */

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #ded8f0;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv(CSV)


@st.cache_data
def get_image_paths():
    return {
        p.name: p
        for p in ROOT.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg"]
    }


df = load_data()
image_paths = get_image_paths()


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title("🐾 AnimalVision")

st.caption(
    "COMPUTER VISION  •  PET ANALYTICS  •  IMAGE SEGMENTATION"
)

st.markdown(
    """
    <div style="
        background: linear-gradient(100deg, #25213b, #20243a);
        border: 1px solid #393653;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 25px;
    ">
        <div style="
            color: #e7c5ff;
            font-size: 19px;
            font-weight: 700;
        ">
            Intelligent Animal Recognition & Analytics
        </div>
        <div style="
            color: #b9b5d0;
            font-size: 13px;
            margin-top: 6px;
        ">
            Explore pet breeds, analyse image datasets,
            evaluate deep learning performance and
            generate AI-powered predictions.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div style="padding: 8px 0 18px 0;">
        <div style="
            font-size: 25px;
            font-weight: 800;
            color: #e7c5ff;
        ">
            🐾 AnimalVision
        </div>
        <div style="
            font-size: 11px;
            color: #aaa6c3;
            letter-spacing: 2px;
        ">
            AI ANALYTICS PLATFORM
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.caption("WORKSPACE")

pages = [
    "Overview",
    "Breed Analytics",
    "Image Explorer",
    "AI Prediction",
    "Model Performance",
    "Prediction History",
    "Dataset Intelligence"
]

page = st.sidebar.radio(
    "Navigation",
    pages,
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    <div style="
        background: #20243a;
        padding: 14px;
        border-radius: 12px;
        border: 1px solid #393653;
    ">
        <div style="
            color: #e7c5ff;
            font-weight: 700;
        ">
            Model Information
        </div>
        <div style="
            color: #b9b5d0;
            font-size: 12px;
            margin-top: 7px;
        ">
            Architecture: MobileNetV3-Large<br>
            Framework: PyTorch<br>
            Classes: 37 Pet Breeds
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

st.sidebar.caption("AnimalVision | Built with Python & Streamlit")



# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.header("Dashboard Overview")

    st.caption(
        "A comprehensive overview of the AnimalVision "
        "Oxford-IIIT Pet Dataset and its annotations."
    )

    # DATASET STATISTICS

    total_images = df["filename"].nunique()
    total_annotations = len(df)
    total_breeds = df["breed"].nunique()

    cat_count = int((df["animal"] == "cat").sum())
    dog_count = int((df["animal"] == "dog").sum())

    trimap_count = int(df["trimap_available"].sum())
    trimap_percentage = (
        trimap_count / total_annotations * 100
        if total_annotations else 0
    )

    average_bbox = df["bbox_ratio"].mean()

    # KPI CARDS

    st.subheader("Dataset at a Glance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Annotated Images",
        f"{total_images:,}"
    )

    c2.metric(
        "Pet Breeds",
        f"{total_breeds}"
    )

    c3.metric(
        "Dog Records",
        f"{dog_count:,}",
        f"{dog_count / total_annotations:.1%} of records"
    )

    c4.metric(
        "Cat Records",
        f"{cat_count:,}",
        f"{cat_count / total_annotations:.1%} of records"
    )

    st.divider()

    # ADDITIONAL DATASET METRICS

    st.subheader("Annotation Statistics")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Annotation Records",
        f"{total_annotations:,}"
    )

    m2.metric(
        "Trimap Availability",
        f"{trimap_percentage:.1f}%"
    )

    m3.metric(
        "Average Bounding Box",
        f"{average_bbox:.2%}"
    )

    st.divider()

    # SPECIES DISTRIBUTION

    st.subheader("Species Distribution")

    left, right = st.columns(2)

    species_counts = (
        df["animal"]
        .value_counts()
        .rename_axis("Species")
        .reset_index(name="Images")
    )

    with left:

        fig = px.pie(
            species_counts,
            names="Species",
            values="Images",
            hole=0.62,
            color="Species",
            color_discrete_map={
                "cat": "#C18BD2",
                "dog": "#65A6BD"
            },
            title="Cat vs Dog Distribution"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E5E0F2"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        fig = px.bar(
            species_counts,
            x="Species",
            y="Images",
            color="Species",
            text="Images",
            color_discrete_map={
                "cat": "#C18BD2",
                "dog": "#65A6BD"
            },
            title="Annotated Records by Species"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # BREED DISTRIBUTION

    st.subheader("Breed Representation")

    breed_counts = (
        df.groupby(["breed", "animal"])
        .size()
        .reset_index(name="Images")
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Top 10 Breeds")

        top_breeds = (
            breed_counts.groupby("breed")["Images"]
            .sum()
            .nlargest(10)
            .sort_values()
            .reset_index()
        )

        fig = px.bar(
            top_breeds,
            x="Images",
            y="breed",
            orientation="h",
            color="Images",
            color_continuous_scale="Purples",
            title="Most Represented Breeds"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Breed",
            xaxis_title="Annotated Images"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.markdown("#### Bottom 10 Breeds")

        bottom_breeds = (
            breed_counts.groupby("breed")["Images"]
            .sum()
            .nsmallest(10)
            .sort_values(ascending=False)
            .reset_index()
        )

        fig = px.bar(
            bottom_breeds,
            x="Images",
            y="breed",
            orientation="h",
            color="Images",
            color_continuous_scale="Purples",
            title="Least Represented Breeds"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Breed",
            xaxis_title="Annotated Images"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # IMAGE ANNOTATION ANALYSIS

    st.subheader("Image Annotation Analysis")

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            df,
            x="bbox_ratio",
            nbins=30,
            title="Bounding Box Coverage Distribution",
            color_discrete_sequence=["#B58AFF"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Bounding Box / Image Area",
            yaxis_title="Number of Records"
        )

        fig.update_xaxes(tickformat=".0%")

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        trimap_data = pd.DataFrame({
            "Status": ["Available", "Unavailable"],
            "Records": [
                trimap_count,
                total_annotations - trimap_count
            ]
        })

        fig = px.pie(
            trimap_data,
            names="Status",
            values="Records",
            hole=0.58,
            color="Status",
            color_discrete_map={
                "Available": "#B58AFF",
                "Unavailable": "#55516B"
            },
            title="Segmentation Trimap Coverage"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # DATASET QUALITY

    st.subheader("Dataset Quality Report")

    missing_values = int(df.isnull().sum().sum())
    duplicate_records = int(df.duplicated().sum())

    quality_col1, quality_col2, quality_col3 = st.columns(3)

    quality_col1.metric(
        "Missing Values",
        missing_values
    )

    quality_col2.metric(
        "Duplicate Records",
        duplicate_records
    )

    quality_col3.metric(
        "Valid Trimaps",
        f"{trimap_count:,}"
    )

    if missing_values == 0 and duplicate_records == 0:

        st.success(
            "No missing values or duplicate annotation records "
            "were detected in the metadata."
        )

    else:

        st.warning(
            "The metadata contains missing values or duplicate "
            "records. Review the dataset before model development."
        )

    st.divider()

    # DATASET PREVIEW

    st.subheader("Dataset Preview")

    st.caption(
        "Explore a sample of the underlying annotation records."
    )

    st.dataframe(
        df.head(20),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "AnimalVision | Dataset analytics powered by "
        "Pandas and Plotly."
    )

# ============================================================
# BREED ANALYTICS PAGE
# ============================================================

elif page == "Breed Analytics":

    st.header("Breed Analytics")

    st.caption(
        "Compare breed representation across the dataset."
    )

    counts = (
        df.groupby(["breed", "animal"])
        .size()
        .reset_index(name="objects")
    )

    fig = px.bar(
        counts,
        x="breed",
        y="objects",
        color="animal",
        barmode="group",
        title="Distribution Across 37 Pet Breeds",
        color_discrete_sequence=[
            "#c18bd2",
            "#65a6bd"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_tickangle=-55
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    st.subheader("Breed Details")

    breed = st.selectbox(
        "Select a breed",
        sorted(df["breed"].unique())
    )

    subset = df[df["breed"] == breed]

    a, b, c = st.columns(3)

    a.metric(
        "Annotated Objects",
        len(subset)
    )

    b.metric(
        "Animal Type",
        subset.iloc[0]["animal"].title()
    )

    c.metric(
        "Average Bounding Box Ratio",
        f"{subset['bbox_ratio'].mean():.2%}"
    )

    st.dataframe(
        subset,
        width="stretch",
        hide_index=True
    )


# ============================================================
# IMAGE EXPLORER PAGE
# ============================================================

elif page == "Image Explorer":

    st.header("Pet Image Explorer")

    st.caption(
        "Explore original animal images and their annotations."
    )

    breed = st.selectbox(
        "Choose a breed",
        sorted(df["breed"].unique())
    )

    subset = df[df["breed"] == breed]

    filenames = sorted(
        subset["filename"].unique()
    )

    filename = st.selectbox(
        "Choose an image",
        filenames
    )

    path = image_paths.get(filename)

    if path:

        with Image.open(path) as source:
            img = source.convert("RGB")

        rows = subset[
            subset["filename"] == filename
        ]

        draw = ImageDraw.Draw(img)

        for _, row in rows.iterrows():

            draw.rectangle(
                [
                    row["xmin"],
                    row["ymin"],
                    row["xmax"],
                    row["ymax"]
                ],
                outline="#ff4da6",
                width=4
            )

        left, right = st.columns(2)

        with left:

            st.subheader(
                "Original Image + Bounding Box"
            )

            st.image(
                img,
                width="stretch"
            )

        with right:

            st.subheader("Segmentation Trimap")

            mask_path = (
                TRIMAP_DIR /
                f"{Path(filename).stem}.png"
            )

            if mask_path.exists():

                st.image(
                    str(mask_path),
                    caption="Oxford-IIIT Pet Segmentation Trimap",
                    width="stretch"
                )

            else:

                st.warning(
                    "Trimap not available."
                )

        st.divider()

        st.subheader("Annotation Details")

        st.dataframe(
            rows,
            width="stretch",
            hide_index=True
        )

    else:

        st.error("Image file not found.")


# ============================================================
# AI PREDICTION PAGE
# ============================================================

elif page == "AI Prediction":

    show_ai_prediction()


# ============================================================
# MODEL PERFORMANCE PAGE
# ============================================================

elif page == "Model Performance":

    show_model_performance()


# ============================================================
# PREDICTION HISTORY PAGE
# ============================================================

elif page == "Prediction History":

    show_prediction_history()


# ============================================================
# DATASET INTELLIGENCE PAGE
# ============================================================

elif page == "Dataset Intelligence":

    show_dataset_intelligence()
