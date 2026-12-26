
import streamlit as st
from PIL import Image
from pathlib import Path

from modules.prediction_history import save_prediction
from modules.model_predictor import predict_breed
from modules.gradcam import generate_gradcam


def show_ai_prediction():

    st.title("AI Breed Prediction")
    st.caption(
        "Identify cat and dog breeds using MobileNetV3 "
        "with Explainable AI visualisation."
    )

    st.divider()

    # Upload section
    st.subheader("Upload Animal Image")

    uploaded_file = st.file_uploader(
        "Choose a cat or dog image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image for better prediction results."
    )

    if uploaded_file is None:
        st.info("Upload an image to discover its predicted breed.")

        st.markdown("""
        **How it works**

        1. Upload a cat or dog image.
        2. MobileNetV3 analyses the image.
        3. View the top five predicted breeds.
        4. Explore the Grad-CAM visual explanation.
        5. Your prediction is saved to prediction history.
        """)
        return

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded animal image",
        width="stretch"
    )

    if st.button("Analyse Image", type="primary", use_container_width=True):

        try:
            with st.spinner("Analysing image with MobileNetV3..."):

                predictions = predict_breed(image)
                explanation = generate_gradcam(image)

                image_name = Path(uploaded_file.name).name

                save_prediction(
                    image_name,
                    predictions
                )

            best = predictions[0]

            st.success("Analysis completed and prediction saved!")

            # Main prediction result
            st.divider()
            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Breed",
                    best["breed"].replace("_", " ").title()
                )

            with col2:
                st.metric(
                    "Prediction Score",
                    f"{best['confidence']:.2%}"
                )

            st.progress(
                float(best["confidence"]),
                text="Top prediction score"
            )

            # Top 5 predictions
            st.divider()
            st.subheader("Top 5 Breed Predictions")

            for index, item in enumerate(predictions, start=1):

                breed = item["breed"].replace("_", " ").title()
                confidence = float(item["confidence"])

                st.markdown(
                    f"**{index}. {breed} — {confidence:.2%}**"
                )

                st.progress(confidence)

            # Grad-CAM
            st.divider()
            st.subheader("Explainable AI — Grad-CAM")

            st.caption(
                "The heatmap highlights image regions associated "
                "with the model's selected prediction."
            )

            left, right = st.columns(2)

            with left:
                st.image(
                    explanation["heatmap"],
                    caption="Grad-CAM Heatmap",
                    width="stretch"
                )

            with right:
                st.image(
                    explanation["overlay"],
                    caption="Grad-CAM Overlay",
                    width="stretch"
                )

            st.caption(
                "Grad-CAM is an approximate visual explanation, "
                "not proof of the model's reasoning."
            )

            st.info(
                "Prediction scores are model probabilities and "
                "are not necessarily calibrated confidence scores."
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")
