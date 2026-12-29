
"""
CIFAR-10 Image Classification Demo
Run: streamlit run app.py
"""

from pathlib import Path
from time import perf_counter

import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import load_vision_model, predict_image, validate_image_upload


PROJECT_DIR = Path(__file__).resolve().parent
CONFUSION_MATRIX_PATH = PROJECT_DIR / "artifacts" / "confusion_matrix.png"

st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="ï¿½ï¿½ï¸",
    layout="centered",
)

st.title("CIFAR-10 Image Classifier")

st.write(
    "Upload an image to see how a ResNet18 model classifies it "
    "into one of the ten CIFAR-10 categories."
)

st.info(
    "This model was trained on a small CIFAR-10 classroom subset. "
    "Unrelated real-world images may receive misleading predictions."
)


@st.cache_resource
def get_model_bundle():
    return load_vision_model()


uploaded_file = st.file_uploader(
    "Choose a PNG or JPEG image",
    type=["png", "jpg", "jpeg"],
    help="Maximum allowed dimensions: 2048 x 2048 pixels.",
)

if uploaded_file is None:
    st.caption("Choose an image above to begin.")
else:
    try:
        with Image.open(uploaded_file) as opened_image:
            opened_image.verify()

        uploaded_file.seek(0)

        with Image.open(uploaded_file) as opened_image:
            image = opened_image.convert("RGB")

        if not validate_image_upload(image):
            st.error(
                "Invalid image. Please upload a valid image "
                "with dimensions no larger than 2048 x 2048 pixels."
            )
        else:
            st.image(
                image,
                caption=f"Uploaded image: {image.width} x {image.height}",
                width=320,
            )

            try:
                with st.spinner("Loading model and generating prediction..."):
                    model, image_transform, class_names = get_model_bundle()

                start_time = perf_counter()

                predictions = predict_image(
                    image,
                    model,
                    image_transform,
                    class_names,
                )

                inference_time_ms = (perf_counter() - start_time) * 1000

                if not predictions:
                    st.error("The model did not return any predictions.")
                else:
                    top_prediction = predictions[0]
                    confidence = float(top_prediction["confidence"])

                    st.subheader("Prediction")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Predicted class",
                            top_prediction["class_name"],
                        )

                    with col2:
                        st.metric(
                            "Model confidence",
                            f"{confidence:.1%}",
                        )

                    st.progress(
                        max(0.0, min(1.0, confidence)),
                        text=f"Top prediction score: {confidence:.1%}",
                    )

                    if confidence < 0.50:
                        st.warning(
                            "Low confidence: the model is not strongly "
                            "confident in this prediction."
                        )
                    else:
                        st.info(
                            "The model produced a relatively high confidence "
                            "score. This does not guarantee correctness."
                        )

                    st.subheader("Top three predictions")

                    st.dataframe(
                        predictions,
                        hide_index=True,
                        width="stretch",
                    )

                    st.caption(
                        f"Inference time: {inference_time_ms:.2f} ms. "
                        "Confidence scores are model probabilities, "
                        "not guarantees of correctness."
                    )

            except FileNotFoundError as error:
                st.error("The trained model checkpoint was not found.")
                st.code("python train.py --per-class 30 --epochs 2")
                st.caption(str(error))

            except (ValueError, RuntimeError) as error:
                st.error(f"Prediction failed: {error}")

    except (UnidentifiedImageError, OSError, ValueError):
        st.error(
            "This file could not be read as an image. "
            "Please choose a valid PNG or JPEG file."
        )


st.divider()

with st.expander("View model evaluation: confusion matrix"):
    if CONFUSION_MATRIX_PATH.is_file():
        st.image(
            str(CONFUSION_MATRIX_PATH),
            caption="Confusion matrix from the initial diagnostic test evaluation.",
            width="stretch",
        )
    else:
        st.caption(
            "Confusion matrix not found. Run the training script "
            "to generate evaluation artifacts."
        )

st.caption(
    "Educational demonstration only. Do not use predictions for "
    "medical, financial, safety-critical, or other consequential decisions."
)
