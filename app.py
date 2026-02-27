import streamlit as st
from PIL import Image
import cv2
import numpy as np
import torch
from utils import load_models, detect_text, recognize_text

st.set_page_config(page_title="Corporate OCR System", layout="wide")

st.title("📄 Corporate OCR System")
st.write("Upload Invoice / Document / Form Image")

# -----------------------
# LOAD MODELS (CACHED)
# -----------------------
@st.cache_resource
def get_models():
    return load_models()

processor, model, reader, device = get_models()

# Show device info
st.sidebar.success(f"Using Device: {device}")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with st.spinner("Running OCR..."):
            boxes = detect_text(image, reader)
            results = recognize_text(image, boxes, processor, model, device)

        image_np = np.array(image)

        # Draw bounding boxes
        for bbox, text in results:
            pts = np.array(bbox).astype(int)

            cv2.polylines(image_np, [pts], True, (0, 255, 0), 2)

            x, y = pts[0]
            cv2.putText(
                image_np,
                text,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
                cv2.LINE_AA
            )

        with col2:
            st.image(image_np, caption="OCR Output", use_container_width=True)

        # Recognized text display
        st.subheader("📜 Recognized Text")

        extracted_text = "\n".join([text for _, text in results])
        st.text_area("Output Text", extracted_text, height=250)

        # Download button
        st.download_button(
            label="⬇ Download Text File",
            data=extracted_text,
            file_name="ocr_output.txt",
            mime="text/plain"
        )

        st.success(f"Detected {len(results)} text regions")

    except Exception as e:
        st.error("Something went wrong during OCR processing.")
        st.exception(e)