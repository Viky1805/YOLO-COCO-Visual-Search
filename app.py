
import streamlit as st
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from PIL import Image

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🎯",
    layout="wide"
)

# -------------------------------
# TITLE
# -------------------------------
st.title("🎯 YOLO Object Detection System")
st.write(
    "Real-time object detection using YOLO "
    "and Deep Learning."
)

st.divider()

# -------------------------------
# DEVICE CONFIGURATION
# -------------------------------
device = 0 if torch.cuda.is_available() else "cpu"

if device == 0:
    st.success(
        f"GPU Enabled: {torch.cuda.get_device_name(0)}"
    )
else:
    st.warning("GPU not detected. Running on CPU.")

# -------------------------------
# LOAD YOLO MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

try:
    model = load_model()
    st.success("YOLO model loaded successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# -------------------------------
# SIDEBAR SETTINGS
# -------------------------------
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05
)

image_size = st.sidebar.selectbox(
    "Image Size",
    [320, 416, 512, 640],
    index=1
)

# -------------------------------
# IMAGE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    st.subheader("Uploaded Image")

    # -------------------------------
    # OBJECT DETECTION
    # -------------------------------
    if st.button("Start Object Detection"):

        with st.spinner("Detecting objects..."):

            results = model.predict(
                source=image_array,
                conf=confidence,
                imgsz=image_size,
                device=device,
                verbose=False
            )

            result = results[0]

            # Convert detection image to RGB
            output_image = cv2.cvtColor(
                result.plot(),
                cv2.COLOR_BGR2RGB
            )

        st.subheader("Detection Results")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image_array,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                output_image,
                caption="Detected Objects",
                use_container_width=True
            )

        # -------------------------------
        # DISPLAY DETECTION DETAILS
        # -------------------------------
        st.subheader("Detected Object Details")

        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:

            detection_data = []

            for box in boxes:
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]
                score = float(box.conf[0].item())

                detection_data.append({
                    "Object": class_name,
                    "Confidence": f"{score * 100:.2f}%"
                })

            st.dataframe(
                detection_data,
                use_container_width=True
            )

            st.metric(
                "Total Objects Detected",
                len(detection_data)
            )

        else:
            st.warning("No objects detected in this image.")

        # -------------------------------
        # DOWNLOAD RESULT
        # -------------------------------
        result_image = Image.fromarray(output_image)

        import io

        image_buffer = io.BytesIO()
        result_image.save(image_buffer, format="PNG")

        st.download_button(
            label="Download Detection Result",
            data=image_buffer.getvalue(),
            file_name="yolo_detection_result.png",
            mime="image/png"
        )

else:
    st.info("Please upload an image to begin object detection.")

# -------------------------------
# FOOTER
# -------------------------------
st.divider()
st.caption(
    "YOLO Object Detection System | "
    "Developed using Python, PyTorch and Streamlit"
)