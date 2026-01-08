import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="RecycleVision - Garbage Classification",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ RecycleVision")
st.subheader("Garbage Image Classification using Deep Learning")

# ----------------------------------
# CHECK MODEL FILE
# ----------------------------------
MODEL_PATH = r"C:\Users\91997\Desktop\seema\Garbage\MobileNetV2_best_model.h5"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found! Check path.")
    st.stop()

# ----------------------------------
# LOAD MODEL
# ----------------------------------
@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

model = load_trained_model()
st.success("✅ Model loaded successfully")

# ----------------------------------
# CLASS NAMES (MUST MATCH TRAINING)
# ----------------------------------
class_names = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# ----------------------------------
# MODEL INPUT SIZE
# ----------------------------------
IMG_HEIGHT = model.input_shape[1]
IMG_WIDTH  = model.input_shape[2]

st.write(f"📐 Model Input Size: {IMG_HEIGHT} x {IMG_WIDTH}")

# ----------------------------------
# FILE UPLOAD
# ----------------------------------
uploaded_file = st.file_uploader(
    "Upload a garbage image",
    type=["jpg", "jpeg", "png"]
)

# ----------------------------------
# PREDICTION
# ----------------------------------
if uploaded_file is not None:
    try:
        # Load image
        img = image.load_img(
            uploaded_file,
            target_size=(IMG_HEIGHT, IMG_WIDTH)
        )

        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Preprocess
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions)
        predicted_class = class_names[predicted_index]
        confidence = np.max(predictions) * 100

        # Output
        st.success(f"🗑️ Predicted Class: **{predicted_class.upper()}**")
        st.info(f"📊 Confidence: **{confidence:.2f}%**")

        # Top-3
        st.subheader("🔝 Top Predictions")
        top_indices = predictions[0].argsort()[-3:][::-1]

        for i in top_indices:
            st.write(f"{class_names[i]} → {predictions[0][i]*100:.2f}%")

    except Exception as e:
        st.error("❌ Prediction failed")
        st.exception(e)













