import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

# ---------------- UI CONFIG ----------------
st.set_page_config(
    page_title="Mango Leaf Disease Detector",
    page_icon="🥭",
    layout="centered"
)

MODEL_PATH = "mango_leaf_model.keras"
CLASSES_PATH = "classes.json"
CONFIDENCE_THRESHOLD = 60.0  # below this, warn the user the result may be unreliable


# ---------------- LOAD MODEL (cached so it only loads once) ----------------
@st.cache_resource
def load_model_and_labels():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file '{MODEL_PATH}' not found. Make sure it's committed to your repo "
            "(check Git LFS if it's over 100MB)."
        )
        st.stop()

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASSES_PATH) as f:
        class_indices = json.load(f)

    # classes.json maps label -> index; invert it so labels[i] = label for output index i
    labels = [None] * len(class_indices)
    for label, idx in class_indices.items():
        labels[int(idx)] = label
    labels = [l if l is not None else "Unknown" for l in labels]

    return model, labels


model, labels = load_model_and_labels()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}
.title {
    font-size:40px;
    color:#2e7d32;
    text-align:center;
    font-weight:bold;
}
.subtitle {
    text-align:center;
    color:gray;
    margin-bottom:20px;
}
.result-box {
    padding:20px;
    border-radius:15px;
    background-color:#e8f5e9;
    text-align:center;
    font-size:20px;
    margin-top:20px;
}
.warning-box {
    padding:15px;
    border-radius:15px;
    background-color:#fff3e0;
    text-align:center;
    font-size:16px;
    margin-top:10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<div class='title'>🥭 Mango Leaf Disease Detector</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload mango leaf image and detect disease using AI</div>", unsafe_allow_html=True)

# ---------------- UPLOAD IMAGE ----------------
uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")  # guard against RGBA/grayscale uploads
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # ---------------- PREPROCESS ----------------
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ---------------- PREDICTION ----------------
    with st.spinner("Analyzing leaf..."):
        prediction = model.predict(img_array)

    index = int(np.argmax(prediction))
    disease = labels[index]
    confidence = float(np.max(prediction) * 100)

    # ---------------- RESULT ----------------
    st.markdown(f"""
    <div class="result-box">
    <h3>🌿 Disease: {disease}</h3>
    <h4>🎯 Confidence: {confidence:.2f}%</h4>
    </div>
    """, unsafe_allow_html=True)

    if confidence < CONFIDENCE_THRESHOLD:
        st.markdown("""
        <div class="warning-box">
        ⚠️ Low confidence — try a clearer, well-lit photo of a single leaf for a more reliable result.
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("👆 Please upload a leaf image to get prediction")
