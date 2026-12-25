import json
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import time

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

ADVICE = {
    "healthy": "The leaf looks healthy. Keep monitoring regularly, water at the base of the plant, and keep good airflow between plants.",
    "bacterial_spot": "Remove and dispose of infected leaves, avoid overhead watering, rotate crops, and ask your local agriculture office about copper-based sprays.",
    "early_blight": "Remove infected lower leaves, mulch the soil to stop splashing, rotate crops, and consider a recommended fungicide if it spreads.",
    "late_blight": "This spreads very fast in cool, wet weather. Remove and destroy infected plants, avoid wetting the leaves, and contact a local agriculture expert promptly about protective fungicides.",
    "leaf_mold": "Improve ventilation and lower humidity (more spacing, pruning, less overhead watering). Remove affected leaves and consider resistant varieties.",
    "septoria": "Remove infected leaves, avoid wetting the foliage, mulch the soil, rotate crops, and use a recommended fungicide if needed.",
    "spider_mites": "Check the undersides of leaves. Spray plants with water, use insecticidal soap or a suitable miticide, and reduce hot, dusty, dry conditions.",
    "target_spot": "Prune for airflow, remove infected leaves, avoid overhead watering, rotate crops, and consider a recommended fungicide.",
    "yellowleaf": "This virus is spread by whiteflies and has no cure. Control whiteflies, remove infected plants, and use resistant varieties next season.",
    "mosaic": "This virus has no cure. Remove infected plants, wash hands and disinfect tools after handling, and use resistant varieties.",
}

def get_advice(name):
    n = name.lower()
    for key, text in ADVICE.items():
        if key in n:
            return text
    return "Consult your local agriculture extension office for advice."

@st.cache_resource
def load():
    model = tf.keras.models.load_model("best_model_small.keras", compile=False)
    classes = json.load(open("classes.json"))
    base = [l for l in model.layers if "efficientnet" in l.name][0]
    head = model.layers[model.layers.index(base) + 1:]
    conv_model = tf.keras.Model(
        base.input, [base.get_layer("top_activation").output, base.output])
    return classes, head, conv_model

classes, head_layers, conv_model = load()

def gradcam(x):
    with tf.GradientTape() as tape:
        conv_out, h = conv_model(x, training=False)
        for l in head_layers:
            h = l(h, training=False)
        idx = tf.argmax(h[0])
        score = h[:, idx]
    grads = tape.gradient(score, conv_out)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out * w[:, None, None, :], axis=-1)[0])
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return cam, h.numpy()[0]

def overlay(img, cam, alpha=0.4):
    cam = cv2.resize(cam, (224, 224))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img + alpha * heat)

def pretty(name):
    return name.replace("___", " - ").replace("__", " ").replace("_", " ")

st.title("🌿 Plant Disease Detector")
st.write("Upload a photo of a tomato, potato or pepper leaf to detect disease.")

file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
if file:
    pil = Image.open(file).convert("RGB")
    img = tf.cast(tf.image.resize(np.array(pil), (224, 224)), tf.uint8).numpy()
    t0 = time.perf_counter()
    cam, probs = gradcam(img[None].astype("float32"))
    latency = time.perf_counter() - t0
    order = np.argsort(probs)[::-1][:3]
    top = order[0]
    conf = probs[top] * 100

    c1, c2 = st.columns(2)
    c1.image(img, caption="Uploaded leaf", width="stretch")
    c2.image(overlay(img, cam), caption="Grad-CAM: where the model looked",
             width="stretch")

    st.subheader(f"Prediction: {pretty(classes[top])}")
    st.metric("Confidence", f"{conf:.1f}%")
    st.caption(f"Prediction + Grad-CAM time: {latency:.2f} s")
    if conf < 60:
        st.warning("Low confidence. Try a clearer, close-up photo of a single leaf.")

    st.info(get_advice(classes[top]))

    st.write("Top 3 predictions:")
    for i in order:
        st.progress(float(probs[i]), text=f"{pretty(classes[i])}: {probs[i]*100:.1f}%")

    st.caption("This tool is a decision aid, not a replacement for expert diagnosis.")
    for i in order:
        st.progress(float(probs[i]), text=f"{pretty(classes[i])}: {probs[i]*100:.1f}%")

    st.caption("This tool is a decision aid, not a replacement for expert diagnosis.")
