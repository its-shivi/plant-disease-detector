import json
import time
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="LeafCheck | Plant Disease Detector",
                   page_icon="🌿", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#14532d,#16a34a); padding: 26px 32px;
       border-radius: 18px; color: white; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.1rem;}
.hero p {margin: 6px 0 0; opacity: .92;}
.card {border: 1px solid rgba(128,128,128,.3); border-radius: 16px;
       padding: 18px 22px; margin-bottom: 12px;}
.badge {display: inline-block; padding: 4px 12px; border-radius: 999px;
        font-weight: 600; font-size: .85rem; color: white;}
.big {font-size: 1.8rem; font-weight: 700; margin: 8px 0 2px;}
.muted {opacity: .75; font-size: .92rem;}
</style>
""", unsafe_allow_html=True)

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

def crop_of(name):
    return name.split("_")[0]

def confidence_level(conf):
    if conf >= 80:
        return "High", "#16a34a"
    if conf >= 60:
        return "Medium", "#d97706"
    return "Low", "#dc2626"

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("🌿 About LeafCheck")
    st.write("Detects 15 leaf conditions in tomato, potato and pepper plants "
             "using an EfficientNetB0 model trained on the PlantVillage dataset.")
    st.metric("Test accuracy (PlantVillage)", "93.3%")
    st.subheader("📸 Photo tips")
    st.markdown("- One leaf, filling the frame\n"
                "- Plain background if possible\n"
                "- Good daylight, no hand or shadow on the leaf\n"
                "- Sharp, not blurry")
    with st.expander("⚠️ Limitations"):
        st.write("The model was trained on clean lab-style photos. On cluttered "
                 "field photos its accuracy is much lower, and its confidence "
                 "score is not a guarantee. Use it as a decision aid only.")
    with st.expander("Supported conditions"):
        for c in classes:
            st.write("• " + pretty(c))

# ---------------- Header ----------------
st.markdown("""
<div class="hero">
  <h1>🌿 LeafCheck</h1>
  <p>Upload a leaf photo and get a disease prediction, a heatmap explanation
  and a suggested action in seconds.</p>
</div>
""", unsafe_allow_html=True)

use_cam = st.toggle("📷 Use camera instead of uploading")
if use_cam:
    file = st.camera_input("Take a photo of a single leaf")
else:
    file = st.file_uploader("Choose a leaf image (JPG or PNG)",
                            type=["jpg", "jpeg", "png"])

if file is None:
    st.markdown("### How it works")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Add a photo**  \nUpload an image or take one with your camera.")
    c2.markdown("**2. AI analysis**  \nThe model compares the leaf with 15 known conditions.")
    c3.markdown("**3. Get the result**  \nSee the prediction, the heatmap and what to do next.")
else:
    pil = Image.open(file).convert("RGB")
    img = tf.cast(tf.image.resize(np.array(pil), (224, 224)), tf.uint8).numpy()

    t0 = time.perf_counter()
    cam, probs = gradcam(img[None].astype("float32"))
    latency = time.perf_counter() - t0

    order = np.argsort(probs)[::-1][:3]
    top = int(order[0])
    conf = float(probs[top]) * 100
    name = classes[top]
    level, color = confidence_level(conf)
    healthy = "healthy" in name.lower()

    key = (getattr(file, "name", "photo"), len(file.getvalue()))
    if st.session_state.get("last_key") != key:
        st.session_state.last_key = key
        st.session_state.history.insert(0, f"{pretty(name)} ({conf:.0f}%)")
        st.session_state.history = st.session_state.history[:6]

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.image(img, caption="Your photo", width="stretch")
    with right:
        status = "✅ Looks healthy" if healthy else "⚠️ Disease detected"
        st.markdown(f"""
        <div class="card">
          <span class="badge" style="background:{color}">{level} confidence · {conf:.1f}%</span>
          <div class="big">{pretty(name)}</div>
          <div class="muted">Crop: {crop_of(name)} &nbsp;·&nbsp; {status}</div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(min(conf / 100, 1.0))
        if conf < 60:
            st.warning("Low confidence. Try a clearer, close-up photo of a single leaf.")
        st.info("💡 " + get_advice(name))

        report = (
            "LeafCheck result\n"
            f"Prediction: {pretty(name)}\n"
            f"Crop: {crop_of(name)}\n"
            f"Confidence: {conf:.1f}% ({level})\n"
            f"Suggested action: {get_advice(name)}\n"
            "Top 3: " + "; ".join(f"{pretty(classes[i])} {probs[i]*100:.1f}%" for i in order) + "\n"
            "Note: this tool is a decision aid, not a replacement for expert diagnosis.\n"
        )
        st.download_button("⬇️ Download result (.txt)", report,
                           file_name="leafcheck_result.txt")

    t1, t2, t3 = st.tabs(["🔥 Heatmap (Grad-CAM)", "📊 Top 3 predictions", "⚙️ Technical details"])
    with t1:
        h1, h2 = st.columns(2)
        h1.image(img, caption="Original", width="stretch")
        h2.image(overlay(img, cam), caption="Where the model looked", width="stretch")
        st.caption("Red and yellow areas influenced the prediction most. The heatmap "
                   "shows what the model used, not proof that the diagnosis is correct.")
    with t2:
        for i in order:
            st.progress(float(probs[i]), text=f"{pretty(classes[i])}: {probs[i]*100:.1f}%")
    with t3:
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction + Grad-CAM time", f"{latency:.2f} s")
        m2.metric("Model input size", "224 × 224")
        m3.metric("Classes", len(classes))

with st.sidebar:
    st.subheader("🕘 Recent predictions")
    if st.session_state.history:
        for item in st.session_state.history:
            st.write("• " + item)
    else:
        st.caption("Nothing yet.")

st.caption("This tool is a decision aid, not a replacement for expert diagnosis.")
