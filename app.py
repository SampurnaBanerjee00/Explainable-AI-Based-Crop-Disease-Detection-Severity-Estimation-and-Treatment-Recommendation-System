import os
import io
import base64
import cv2
from PIL import Image
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model_mobilenetv2.h5")
DATASET_VALID = os.path.join(
    BASE_DIR,
    "New Plant Diseases Dataset(Augmented)",
    "New Plant Diseases Dataset(Augmented)",
    "valid",
)
TEST_DIR = os.path.join(BASE_DIR, "test", "test")
IMAGE_SIZE = (224, 224)

# Fallback class names (must match training folder order)
CLASS_NAMES = [
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___healthy",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]

TREATMENTS = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "disease": "Gray Leaf Spot (Corn)",
        "severity_hint": "Fungal lesions reduce photosynthesis.",
        "treatment": [
            "Use resistant corn hybrids where available.",
            "Apply fungicide (strobilurin/triazole) at early disease stage as per local guidance.",
            "Rotate crops and manage residue to reduce inoculum.",
            "Avoid dense planting; improve field airflow.",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "disease": "Common Rust (Corn)",
        "severity_hint": "Rust pustules can spread quickly in cool, humid weather.",
        "treatment": [
            "Plant resistant hybrids.",
            "Scout regularly; apply fungicide if disease appears early on susceptible hybrids.",
            "Avoid late planting when possible.",
        ],
    },
    "Corn_(maize)___healthy": {
        "disease": "Healthy Corn Leaf",
        "severity_hint": "No disease detected.",
        "treatment": [
            "No treatment needed.",
            "Continue regular monitoring and balanced fertilization.",
            "Maintain good irrigation and field hygiene.",
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "disease": "Northern Leaf Blight (Corn)",
        "severity_hint": "Long gray-green lesions can merge and kill leaf tissue.",
        "treatment": [
            "Use resistant hybrids and crop rotation.",
            "Apply recommended fungicide when lesions appear on lower leaves.",
            "Plow under infected residue after harvest.",
        ],
    },
    "Potato___Early_blight": {
        "disease": "Early Blight (Potato)",
        "severity_hint": "Brown concentric-ring spots; worsens under stress.",
        "treatment": [
            "Remove infected lower leaves and plant debris.",
            "Apply protective fungicide (mancozeb/chlorothalonil) as per label.",
            "Ensure proper nitrogen and avoid overhead irrigation.",
            "Use certified disease-free seed tubers.",
        ],
    },
    "Potato___healthy": {
        "disease": "Healthy Potato Leaf",
        "severity_hint": "No disease detected.",
        "treatment": [
            "No treatment needed.",
            "Maintain balanced nutrition and regular scouting.",
        ],
    },
    "Potato___Late_blight": {
        "disease": "Late Blight (Potato)",
        "severity_hint": "Fast-spreading disease; can destroy crop quickly.",
        "treatment": [
            "Remove and destroy infected plants immediately.",
            "Apply systemic fungicide (e.g., metalaxyl-based) per local recommendations.",
            "Avoid leaf wetness; improve drainage and spacing.",
            "Do not store tubers from infected plants.",
        ],
    },
    "Tomato___Bacterial_spot": {
        "disease": "Bacterial Spot (Tomato)",
        "severity_hint": "Water-soaked spots on leaves and fruit.",
        "treatment": [
            "Use certified disease-free seeds/transplants.",
            "Apply copper-based bactericide; avoid working in wet foliage.",
            "Remove infected plant material and rotate crops (2-3 years).",
        ],
    },
    "Tomato___Early_blight": {
        "disease": "Early Blight (Tomato)",
        "severity_hint": "Target-like brown spots, usually on older leaves.",
        "treatment": [
            "Prune affected lower leaves and improve airflow.",
            "Apply fungicide (chlorothalonil/mancozeb/copper) as recommended.",
            "Mulch soil to prevent splash and rotate crops.",
        ],
    },
    "Tomato___healthy": {
        "disease": "Healthy Tomato Leaf",
        "severity_hint": "No disease detected.",
        "treatment": [
            "No treatment needed.",
            "Continue routine monitoring and proper watering.",
        ],
    },
    "Tomato___Late_blight": {
        "disease": "Late Blight (Tomato)",
        "severity_hint": "Rapidly spreading water-soaked lesions; high risk.",
        "treatment": [
            "Remove infected plants promptly; do not compost.",
            "Apply recommended fungicide preventively in high-risk weather.",
            "Avoid overhead irrigation and increase spacing.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "disease": "Leaf Mold (Tomato)",
        "severity_hint": "Yellow patches above, olive mold below; favors humidity.",
        "treatment": [
            "Reduce humidity and improve ventilation (especially in greenhouses).",
            "Remove infected leaves.",
            "Apply appropriate fungicide if severe.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "disease": "Septoria Leaf Spot (Tomato)",
        "severity_hint": "Small circular spots with dark borders.",
        "treatment": [
            "Remove infected leaves and avoid overhead watering.",
            "Apply fungicide (chlorothalonil/copper) preventively.",
            "Rotate crops and clean plant debris.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "disease": "Two-spotted Spider Mites (Tomato)",
        "severity_hint": "Stippling/yellowing; mites thrive in hot, dry conditions.",
        "treatment": [
            "Spray water to reduce mite population; increase humidity.",
            "Use miticide or insecticidal soap/neem oil as per label.",
            "Remove heavily infested leaves and control weeds.",
        ],
    },
    "Tomato___Target_Spot": {
        "disease": "Target Spot (Tomato)",
        "severity_hint": "Concentric lesions on leaves, stems, and fruit.",
        "treatment": [
            "Improve airflow and avoid prolonged leaf wetness.",
            "Apply recommended fungicide and remove infected debris.",
            "Practice crop rotation.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "disease": "Tomato Mosaic Virus",
        "severity_hint": "Viral disease causing mottling and distortion.",
        "treatment": [
            "No chemical cure for virus.",
            "Remove and destroy infected plants.",
            "Disinfect tools/hands; control aphid/contact spread.",
            "Use resistant varieties and clean seed.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "disease": "Tomato Yellow Leaf Curl Virus",
        "severity_hint": "Viral disease spread by whiteflies; stunts growth.",
        "treatment": [
            "No chemical cure; control whiteflies (nets, traps, insecticides as advised).",
            "Remove infected plants to limit spread.",
            "Use resistant/tolerant varieties.",
        ],
    },
}


# ---------------- MODEL / UTILS ----------------
class TrueDivide(tf.keras.layers.Layer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def call(self, inputs):
        return inputs


def get_class_names():
    if os.path.isdir(DATASET_VALID):
        classes = sorted([d for d in os.listdir(DATASET_VALID) if os.path.isdir(os.path.join(DATASET_VALID, d))])
        if classes:
            return classes
    return CLASS_NAMES


def build_model(num_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights=None
    )
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


@st.cache_resource
def load_app_model(num_classes):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    # Rebuild architecture + load weights to avoid Keras deserialization issues
    # (e.g. MobileNetV2 preprocess_input serialized with positional 127.5 arg).
    try:
        model = build_model(num_classes)
        model.load_weights(MODEL_PATH)
        return model
    except Exception:
        # Fallback: direct load for compatible environments
        try:
            return load_model(MODEL_PATH, compile=False, safe_mode=False)
        except TypeError:
            return load_model(MODEL_PATH, compile=False, custom_objects={"TrueDivide": TrueDivide})


def preprocess_image(pil_img):
    img = pil_img.convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(img).astype(np.float32)  # model contains preprocess_input layer
    return img, np.expand_dims(arr, axis=0)


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        # handle nested base model
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return sub.name
    raise ValueError("No Conv2D layer found for Grad-CAM.")


def make_gradcam_heatmap(img_array, model, pred_index=None):
    last_conv_name = None
    # Prefer base model's last conv for MobileNetV2 nested structure
    for layer in model.layers:
        if "mobilenet" in layer.name.lower() and hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    last_conv_name = (layer.name, sub.name)
                    break
        if last_conv_name:
            break
    if last_conv_name is None:
        # fallback: try to find a conv layer directly
        last_conv_name = find_last_conv_layer(model)
        grad_model = tf.keras.models.Model(model.inputs, [model.get_layer(last_conv_name).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        grads = tape.gradient(class_channel, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = conv_out[0]
        heatmap = tf.reduce_sum(conv_out * pooled, axis=-1)
    else:
        base = model.get_layer(last_conv_name[0])
        inner_conv = base.get_layer(last_conv_name[1])
        inner_grad_model = tf.keras.models.Model(base.input, [inner_conv.output, base.output])
        # build full model prediction + base conv grads
        with tf.GradientTape() as tape:
            conv_out, base_out = inner_grad_model(img_array)
            # pass through remaining layers after base
            x = base_out
            passed_base = False
            for layer in model.layers:
                if layer.name == last_conv_name[0]:
                    passed_base = True
                    continue
                if passed_base:
                    x = layer(x)
            preds = x
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        grads = tape.gradient(class_channel, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = conv_out[0]
        heatmap = tf.reduce_sum(conv_out * pooled, axis=-1)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(pil_img, heatmap, alpha=0.45):
    img = np.array(pil_img.convert("RGB"))
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), 8)
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(img * (1 - alpha) + heatmap_color * alpha)
    return overlay, heatmap


def estimate_severity(pil_img, heatmap, predicted_label):
    """Simple explainable severity proxy using lesion color mask + Grad-CAM intensity."""
    img = np.array(pil_img.convert("RGB"))
    h, w = img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    # green mask (healthy-ish tissue)
    green_mask = cv2.inRange(hsv, (25, 20, 20), (95, 255, 255))
    # leaf-ish mask (non-background): broad range
    leaf_mask = cv2.inRange(hsv, (10, 10, 10), (180, 255, 255))
    leaf_pixels = max(int(np.count_nonzero(leaf_mask)), 1)

    # diseased proxy: leaf pixels that are not green OR high-heat area
    non_green_leaf = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(green_mask))
    hot_mask = (heatmap_resized >= 0.55).astype(np.uint8) * 255
    affected = cv2.bitwise_or(non_green_leaf, hot_mask)
    affected = cv2.bitwise_and(affected, leaf_mask)

    affected_ratio = float(np.count_nonzero(affected) / leaf_pixels)

    if "healthy" in predicted_label.lower():
        # still report low if mask noise exists
        if affected_ratio < 0.15:
            level = "None"
        elif affected_ratio < 0.30:
            level = "Mild (possible early stress)"
        else:
            level = "Moderate (check leaf condition)"
    else:
        if affected_ratio < 0.10:
            level = "Mild"
        elif affected_ratio < 0.25:
            level = "Moderate"
        else:
            level = "Severe"

    return affected_ratio, level, affected


def format_label(label):
    return label.replace("___", " - ").replace("__", "_").replace("_", " ")


def annotated_image(img_arr, mask, title, confidence, sev_pct, box_color):
    """Draw bounding boxes + labels around affected regions."""
    if not isinstance(img_arr, np.ndarray):
        img_arr = np.array(img_arr)
    h, w = img_arr.shape[:2]
    m = cv2.resize(mask, (w, h))
    m = (m > 0).astype(np.uint8)
    out = img_arr.copy()
    if int(m.sum()) > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        regions = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < max(24, int(0.0015 * h * w)):
                continue
            regions.append((x, y, bw, bh, area))
        regions.sort(key=lambda r: r[4], reverse=True)
        layer = out.copy()
        for idx, (x, y, bw, bh, area) in enumerate(regions[:6], 1):
            x2, y2 = min(w - 1, x + bw), min(h - 1, y + bh)
            cv2.rectangle(layer, (x, y), (x2, y2), box_color, 2)
            pct = int(round(100.0 * area / (h * w)))
            label = f"M{idx}: {pct}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(0, y - th - 6)
            cv2.rectangle(layer, (x, ty), (x + tw + 8, ty + th + 6), box_color, -1)
            cv2.putText(layer, label, (x + 4, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        out = cv2.addWeighted(layer, 0.88, out, 0.12, 0)
    banner_h = 26
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    banner[:] = (6, 78, 59)
    banner_text = f"{title[:38]}  {confidence:.1f}%  |  Severity {sev_pct}%"
    cv2.putText(banner, banner_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    out[:banner_h] = cv2.addWeighted(banner, 0.78, out[:banner_h], 0.22, 0)
    return Image.fromarray(out)


def mask_view(img_arr, mask):
    """Tint affected/stressed pixels red for a clear marking overlay."""
    if not isinstance(img_arr, np.ndarray):
        img_arr = np.array(img_arr)
    h, w = img_arr.shape[:2]
    m = cv2.resize(mask, (w, h))
    out = img_arr.copy()
    hit = m > 0
    out[hit] = np.uint8(img_arr[hit] * 0.45 + np.array([255, 80, 80]) * 0.55)
    return Image.fromarray(out)


# ---------------- UI ----------------
st.set_page_config(page_title="CropCare AI", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

if st.session_state.dark_mode:
    theme_vars = """
        :root{
          --grad-bg:linear-gradient(135deg,#0a1512 0%,#0e1c18 55%,#0b1620 100%);
          --text:#e7f3ed; --muted:#a9c0b5;
          --card:rgba(20,38,32,.76); --card-solid:#152820;
          --border:rgba(94,211,161,.20); --shadow:0 14px 34px rgba(0,0,0,.38);
          --track:rgba(94,211,161,.14); --input:rgba(20,38,32,.82);
          --sidebar-bg:linear-gradient(150deg,#064e3b 0%,#0f766e 55%,#115e59 100%);
          --hero-bg:linear-gradient(120deg,#065f46 0%,#0f766e 50%,#4d7c0f 100%);
        }
    """
else:
    theme_vars = """
        :root{
          --grad-bg:linear-gradient(135deg,#eefaf4 0%,#f3fbf8 45%,#eef6ff 100%);
          --text:#163328; --muted:#5d7569;
          --card:rgba(255,255,255,.74); --card-solid:#ffffff;
          --border:rgba(16,185,129,.16); --shadow:0 14px 34px rgba(22,51,40,.09);
          --track:rgba(16,185,129,.12); --input:rgba(255,255,255,.78);
          --sidebar-bg:linear-gradient(150deg,#047857 0%,#0d9488 55%,#0f766e 100%);
          --hero-bg:linear-gradient(120deg,#059669 0%,#0d9488 50%,#65a30d 100%);
        }
    """

css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
""" + theme_vars + r"""
* { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Poppins', sans-serif !important; }
.stApp {
    background: var(--grad-bg);
    color: var(--text);
}
.stApp::before {
    content: ""; position: fixed; inset: 0; z-index: -1;
    background: radial-gradient(800px 360px at 8% -8%, rgba(132,204,22,.16), transparent 60%),
                radial-gradient(700px 340px at 100% 0%, rgba(20,184,166,.16), transparent 60%);
}
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }

/* Hide Streamlit chrome */
header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"],
#MainMenu, footer, div[data-testid="stStatusWidget"] { display: none !important; }

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--sidebar-bg) !important; border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
section[data-testid="stSidebar"] * { color: #fff !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] section,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,.16) !important;
    border: 1px solid rgba(255,255,255,.26) !important;
    border-radius: 12px !important;
}
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
    background: rgba(255,255,255,.12); border-radius: 12px; padding: 4px; gap: 4px;
}
section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label { border-radius: 9px; padding: 4px 8px; }
section[data-testid="stSidebar"] button {
    background: rgba(255,255,255,.20) !important; border: 1px solid rgba(255,255,255,.28) !important;
    border-radius: 10px !important; font-weight: 700 !important;
}
section[data-testid="stSidebar"] button:hover { background: rgba(255,255,255,.32) !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.25) !important; }

/* Typography */
h1, h2, h3, h4 { color: var(--text) !important; font-weight: 800 !important; }
.stMarkdown p, .stMarkdown li, .stMarkdown span, .stCaptionContainer, [data-testid="stCaptionContainer"] { color: var(--text); }
.small-muted { color: var(--muted) !important; font-size: .8rem; }

/* Hero */
.hero {
    border-radius: 22px; padding: 26px 30px; color: #fff; background: var(--hero-bg);
    box-shadow: 0 18px 40px rgba(5,150,105,.25); position: relative; overflow: hidden; margin-bottom: 18px;
}
.hero::after {
    content: ""; position: absolute; right: -40px; top: -60px; width: 260px; height: 260px;
    border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,.22), transparent 65%);
}
.hero-badge {
    display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
    background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
    border-radius: 999px; padding: 5px 12px; margin-bottom: 10px;
}
.hero h2 { font-size: clamp(1.45rem, 3vw, 2.1rem); font-weight: 800; letter-spacing: -.03em; line-height: 1.2; color: #fff !important; }
.hero h2 span { color: #d9f99d; }
.hero p { font-size: .9rem; opacity: .92; margin-top: 6px; max-width: 650px; color: #fff !important; }
.pills { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }
.pill {
    font-size: .74rem; font-weight: 700; padding: 6px 12px; border-radius: 999px;
    background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.26); backdrop-filter: blur(6px);
}

/* Cards */
.glass-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 18px;
    box-shadow: var(--shadow); backdrop-filter: blur(14px); transition: transform .3s ease, box-shadow .3s ease;
}
.glass-card:hover { transform: translateY(-5px); box-shadow: 0 20px 42px rgba(22,51,40,.14); }
.accent-emerald { border-top: 4px solid #10b981; }
.accent-amber { border-top: 4px solid #f59e0b; }
.accent-coral { border-top: 4px solid #fb7185; }
.accent-teal { border-top: 4px solid #14b8a6; }
.card-head { display: flex; align-items: center; gap: 9px; margin-bottom: 12px; }
.card-head .badge {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-size: 18px;
}
.badge.emerald { background: rgba(16,185,129,.15); }
.badge.amber { background: rgba(245,158,11,.15); }
.badge.coral { background: rgba(251,113,133,.15); }
.badge.teal { background: rgba(20,184,166,.15); }
.card-head h4 { font-size: .86rem; font-weight: 700 !important; margin: 0 !important; }
.section-title { font-size: 1.02rem; font-weight: 800 !important; margin: 18px 0 10px !important; color: var(--text) !important; }
.diag-name { font-size: 1.05rem; font-weight: 800; color: #10b981; line-height: 1.3; margin-bottom: 6px; }
.diag-sub { font-size: .78rem; color: var(--muted); }
.tag { display: inline-block; font-size: .7rem; font-weight: 700; padding: 4px 10px; border-radius: 999px; margin-top: 10px; }
.tag.green { background: rgba(16,185,129,.15); color: #047857; }
.tag.red { background: rgba(251,113,133,.15); color: #be123c; }

/* Gauge */
.gauge-wrap { display: flex; flex-direction: column; align-items: center; }
.gauge-svg { width: 100%; max-width: 230px; height: auto; overflow: visible; }
.gauge-track { fill: none; stroke: var(--track); stroke-width: 14; stroke-linecap: round; }
.gauge-progress {
    fill: none; stroke: url(#gaugeGrad); stroke-width: 14; stroke-linecap: round;
    stroke-dasharray: 251.3; stroke-dashoffset: 251.3;
    animation: fillGauge 1.1s cubic-bezier(.22,1,.36,1) forwards;
}
@keyframes fillGauge { to { stroke-dashoffset: var(--off); } }
.gauge-needle {
    stroke: var(--text); stroke-width: 4; stroke-linecap: round;
    transform-origin: 100px 100px; transform: rotate(-90deg);
    animation: rotateNeedle 1.1s cubic-bezier(.22,1,.36,1) forwards;
}
@keyframes rotateNeedle { to { transform: rotate(var(--ang)); } }
.gauge-hub { fill: var(--text); }
.gauge-percent { font-size: 26px; font-weight: 800; fill: var(--text); }
.gauge-label { font-size: 10px; font-weight: 600; fill: var(--muted); }
.severity-label { font-size: .82rem; font-weight: 700; margin-top: 2px; }

/* Treatment */
.treatment-title { font-size: .9rem; font-weight: 800; margin-bottom: 8px; }
.treatment-note { font-size: .76rem; color: var(--muted); margin-bottom: 10px; }
.treatment-list { list-style: none; display: flex; flex-direction: column; gap: 8px; padding: 0; margin: 0; }
.treatment-list li {
    font-size: .79rem; padding: 9px 11px; border-radius: 11px;
    background: rgba(251,113,133,.08); border: 1px solid rgba(251,113,133,.15);
    display: flex; gap: 8px;
}
.treatment-list li b { color: #fb7185; }

/* Images */
.image-frame {
    border-radius: 16px; overflow: hidden; border: 3px solid transparent;
    background: linear-gradient(var(--card-solid), var(--card-solid)) padding-box,
                linear-gradient(135deg, #14b8a6, #84cc16) border-box;
    position: relative; aspect-ratio: 1.5;
}
.image-frame.grad {
    background: linear-gradient(var(--card-solid), var(--card-solid)) padding-box,
                linear-gradient(135deg, #f59e0b, #fb7185) border-box;
}
.image-frame img { width: 100%; height: 100%; object-fit: cover; display: block; }
.grad-overlay {
    position: absolute; inset: 0; pointer-events: none;
    background: radial-gradient(circle at 55% 45%, rgba(245,158,11,.04) 0%, rgba(245,158,11,.32) 38%,
                rgba(251,113,133,.55) 70%, rgba(190,18,60,.22) 100%);
    mix-blend-mode: screen;
}
.image-caption { font-size: .75rem; color: var(--muted); margin-top: 9px; }

/* Confidence bars */
.conf-list { display: flex; flex-direction: column; gap: 12px; }
.conf-row { display: grid; grid-template-columns: 1fr auto; gap: 8px; font-size: .8rem; font-weight: 600; }
.conf-bar { height: 9px; border-radius: 999px; background: var(--track); overflow: hidden; margin-top: 5px; }
.conf-fill { height: 100%; width: 0; border-radius: 999px; animation: fillBar 1s cubic-bezier(.22,1,.36,1) forwards; }
@keyframes fillBar { to { width: var(--w); } }
.conf-fill.c1 { background: linear-gradient(90deg, #10b981, #14b8a6); }
.conf-fill.c2 { background: linear-gradient(90deg, #84cc16, #f59e0b); }
.conf-fill.c3 { background: linear-gradient(90deg, #fb7185, #f43f5e); }

/* Uploader */
div[data-testid="stFileUploader"] {
    display: block !important; visibility: visible !important;
    background: var(--input) !important; border: 1px dashed var(--border) !important;
    border-radius: 14px !important; padding: 10px !important;
}
div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploaderDropzone"] { background: transparent !important; border: 0 !important; padding: 0 !important; }
div[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #059669, #0d9488) !important;
    color: #fff !important; border: 0 !important; border-radius: 9px !important; font-weight: 700 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #059669, #0d9488) !important; color: #fff !important;
    border: 0 !important; border-radius: 12px !important; font-weight: 700 !important;
    box-shadow: 0 10px 22px rgba(5,150,105,.28) !important; transition: .25s !important;
}
.stButton > button:hover { transform: translateY(-3px); box-shadow: 0 14px 28px rgba(5,150,105,.36) !important; }
.stButton > button:disabled { opacity: .55; transform: none; }

/* Animations */
.anim { opacity: 0; transform: translateY(18px); animation: fadeSlide .6s forwards; }
.d1 { animation-delay: .05s; } .d2 { animation-delay: .12s; }
.d3 { animation-delay: .19s; } .d4 { animation-delay: .26s; }
@keyframes fadeSlide { to { opacity: 1; transform: none; } }

@media(max-width:1050px) { .result-grid { grid-template-columns: 1fr 1fr; } }
@media(max-width:820px) {
    section[data-testid="stSidebar"] { position: relative !important; height: auto !important; }
    .block-container { padding: 1rem !important; }
    .hero { padding: 20px; }
}
@media(max-width:620px) { .result-grid { grid-template-columns: 1fr; } }
</style>
"""
st.markdown(css, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
      <span class="hero-badge">AI-Powered Plant Health</span>
      <h2>Crop Disease <span>Detection</span> Dashboard</h2>
      <p>Upload a leaf image to detect disease, visualize model attention with Grad-CAM, estimate severity, and get treatment advice.</p>
      <div class="pills">
        <span class="pill">⚡ 95%+ accuracy</span>
        <span class="pill">⏱️ &lt;3s inference</span>
        <span class="pill">🌾 3 crops · 17 classes</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def data_uri(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def gauge_html(pct, sev_text):
    arc = 251.3
    offset = arc - (pct / 100.0) * arc
    angle = -90 + (pct / 100.0) * 180
    return f"""
    <div class="anim d2"><div class="glass-card accent-amber">
      <div class="card-head"><div class="badge amber">📊</div><h4>Severity Estimate</h4></div>
      <div class="gauge-wrap">
        <svg class="gauge-svg" viewBox="0 0 200 118">
          <defs><linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#10b981"/><stop offset="55%" stop-color="#f59e0b"/>
            <stop offset="100%" stop-color="#fb7185"/>
          </linearGradient></defs>
          <path class="gauge-track" d="M 20 100 A 80 80 0 0 1 180 100"/>
          <path class="gauge-progress" style="--off:{offset:.1f};" d="M 20 100 A 80 80 0 0 1 180 100"/>
          <line class="gauge-needle" style="--ang:{angle:.1f}deg;" x1="100" y1="100" x2="100" y2="38"/>
          <circle class="gauge-hub" cx="100" cy="100" r="7"/>
          <text class="gauge-percent" x="100" y="84" text-anchor="middle">{pct}%</text>
          <text class="gauge-label" x="20" y="116" text-anchor="middle">LOW</text>
          <text class="gauge-label" x="180" y="116" text-anchor="middle">HIGH</text>
        </svg>
        <div class="severity-label">{sev_text}</div>
      </div>
    </div></div>
    """


with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:11px;margin-bottom:12px;">
          <div style="width:44px;height:44px;border-radius:14px;display:grid;place-items:center;font-size:23px;
                      background:rgba(255,255,255,.20);border:1px solid rgba(255,255,255,.32);">🌿</div>
          <div><div style="font-size:1.1rem;font-weight:800;color:#fff;">CropCare AI</div>
               <div style="font-size:.7rem;opacity:.85;color:#fff;">Explainable disease detection</div></div>
        </div>
        <p style="font-size:.76rem;opacity:.9;color:#fff;">MobileNetV2 fine-tuned on 17 classes of Tomato, Potato &amp; Corn leaves.</p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Image source**")
    source = st.radio("Image source", ["Upload image", "Use sample test image"], label_visibility="collapsed")
    uploaded = None
    sample_name = None
    if source == "Use sample test image":
        samples = []
        if os.path.isdir(TEST_DIR):
            samples = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        if samples:
            sample_name = st.selectbox("Sample image (test/test)", samples)
        else:
            st.warning("No sample images found in test/test.")
    st.markdown("---")
    st.caption("Tip: use Tomato/Potato/Corn leaves. Bundled test images are Apple leaves (outside training scope).")
    st.markdown("---")
    if st.button("🌙 Dark mode" if not st.session_state.dark_mode else "☀️ Light mode", key="theme_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.markdown('<div class="section-title">📤 Upload Leaf Image</div>', unsafe_allow_html=True)
main_uploaded = st.file_uploader(
    "Choose a leaf image (JPG / PNG)", type=["jpg", "jpeg", "png"], key="main_uploader"
)
cbtn1, cbtn2 = st.columns([1, 4])
with cbtn1:
    if st.button("🧹 Clear", key="clear_main"):
        st.session_state["main_uploader"] = None
        st.rerun()

try:
    class_names = get_class_names()
    model = load_app_model(len(class_names))
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

pil_img = None
image_label = None
chosen_upload = main_uploaded or uploaded
if chosen_upload is not None:
    from PIL import Image
    pil_img = Image.open(chosen_upload)
    image_label = chosen_upload.name
elif source == "Use sample test image" and sample_name:
    from PIL import Image
    pil_img = Image.open(os.path.join(TEST_DIR, sample_name))
    image_label = sample_name

if pil_img is None:
    st.markdown(
        """
        <div class="anim d1"><div class="glass-card" style="padding:34px;text-align:center;">
          <div style="font-size:2.2rem;">🌱</div>
          <div style="font-weight:800;color:var(--text);margin-top:8px;font-size:1.1rem;">Ready for diagnosis</div>
          <div class="small-muted" style="margin-top:6px;">Upload a leaf image above to see prediction, explanation, and treatment advice.</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

img_resized, img_array = preprocess_image(pil_img)

with st.spinner("🔍 Analyzing leaf…"):
    preds = model.predict(img_array, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    top_label = class_names[top_idx] if top_idx < len(class_names) else str(top_idx)
    confidence = float(preds[top_idx]) * 100
    heatmap = make_gradcam_heatmap(img_array, model, pred_index=top_idx)
    overlay, _ = overlay_heatmap(img_resized, heatmap)
    affected_ratio, severity_level, affected_mask = estimate_severity(img_resized, heatmap, top_label)

sev_pct = int(min(max(round(affected_ratio * 100), 0), 100))
if "healthy" in top_label.lower():
    sev_text = "None / Very Low" if sev_pct < 20 else "Mild" if sev_pct < 45 else "Moderate"
else:
    sev_text = "None / Very Low" if sev_pct < 15 else "Mild" if sev_pct < 40 else "Moderate" if sev_pct < 70 else "Severe"
is_healthy = "healthy" in top_label.lower()
info = TREATMENTS.get(top_label)

st.markdown('<div class="section-title">🧾 Diagnosis Overview</div>', unsafe_allow_html=True)
d1, d2, d3 = st.columns(3)
with d1:
    st.markdown(
        f"""
        <div class="anim d1"><div class="glass-card accent-emerald">
          <div class="card-head"><div class="badge emerald">🌿</div><h4>Diagnosis</h4></div>
          <div class="diag-name">{format_label(top_label)}</div>
          <div class="diag-sub">Model confidence {confidence:.1f}% · {'No infection' if is_healthy else 'Infection detected'}</div>
          <span class="tag {'green' if is_healthy else 'red'}">{'✅ Healthy' if is_healthy else '⚠️ Disease Detected'}</span>
        </div></div>
        """,
        unsafe_allow_html=True,
    )
with d2:
    st.markdown(gauge_html(sev_pct, f"{sev_text} · {sev_pct}% affected (est.)"), unsafe_allow_html=True)
with d3:
    if info:
        steps_html = "".join(f"<li><b>{i}.</b><span>{s}</span></li>" for i, s in enumerate(info["treatment"], 1))
        st.markdown(
            f"""
            <div class="anim d3"><div class="glass-card accent-coral">
              <div class="card-head"><div class="badge coral">💊</div><h4>Treatment</h4></div>
              <div class="treatment-title">{info['disease']}</div>
              <div class="treatment-note">{info['severity_hint']}</div>
              <ul class="treatment-list">{steps_html}</ul>
            </div></div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="glass-card">No treatment rule found for this class.</div>', unsafe_allow_html=True)

annotated_grad = annotated_image(np.array(overlay), affected_mask, format_label(top_label), confidence, sev_pct, (245, 158, 11))
mask_tinted = mask_view(np.array(img_resized), affected_mask)
annotated_mask = annotated_image(mask_tinted, affected_mask, "Affected Area", confidence, sev_pct, (239, 68, 68))

st.markdown('<div class="section-title">🔥 Explainability &amp; Markings</div>', unsafe_allow_html=True)
v1, v2, v3 = st.columns(3)
with v1:
    st.markdown(
        f"""
        <div class="anim d3"><div class="glass-card accent-teal">
          <div class="card-head"><div class="badge teal">🌿</div><h4>Original Leaf</h4></div>
          <div class="image-frame"><img src="{data_uri(img_resized)}" alt="leaf"></div>
          <div class="image-caption">Source: {image_label}</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )
with v2:
    st.markdown(
        f"""
        <div class="anim d4"><div class="glass-card accent-amber">
          <div class="card-head"><div class="badge amber">🔥</div><h4>Grad-CAM + Markings</h4></div>
          <div class="image-frame grad"><img src="{data_uri(annotated_grad)}" alt="gradcam"></div>
          <div class="image-caption">Boxes mark high-attention regions; warmer = more influential.</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )
with v3:
    st.markdown(
        f"""
        <div class="anim d4"><div class="glass-card accent-coral">
          <div class="card-head"><div class="badge coral">📍</div><h4>Affected Area Mask</h4></div>
          <div class="image-frame"><img src="{data_uri(annotated_mask)}" alt="affected mask"></div>
          <div class="image-caption">Red tint + boxes mark estimated affected tissue ({sev_pct}%).</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-title">📈 Confidence Breakdown</div>', unsafe_allow_html=True)
top3 = np.argsort(preds)[::-1][:3]
rows = ""
for rank, i in enumerate(top3, 1):
    name = class_names[i] if i < len(class_names) else str(i)
    pct = float(preds[i] * 100)
    rows += f"""
      <div class="conf-row"><span>{rank}. {format_label(name)}</span><span>{pct:.1f}%</span></div>
      <div class="conf-bar"><div class="conf-fill c{rank}" style="--w:{pct:.1f}%"></div></div>
    """
st.markdown(
    f'<div class="anim d4"><div class="glass-card"><div class="conf-list">{rows}</div></div></div>',
    unsafe_allow_html=True,
)
