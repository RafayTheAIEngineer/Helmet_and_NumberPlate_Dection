import io
import os
import tempfile
import zipfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Roadwatch — Helmet & Number Plate Detection",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# CLASS NAME MAPPING — edit these sets to match the class names in YOUR model.
# Names are compared in lowercase, with spaces and hyphens turned into "_".
# Use the "Check model" button in the sidebar to see what your model contains.
# --------------------------------------------------------------------------
HELMET_NAMES = {"helmet", "with_helmet", "wearing_helmet"}
NO_HELMET_NAMES = {"no_helmet", "without_helmet", "nohelmet", "no_helmet_rider"}
PLATE_NAMES = {"number_plate", "license_plate", "licence_plate", "plate", "numberplate"}

CATEGORY_LABELS = {
    "helmet": "Helmet",
    "no_helmet": "No helmet",
    "plate": "Number plate",
    "other": "Other",
}
CATEGORY_HEX = {
    "helmet": "#3ECF8E",
    "no_helmet": "#FF4D4D",
    "plate": "#FFB020",
    "other": "#9AA3AF",
}


def hex_to_bgr(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


CATEGORY_BGR = {k: hex_to_bgr(v) for k, v in CATEGORY_HEX.items()}


def categorize(class_name):
    key = str(class_name).strip().lower().replace(" ", "_").replace("-", "_")
    if key in NO_HELMET_NAMES:
        return "no_helmet"
    if key in HELMET_NAMES:
        return "helmet"
    if key in PLATE_NAMES:
        return "plate"
    return "other"


# Session state: taake button click / rerun par pics gayab na hon
if "violations" not in st.session_state:
    st.session_state.violations = []  # (filename, png_bytes)
if "image_result" not in st.session_state:
    st.session_state.image_result = None
if "video_summary" not in st.session_state:
    st.session_state.video_summary = None


def save_violation_in_session(img_bgr, label="no_helmet"):
    """OpenCV/YOLO ki BGR image ko PNG bytes bana kar session mein rakhta hai."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{label}_{timestamp}.png"
    st.session_state.violations.append((filename, buf.getvalue()))


# --------------------------------------------------------------------------
# Model + detection helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model(path):
    from ultralytics import YOLO

    return YOLO(path)


def get_model(path):
    """Returns (model, error_message)."""
    if not path or not os.path.exists(path):
        return None, (
            f"Model file not found: `{path}`. Put your trained weights next to "
            "app.py or enter the full path in the sidebar."
        )
    try:
        return load_model(path), None
    except ImportError:
        return None, "The `ultralytics` package is not installed. Run `pip install ultralytics`."
    except Exception as exc:
        return None, f"Could not load the model: {exc}"


def limit_width(frame, max_width=1280):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def to_png_bytes(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes()


def run_detection(model, frame_bgr, conf, iou):
    """Runs YOLO on one BGR frame. Returns (annotated_bgr, detections, plate_crops)."""
    result = model.predict(frame_bgr, conf=conf, iou=iou, verbose=False)[0]
    names = result.names
    annotated = frame_bgr.copy()
    h, w = frame_bgr.shape[:2]
    thickness = max(2, int(round(min(h, w) / 300)))
    font_scale = max(0.5, min(h, w) / 900)
    font = cv2.FONT_HERSHEY_SIMPLEX

    detections, plate_crops = [], []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        score = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w), min(y2, h)

        class_name = names[cls_id]
        category = categorize(class_name)
        color = CATEGORY_BGR[category]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        text = f"{class_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
        ty = max(y1, th + 8)
        cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(annotated, text, (x1 + 4, ty - 5), font, font_scale, (20, 20, 20), 1, cv2.LINE_AA)

        if category == "plate" and x2 > x1 and y2 > y1:
            plate_crops.append(frame_bgr[y1:y2, x1:x2].copy())

        detections.append(
            {
                "label": class_name,
                "category": category,
                "confidence": score,
                "box": (x1, y1, x2, y2),
            }
        )
    return annotated, detections, plate_crops


def summarize(detections):
    counts = {"helmet": 0, "no_helmet": 0, "plate": 0}
    for d in detections:
        if d["category"] in counts:
            counts[d["category"]] += 1
    return counts


def stat_cards_html(items):
    """items: list of (label, value, tone) where tone is green/red/amber/neutral."""
    cards = "".join(
        f'<div class="stat tone-{tone}"><div class="stat-num">{value}</div>'
        f'<div class="stat-label">{label}</div></div>'
        for label, value, tone in items
    )
    return f'<div class="stat-row">{cards}</div>'


# --------------------------------------------------------------------------
# Custom styling
# --------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Inter:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, h4, .brand-mark, .stat-num {
            font-family: 'Barlow Condensed', sans-serif;
            letter-spacing: 0.2px;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }

        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {
            background-color: #181B20;
            border-right: 1px solid rgba(255,255,255,0.06);
        }
        .brand-mark {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.45rem;
            font-weight: 700;
            color: #ECEFF3;
            margin-bottom: 6px;
        }
        .brand-mark span.dot {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 3px;
            background: linear-gradient(135deg, #FF9A45, #F25F0C);
        }
        .sidebar-sub {
            color: #9AA3AF;
            font-size: 0.85rem;
            line-height: 1.5;
            margin-bottom: 1.1rem;
        }
        .class-row {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.82rem;
            color: #C5CCD6;
            padding: 3px 0;
        }
        .class-row .swatch {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        /* ---------- Header ---------- */
        .app-title {
            font-family: 'Barlow Condensed', sans-serif;
            font-size: 2.6rem;
            font-weight: 700;
            color: #ECEFF3;
            line-height: 1.1;
            margin-bottom: 0.3rem;
        }
        .app-subtitle {
            color: #9AA3AF;
            font-size: 1.02rem;
            margin-bottom: 1.6rem;
        }

        /* ---------- Tabs ---------- */
        [data-baseweb="tab-list"] {
            gap: 28px;
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }
        [data-baseweb="tab"] {
            background: transparent;
            padding: 8px 2px;
            font-weight: 500;
            color: #9AA3AF;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            color: #ECEFF3 !important;
            border-bottom: 2px solid #FF7A1A !important;
        }

        /* ---------- Expander ---------- */
        details {
            background-color: #181B20;
            border: 1px solid rgba(255,255,255,0.06);
            border-left: 3px solid rgba(255,122,26,0.55);
            border-radius: 10px;
            margin-bottom: 14px;
        }
        summary {
            font-weight: 600;
            font-size: 0.98rem;
            color: #E4E8EE;
            padding: 4px 2px;
        }

        /* ---------- Uploader + images ---------- */
        [data-testid="stFileUploaderDropzone"] {
            background: #121418;
            border: 1px dashed rgba(255,122,26,0.45);
            border-radius: 12px;
        }
        [data-testid="stImage"] img {
            border-radius: 10px;
        }

        /* ---------- Buttons: outline by default, filled for primary ---------- */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFileUploaderDropzone"] button {
            border-radius: 10px;
            font-weight: 600;
            background: transparent;
            border: 1px solid rgba(255,122,26,0.55);
            color: #FF8A2B;
            transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: rgba(255,122,26,0.10);
            border-color: #FF8A2B;
            color: #FF9A45;
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            width: 100%;
            border: none;
            padding: 0.65rem 1rem;
            font-size: 0.98rem;
            color: #1A0B00;
            background: linear-gradient(135deg, #FF9A45, #F25F0C);
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(255,122,26,0.30);
            color: #1A0B00;
            background: linear-gradient(135deg, #FFA55C, #F96A14);
        }
        .stButton > button:disabled {
            opacity: 0.45;
        }

        /* ---------- Stat cards ---------- */
        .stat-row { display: flex; gap: 14px; margin: 0.2rem 0 1rem 0; }
        .stat {
            flex: 1;
            background: #181B20;
            border: 1px solid rgba(255,255,255,0.06);
            border-left: 4px solid;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            animation: rise 0.35s ease;
        }
        .stat.tone-green { border-left-color: #3ECF8E; }
        .stat.tone-red { border-left-color: #FF4D4D; }
        .stat.tone-amber { border-left-color: #FFB020; }
        .stat.tone-neutral { border-left-color: #6B7480; }
        .stat-num {
            font-size: 2rem;
            font-weight: 700;
            color: #ECEFF3;
            line-height: 1.1;
        }
        .stat-label { color: #9AA3AF; font-size: 0.84rem; margin-top: 2px; }
        @keyframes rise {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* ---------- Empty state ---------- */
        .empty-state {
            border: 1px dashed rgba(255,255,255,0.14);
            border-radius: 12px;
            padding: 2.6rem 1.5rem;
            text-align: center;
            color: #7D8793;
            font-size: 0.95rem;
        }

        /* ---------- Footer ---------- */
        .app-footer {
            margin-top: 3rem;
            padding-top: 1.2rem;
            border-top: 1px solid rgba(255,255,255,0.08);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 0.82rem;
            color: #6B7480;
        }
        .app-footer .footer-brand {
            font-family: 'Barlow Condensed', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: #9AA3AF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-mark"><span class="dot"></span>Roadwatch</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sidebar-sub">Finds riders without helmets and locates number '
        "plates in images and video, using a YOLO model.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("**Model**")
    model_path = st.text_input(
        "Model weights path",
        value="runs/detect/train/weights/best.pt",
        label_visibility="collapsed",
    )
    st.caption("Path to your trained YOLO weights (.pt file).")

    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
    with st.expander("Advanced"):
        iou_threshold = st.slider("IoU threshold", 0.10, 0.95, 0.45, 0.05)

    if st.button("Check model"):
        _model, _err = get_model(model_path)
        if _err:
            st.error(_err)
        else:
            st.success("Model loaded.")
            rows = "".join(
                f'<div class="class-row"><span class="swatch" style="background:{CATEGORY_HEX[categorize(n)]};"></span>'
                f"{n} → {CATEGORY_LABELS[categorize(n)]}</div>"
                for n in _model.names.values()
            )
            st.markdown(rows, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("For educational use only.")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<div class="app-title">Helmet & Number Plate Detection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Upload an image or video to spot riders without helmets and locate their number plates.</div>',
    unsafe_allow_html=True,
)

tab_image, tab_video, tab_violations, tab_about = st.tabs(
    ["Image", "Video", "Violations", "About"]
)


# --------------------------------------------------------------------------
# Tab 1 — Image
# --------------------------------------------------------------------------
with tab_image:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        source = st.radio("Image source", ["Upload image", "Use camera"], horizontal=True)
        if source == "Upload image":
            image_file = st.file_uploader(
                "Choose an image", type=["jpg", "jpeg", "png", "webp"], key="image_uploader"
            )
        else:
            image_file = st.camera_input("Take a photo")

        frame_bgr = None
        if image_file is not None:
            pil_img = Image.open(image_file).convert("RGB")
            frame_bgr = limit_width(cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR))
            st.image(pil_img, caption="Original", use_container_width=True)

        run_image = st.button("Run detection", type="primary", disabled=frame_bgr is None, key="run_image")

    if run_image and frame_bgr is not None:
        model, err = get_model(model_path)
        if err:
            st.session_state.image_result = {"error": err}
        else:
            with st.spinner("Detecting..."):
                annotated, detections, crops = run_detection(model, frame_bgr, confidence, iou_threshold)
            counts = summarize(detections)
            has_violation = counts["no_helmet"] > 0
            if has_violation:
                save_violation_in_session(annotated, "no_helmet")
            st.session_state.image_result = {
                "name": getattr(image_file, "name", "camera.jpg"),
                "annotated_png": to_png_bytes(annotated),
                "detections": detections,
                "crops_png": [to_png_bytes(c) for c in crops],
                "counts": counts,
                "violation": has_violation,
            }

    with right:
        res = st.session_state.image_result
        if res is None:
            st.markdown(
                '<div class="empty-state">Results will appear here after you run detection.</div>',
                unsafe_allow_html=True,
            )
        elif "error" in res:
            st.error(res["error"])
        else:
            c = res["counts"]
            st.markdown(
                stat_cards_html(
                    [
                        ("Helmets", c["helmet"], "green"),
                        ("No helmet", c["no_helmet"], "red"),
                        ("Number plates", c["plate"], "amber"),
                    ]
                ),
                unsafe_allow_html=True,
            )
            if res["violation"]:
                st.warning("No-helmet violation detected. A snapshot was saved to the Violations tab.")
            elif not res["detections"]:
                st.info("Nothing detected. Try lowering the confidence threshold in the sidebar.")
            st.image(res["annotated_png"], caption="Detection result", use_container_width=True)
            st.download_button(
                "Download annotated image",
                data=res["annotated_png"],
                file_name=f"annotated_{os.path.splitext(res['name'])[0]}.png",
                mime="image/png",
                key="dl_annotated",
            )

            with st.expander("Detection details", expanded=False):
                if res["detections"]:
                    df = pd.DataFrame(
                        [
                            {
                                "Object": d["label"],
                                "Type": CATEGORY_LABELS[d["category"]],
                                "Confidence": f"{d['confidence'] * 100:.1f}%",
                                "Box (x1, y1, x2, y2)": str(d["box"]),
                            }
                            for d in res["detections"]
                        ]
                    )
                    st.dataframe(df, hide_index=True, use_container_width=True)
                else:
                    st.caption("No objects detected.")

            with st.expander("Number plate crops", expanded=False):
                if res["crops_png"]:
                    crop_cols = st.columns(2)
                    for i, crop in enumerate(res["crops_png"]):
                        with crop_cols[i % 2]:
                            st.image(crop, caption=f"Plate {i + 1}", use_container_width=True)
                else:
                    st.caption("No number plates detected.")


# --------------------------------------------------------------------------
# Tab 2 — Video
# --------------------------------------------------------------------------
with tab_video:
    video_file = st.file_uploader(
        "Choose a video", type=["mp4", "avi", "mov", "mkv"], key="video_uploader"
    )

    with st.expander("Video settings", expanded=False):
        v1, v2 = st.columns(2)
        with v1:
            frame_step = st.slider(
                "Process every Nth frame", 1, 10, 3,
                help="Higher values run faster but may miss quick events.",
            )
        with v2:
            cooldown_s = st.slider(
                "Seconds between saved violations", 1, 10, 3,
                help="Stops the gallery filling up with near-identical frames.",
            )

    run_video = st.button("Process video", type="primary", disabled=video_file is None, key="run_video")
    st.caption("Processing stops if you leave or interact with the page while it is running.")

    stats_slot = st.empty()
    progress_slot = st.empty()
    frame_slot = st.empty()

    summary = st.session_state.video_summary
    if summary and not run_video:
        stats_slot.markdown(
            stat_cards_html(
                [
                    ("Frames processed", summary["frames"], "neutral"),
                    ("Violations saved", summary["violations"], "red"),
                    ("Most riders without helmet in one frame", summary["max_no_helmet"], "amber"),
                ]
            ),
            unsafe_allow_html=True,
        )

    if run_video and video_file is not None:
        model, err = get_model(model_path)
        if err:
            st.error(err)
        else:
            tmp_path = None
            try:
                suffix = os.path.splitext(video_file.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(video_file.getbuffer())
                    tmp_path = tmp.name

                cap = cv2.VideoCapture(tmp_path)
                if not cap.isOpened():
                    st.error("Could not open this video file.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    if not fps or fps != fps or fps <= 0:
                        fps = 25.0
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    cooldown_frames = int(cooldown_s * fps)

                    progress = progress_slot.progress(0.0)
                    idx = processed = saved = max_no_helmet = 0
                    last_saved = -10**9

                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        idx += 1
                        if (idx - 1) % frame_step != 0:
                            continue

                        frame = limit_width(frame)
                        annotated, detections, _ = run_detection(model, frame, confidence, iou_threshold)
                        counts = summarize(detections)
                        processed += 1
                        max_no_helmet = max(max_no_helmet, counts["no_helmet"])

                        if counts["no_helmet"] > 0 and (idx - last_saved) >= cooldown_frames:
                            save_violation_in_session(annotated, "no_helmet")
                            saved += 1
                            last_saved = idx

                        frame_slot.image(annotated, channels="BGR", use_container_width=True)
                        if total > 0:
                            progress.progress(min(idx / total, 1.0))
                        stats_slot.markdown(
                            stat_cards_html(
                                [
                                    ("Frames processed", processed, "neutral"),
                                    ("Violations saved", saved, "red"),
                                    ("Most riders without helmet in one frame", max_no_helmet, "amber"),
                                ]
                            ),
                            unsafe_allow_html=True,
                        )

                    cap.release()
                    progress_slot.empty()
                    st.session_state.video_summary = {
                        "frames": processed,
                        "violations": saved,
                        "max_no_helmet": max_no_helmet,
                    }
                    if saved:
                        st.warning(f"{saved} violation snapshot(s) saved to the Violations tab.")
                    else:
                        st.success("Finished. No violations were saved.")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)


# --------------------------------------------------------------------------
# Tab 3 — Violations gallery (your original gallery code)
# --------------------------------------------------------------------------
with tab_violations:
    # --- UI Section: Detected Violations Gallery + Downloads ---
    if st.session_state.violations:
        st.subheader(f"Detected Violations ({len(st.session_state.violations)})")

        # 1) Saari pics ko ek ZIP mein pack karein (unzip karne par folder banega)
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, img_bytes in st.session_state.violations:
                zf.writestr(f"Violations_Evidence/{fname}", img_bytes)

        col_zip, col_clear = st.columns(2)
        with col_zip:
            st.download_button(
                label="Download All (Violations_Evidence.zip)",
                data=zip_buffer.getvalue(),
                file_name="Violations_Evidence.zip",
                mime="application/zip",
            )
        with col_clear:
            if st.button("Clear Gallery"):
                st.session_state.violations = []
                st.rerun()

        # 2) Individual image preview + separate download button
        cols = st.columns(3)
        for idx, (fname, img_bytes) in enumerate(st.session_state.violations):
            with cols[idx % 3]:
                st.image(img_bytes, caption=fname)
                st.download_button(
                    label="Download Image",
                    data=img_bytes,
                    file_name=fname,
                    mime="image/png",
                    key=f"dl_{idx}_{fname}",
                )
    else:
        st.markdown(
            '<div class="empty-state">No violations yet. Snapshots of riders without helmets will be collected here.</div>',
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# Tab 4 — About
# --------------------------------------------------------------------------
with tab_about:
    st.markdown("#### What this app does")
    st.write(
        "Roadwatch runs your YOLO model on images or video. It draws a box around every "
        "helmet, every rider without a helmet, and every number plate it finds. Any frame "
        "that contains a rider without a helmet is saved as a snapshot in the Violations tab, "
        "where you can download them one by one or all together as a ZIP."
    )

    st.markdown("#### How classes are matched")
    st.write(
        "The app groups your model's classes into the three types below. If your model "
        "uses different class names, edit the name sets near the top of `app.py`."
    )
    class_info = pd.DataFrame(
        [
            ("Helmet", "green", ", ".join(sorted(HELMET_NAMES))),
            ("No helmet", "red", ", ".join(sorted(NO_HELMET_NAMES))),
            ("Number plate", "amber", ", ".join(sorted(PLATE_NAMES))),
        ],
        columns=["Type", "Box colour", "Class names recognised"],
    )
    st.dataframe(class_info, hide_index=True, use_container_width=True)

    st.markdown("#### Tips for better results")
    with st.expander("Detections are missing or wrong"):
        st.write(
            "Lower the confidence threshold in the sidebar if objects are missed, and raise "
            "it if you see false detections. For video, use a smaller frame step so quick "
            "events are not skipped. Use the Check model button to confirm your class names "
            "are mapped to the right type."
        )
    with st.expander("Video processing is slow"):
        st.write(
            "Increase the frame step in Video settings. Frames wider than 1280 pixels are "
            "resized automatically, and running the model on a GPU makes a large difference."
        )

    st.markdown("#### A note on use")
    st.caption(
        "This app is for educational purposes only. Detections can be wrong, so any "
        "violation snapshot should be reviewed by a person before it is acted on."
    )


# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-footer">
        <span class="footer-brand">Roadwatch</span>
        <span>Educational project — detections should be reviewed by a person</span>
    </div>
    """,
    unsafe_allow_html=True,
)