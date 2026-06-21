# dashboard.py - responsive multi-display (desktop + iPad + phone)

import streamlit as st
import cv2
import numpy as np
import time
from PIL import Image

from pizza_detector import PizzaDetector
from slice_analyzer import SliceAnalyzer
from calibration_params import PIXELS_PER_CM
from esp32_comm import send_cut_command, send_emergency_stop, check_status, MOCK_MODE

CAMERA_INDEX = 3   # IVCam — tukar ikut index sebenar

# --- PAGE CONFIG ---
st.set_page_config(page_title="OMNISLICER", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
    <style>
    /* ===== BASE ===== */
    .block-container {
        padding-top: 2.5rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 100% !important;
    }
    div[data-testid="stVerticalBlock"] {
        gap: 0.5rem !important;
    }
    div.stButton > button {
        height: 60px !important;
        font-size: 18px !important;
        font-weight: bold !important;
        border-radius: 10px !important;
        border: none !important;
        transition: all 0.2s !important;
    }
    div.stButton > button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3) !important;
    }
    h1 { font-size: 28px !important; margin-bottom: 0 !important; }
    h3 { font-size: 18px !important; margin-bottom: 0.3rem !important; }
    hr { margin: 0.5rem 0 !important; }
    div[data-testid="stMetric"] { padding: 0.2rem !important; }
    div[data-testid="stMetricValue"] { font-size: 22px !important; }
    div[data-testid="stMetricLabel"] { font-size: 13px !important; }

    /* ===== WARNA BUTANG ===== */
    div.stButton > button:has(div:contains("EMERGENCY")) {
        background: linear-gradient(135deg, #ff1744, #d50000) !important;
        color: white !important;
        border: 3px solid #b71c1c !important;
        height: 70px !important;
        font-size: 20px !important;
    }
    div.stButton > button:has(div:contains("START")) {
        background: linear-gradient(135deg, #00e676, #00c853) !important;
        color: white !important;
    }
    div.stButton > button:has(div:contains("TURN OFF")) {
        background: linear-gradient(135deg, #ff5252, #c62828) !important;
        color: white !important;
    }
    div.stButton > button:has(div:contains("SMALL")) {
        background: linear-gradient(135deg, #448aff, #2962ff) !important;
        color: white !important;
        height: 75px !important;
    }
    div.stButton > button:has(div:contains("MEDIUM")) {
        background: linear-gradient(135deg, #ffb74d, #fb8c00) !important;
        color: white !important;
        height: 75px !important;
    }
    div.stButton > button:has(div:contains("LARGE")) {
        background: linear-gradient(135deg, #ba68c8, #8e24aa) !important;
        color: white !important;
        height: 75px !important;
    }
    div.stButton > button:has(div:contains("SEND")) {
        background: linear-gradient(135deg, #00e5ff, #00b8d4) !important;
        color: white !important;
        height: 65px !important;
    }
    div.stButton > button:has(div:contains("DETECT")),
    div.stButton > button:has(div:contains("CUBA")) {
        background: linear-gradient(135deg, #78909c, #546e7a) !important;
        color: white !important;
    }
    div.stButton > button:disabled {
        background: #37474f !important;
        color: #78909c !important;
        opacity: 0.5 !important;
    }

    /* ===== DESKTOP BESAR (> 1400px) ===== */
    @media (min-width: 1400px) {
        .block-container {
            padding-top: 3rem !important;
            padding-left: 4rem !important;
            padding-right: 4rem !important;
            max-width: 1600px !important;
            margin: 0 auto !important;
        }
        h1 { font-size: 36px !important; }
        div.stButton > button { height: 70px !important; font-size: 20px !important; }
        div.stButton > button:has(div:contains("SMALL")),
        div.stButton > button:has(div:contains("MEDIUM")),
        div.stButton > button:has(div:contains("LARGE")) {
            height: 90px !important;
            font-size: 22px !important;
        }
        div[data-testid="stMetricValue"] { font-size: 28px !important; }
    }

    /* ===== TABLET / iPad (768px - 1399px) ===== */
    @media (min-width: 768px) and (max-width: 1399px) {
        .block-container {
            padding-top: 2.5rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
        }
        h1 { font-size: 28px !important; }
        div.stButton > button { height: 60px !important; }
    }

    /* ===== PHONE (< 768px) ===== */
    @media (max-width: 767px) {
        .block-container {
            padding-top: 2rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }
        h1 { font-size: 24px !important; }
        div.stButton > button {
            height: 55px !important;
            font-size: 16px !important;
        }
        div[data-testid="stMetricValue"] { font-size: 18px !important; }
        div[data-testid="stMetricLabel"] { font-size: 11px !important; }
    }
    </style>
""", unsafe_allow_html=True)

# --- SESSION STATE ---
defaults = {
    'robot_power': False, 'robot_status': "OFFLINE",
    'selected_pizza': None, 'detection_done': False,
    'pizza_result': None, 'slice_result': None,
    'result_image': None, 'sent_to_robot': False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --- DETECTOR (cache) ---
@st.cache_resource
def load_detector():
    return PizzaDetector()

@st.cache_resource
def load_analyzer():
    return SliceAnalyzer(pixels_per_cm=PIXELS_PER_CM, mode="medium")

detector = load_detector()
analyzer = load_analyzer()

# --- FUNGSI DETECT ---
def run_detection(mode: str):
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        return None, None, None

    for _ in range(40):
        cap.read()
        time.sleep(0.03)

    pizza_res = None
    for attempt in range(15):
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.1)
            continue
        result = detector.detect(frame)
        if result.get("detected"):
            pizza_res = result
            break
        time.sleep(0.15)

    cap.release()

    if pizza_res is None:
        return None, None, None

    analyzer.set_mode(mode)
    warped    = pizza_res["frame_undist"]
    slice_res = analyzer.analyze(warped, pizza_res)

    vis = detector.draw(warped, pizza_res)
    vis = analyzer.draw(vis, pizza_res, slice_res)
    vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(vis_rgb)

    return pizza_res, slice_res, img_pil


# ================================================================
# HEADER
# ================================================================
head_col1, head_col2 = st.columns([3, 1])
with head_col1:
    st.markdown("# 🍕 OMNISLICER")
with head_col2:
    if MOCK_MODE:
        st.caption("⚠️ MOCK MODE")

# ================================================================
# MAIN — 2 KOLUM
# ================================================================
left_col, right_col = st.columns([1, 1], gap="medium")

# ----------------------------------------------------------------
# KIRI — CONTROL PANEL
# ----------------------------------------------------------------
with left_col:
    if st.button("🚨 EMERGENCY STOP", key="estop",
                 use_container_width=True):
        send_emergency_stop()
        st.session_state.robot_power    = False
        st.session_state.robot_status   = "EMERGENCY STOPPED"
        st.session_state.selected_pizza = None
        st.session_state.detection_done = False
        st.session_state.sent_to_robot  = False
        st.rerun()

    pc, sc = st.columns([1, 1])
    with pc:
        if st.session_state.robot_power:
            if st.button("🔴 TURN OFF", key="btn_off",
                         use_container_width=True):
                st.session_state.robot_power    = False
                st.session_state.robot_status   = "OFFLINE"
                st.session_state.selected_pizza = None
                st.session_state.detection_done = False
                st.session_state.sent_to_robot  = False
                st.rerun()
        else:
            if st.button("🟢 START", key="btn_on",
                         use_container_width=True):
                st.session_state.robot_power  = True
                st.session_state.robot_status = "READY"
                st.rerun()

    with sc:
        status = st.session_state.robot_status
        if status in ("EMERGENCY STOPPED", "OFFLINE", "DETECTION FAILED"):
            st.error(f"**{status}**")
        elif "DETECTING" in status:
            st.warning(f"**{status}**")
        elif "DONE" in status:
            st.success(f"**{status}**")
        else:
            st.success(f"**{status}**")

    st.markdown("### 🍕 Pizza Size")

    is_disabled = (not st.session_state.robot_power
                   or st.session_state.robot_status == "EMERGENCY STOPPED")

    cs, cm, cl = st.columns(3)
    with cs:
        lbl = "✅ SMALL" if st.session_state.selected_pizza == "small" else "SMALL\n4 pcs"
        if st.button(lbl, disabled=is_disabled, key="btn_s",
                     use_container_width=True):
            st.session_state.selected_pizza = "small"
            st.session_state.detection_done = False
            st.session_state.sent_to_robot  = False
            st.session_state.robot_status   = "DETECTING..."
            st.rerun()
    with cm:
        lbl = "✅ MEDIUM" if st.session_state.selected_pizza == "medium" else "MEDIUM\n6 pcs"
        if st.button(lbl, disabled=is_disabled, key="btn_m",
                     use_container_width=True):
            st.session_state.selected_pizza = "medium"
            st.session_state.detection_done = False
            st.session_state.sent_to_robot  = False
            st.session_state.robot_status   = "DETECTING..."
            st.rerun()
    with cl:
        lbl = "✅ LARGE" if st.session_state.selected_pizza == "large" else "LARGE\n8 pcs"
        if st.button(lbl, disabled=is_disabled, key="btn_l",
                     use_container_width=True):
            st.session_state.selected_pizza = "large"
            st.session_state.detection_done = False
            st.session_state.sent_to_robot  = False
            st.session_state.robot_status   = "DETECTING..."
            st.rerun()

    st.caption("Pastikan pinggan dalam frame sebelum pilih size")

    if st.session_state.detection_done and st.session_state.slice_result:
        slice_equal = st.session_state.slice_result.get("is_equal", False)

        st.markdown("### 🤖 Robot")
        if st.session_state.sent_to_robot:
            st.success("✅ Sent to robot")
        else:
            if st.button("🚀 SEND & CUT", use_container_width=True,
                         disabled=not slice_equal):
                with st.spinner("Sending..."):
                    result = send_cut_command(
                        st.session_state.pizza_result,
                        st.session_state.slice_result)
                if result["status"] == "ok":
                    st.session_state.robot_status  = "CUTTING DONE"
                    st.session_state.sent_to_robot = True
                    st.rerun()
                else:
                    st.error(f"❌ {result['message']}")

        if st.button("🔄 DETECT SEMULA", use_container_width=True):
            st.session_state.detection_done = False
            st.session_state.sent_to_robot  = False
            st.session_state.robot_status   = "DETECTING..."
            st.rerun()

    if st.session_state.robot_status == "DETECTION FAILED":
        if st.button("🔁 CUBA SEMULA", use_container_width=True):
            st.session_state.robot_status = "DETECTING..."
            st.rerun()

# ----------------------------------------------------------------
# KANAN — DETECTION RESULT
# ----------------------------------------------------------------
with right_col:
    if (st.session_state.selected_pizza is not None
            and not st.session_state.detection_done
            and st.session_state.robot_status == "DETECTING..."):

        with st.spinner(f"📷 Detecting {st.session_state.selected_pizza.upper()}..."):
            pizza_res, slice_res, img = run_detection(
                st.session_state.selected_pizza)

        if pizza_res is None:
            st.session_state.robot_status = "DETECTION FAILED"
            st.rerun()
        else:
            st.session_state.pizza_result   = pizza_res
            st.session_state.slice_result   = slice_res
            st.session_state.result_image   = img
            st.session_state.detection_done = True
            st.session_state.robot_status   = "DETECTION DONE"
            st.rerun()

    if st.session_state.detection_done and st.session_state.pizza_result:
        pizza_res = st.session_state.pizza_result
        slice_res = st.session_state.slice_result
        img       = st.session_state.result_image

        if img is not None:
            st.image(img, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Diameter", f"{pizza_res['diameter_cm']:.1f} cm")
        m2.metric("Radius",   f"{pizza_res['radius_cm']:.1f} cm")
        m3.metric("Luas",     f"{pizza_res['area_cm2']:.0f} cm²")

        if slice_res and slice_res.get("detected"):
            equal = slice_res["is_equal"]
            ep    = slice_res["equal_pct"]
            if equal:
                st.success(f"✅ SAMA RATA ({ep:.1f}%)  •  "
                          f"Centroid ({pizza_res['centroid_px'][0]:.0f}, "
                          f"{pizza_res['centroid_px'][1]:.0f})")
            else:
                st.warning(f"⚠️ TIDAK SAMA RATA ({ep:.1f}%)")

            slice_data = []
            for sl in slice_res["slices"]:
                slice_data.append({
                    "Slice" : f"S{sl['index']}",
                    "Angle" : f"{sl['a_start']:.0f}°-{sl['a_end']:.0f}°",
                    "Area"  : f"{sl['area_cm2']:.1f} cm²",
                    "Beza"  : f"{sl['diff_pct']:.1f}%",
                    "✓"     : "✅" if sl["is_equal"] else "⚠️",
                })
            st.dataframe(slice_data, use_container_width=True,
                         hide_index=True, height=200)
    else:
        st.info("👈 Pilih pizza size untuk mula detection")