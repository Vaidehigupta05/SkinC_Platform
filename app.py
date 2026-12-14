import os
import urllib.parse
import pandas as pd
from PIL import Image
import streamlit as st
from backend.engine import SkinCEngine

st.set_page_config(page_title="SkinC Platform", page_icon="🔬", layout="wide")


@st.cache_resource
def load_engine():
    return SkinCEngine(
        phase1_path="models/phase1_mobilenetv2_finetuned.pth",
        phase2_path="models/phase2_triage_mobilenetv2_best.pth",
    )


st.title("SkinC Platform — AI Skin Analysis & Care Tracker")
st.caption("Educational & triage prototype only — not a substitute for professional dermatological diagnosis.")

with st.sidebar:
    st.header("1. User Profile")
    user_id = st.text_input("Username / ID", value="vaidehi_demo").strip().lower() or "vaidehi_demo"
    city = st.text_input("City / Area (for Dermatologist Locator)", value="Pune").strip() or "Pune"

    st.subheader("2. Skin & Allergies")
    skin_type = st.selectbox("Skin Type", ["Oily", "Combination", "Dry", "Sensitive", "Normal"])
    allergies = st.multiselect(
        "Known Allergies / Sensitivities",
        ["Fragrance", "Salicylic Acid", "Niacinamide", "Retinoids", "Essential Oils"],
    )

    st.subheader("3. Lifestyle Factors")
    sun_exposure = st.select_slider("Daily Sun Exposure", options=["Low", "Moderate", "High"], value="Moderate")
    sleep_hours = st.slider("Average Sleep (hours/night)", min_value=3, max_value=10, value=7)
    water_intake = st.select_slider("Daily Hydration", options=["Low", "Adequate", "High"], value="Adequate")
    stress_level = st.select_slider("Stress Level", options=["Low", "Moderate", "High"], value="Moderate")

user_profile = {
    "city": city,
    "skin_type": skin_type,
    "allergies": allergies,
    "lifestyle": {
        "sun_exposure": sun_exposure,
        "sleep_hours": sleep_hours,
        "water_intake": water_intake,
        "stress_level": stress_level,
    },
}

try:
    engine = load_engine()
except Exception as e:
    st.error(f"Failed to load model checkpoints from `models/`.\n\nDetails: {e}")
    st.stop()

tab_scan, tab_history = st.tabs(["New Skin Scan & Care Plan", "History & Progress Tracker"])

with tab_scan:
    col_upload, col_result = st.columns([1, 1.4], gap="large")

    with col_upload:
        st.subheader("Upload or Capture Skin Image")
        input_mode = st.radio("Input Source", ["Upload Image", "Use Webcam"], horizontal=True)
        uploaded_file = (
            st.file_uploader("Choose a clear, well-lit image", type=["jpg", "jpeg", "png", "webp"])
            if input_mode == "Upload Image"
            else st.camera_input("Take a photo")
        )

        if uploaded_file is not None:
            pil_img = Image.open(uploaded_file)
            st.image(pil_img, caption="Input Image", use_container_width=True)
            analyze_clicked = st.button("Analyze Skin & Generate Plan", type="primary", use_container_width=True)
        else:
            analyze_clicked = False

    with col_result:
        st.subheader("Analysis & Personalized Recommendations")
        if uploaded_file is not None and analyze_clicked:
            with st.spinner("Running two-stage triage and skin analysis..."):
                result = engine.analyze_scan(user_id=user_id, pil_image=pil_img, profile=user_profile)

            if result["stage"] == "phase2_triage":
                g = result["guidance"]
                st.error(f"**MEDICAL TRIAGE ALERT:** {g['title']} (Confidence: {result['confidence']*100:.1f}%)")
                st.warning(g["warning"])
                st.info(f"**Care & Red-Flag Guidance:** {g['red_flags']}")

                query = urllib.parse.quote_plus(f"dermatologist near {city}")
                maps_url = f"https://www.google.com/maps/search/?api=1&query={query}"
                st.link_button(f"Find Nearby Dermatologists in {city}", maps_url, type="primary")
            else:
                st.success(
                    f"**Detected Concern:** {result['condition']}  |  "
                    f"**Confidence:** {result['confidence']*100:.1f}%  |  "
                    f"**Severity:** {result['severity']}"
                )

                if result["refer_dermatologist"]:
                    st.error("**High Severity:** Consider consulting a dermatologist before starting active treatments.")
                    query = urllib.parse.quote_plus(f"dermatologist near {city}")
                    st.link_button(f"Locate Dermatologists in {city}", f"https://www.google.com/maps/search/?api=1&query={query}")

                st.markdown("#### Personalized Home & Lifestyle Remedies")
                for tip in result["home_remedies"]:
                    st.markdown(f"- {tip}")

                st.markdown(f"#### Allergen-Safe Skincare Routine ({skin_type} Skin)")
                if result["products"]:
                    for prod in result["products"]:
                        st.markdown(f"- **{prod['step']}:** {prod['name']}")
                else:
                    st.info("All catalog products were filtered out by your allergy selections.")

                with st.expander("View Full Phase 1 Condition Probability Breakdown"):
                    score_df = pd.DataFrame(
                        [{"Condition": k, "Probability (%)": round(v * 100, 2)} for k, v in result["all_scores"].items()]
                    ).sort_values("Probability (%)", ascending=False)
                    st.bar_chart(score_df.set_index("Condition"))
        elif uploaded_file is None:
            st.info("Set your profile in the sidebar and upload an image to run analysis.")

with tab_history:
    st.subheader(f"Scan History & Progress for `{user_id}`")
    history = engine.get_user_history(user_id)

    if not history:
        st.info("No scans logged yet for this user ID.")
    else:
        df = pd.DataFrame([
            {
                "Timestamp": h["timestamp"],
                "Scan ID": h["scan_id"],
                "Stage": "Medical Triage" if h["stage"] == "phase2_triage" else "Cosmetic Care",
                "Condition": h["condition"],
                "Confidence (%)": round(h["confidence"] * 100, 1),
                "Severity": h["severity"],
            }
            for h in history
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)

        cosmetic_records = [h for h in history if h["stage"] == "phase1_cosmetic"]
        if len(cosmetic_records) >= 2:
            st.markdown("#### Condition Confidence Trend Over Time")
            trend_df = pd.DataFrame([
                {"Timestamp": h["timestamp"], "Confidence (%)": round(h["confidence"] * 100, 1)}
                for h in cosmetic_records
            ]).set_index("Timestamp")
            st.line_chart(trend_df)

        if len(history) >= 2:
            st.markdown("#### Before & After Visual Comparison")
            labels = [f"{i+1}. {h['timestamp']} — {h['condition']} ({h['severity']})" for i, h in enumerate(history)]
            c1, c2 = st.columns(2)
            with c1:
                idx_before = st.selectbox("Earlier Scan (Before)", range(len(history)), index=0, format_func=lambda i: labels[i])
                if os.path.exists(history[idx_before]["image_path"]):
                    st.image(history[idx_before]["image_path"], caption=f"Before: {labels[idx_before]}", use_container_width=True)
            with c2:
                idx_after = st.selectbox("Later Scan (After)", range(len(history)), index=len(history) - 1, format_func=lambda i: labels[i])
                if os.path.exists(history[idx_after]["image_path"]):
                    st.image(history[idx_after]["image_path"], caption=f"After: {labels[idx_after]}", use_container_width=True)