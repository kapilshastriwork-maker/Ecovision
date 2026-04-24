"""
EcoVision — AI-Powered Crop Health Monitoring System
Main Streamlit Application
BCA Final Year Project | Manipal University Jaipur 2026 | Kapil Shastri (2214506485)
"""

import io
import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from modules.image_processor import ImageProcessor
from modules.ndvi_calculator import NDVICalculator
from modules.water_stress_detector import WaterStressDetector
from modules.weather_integrator import WeatherIntegrator
from modules.report_generator import ReportGenerator
from utils.translations import t, TRANSLATIONS

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EcoVision",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .eco-header {
        background: linear-gradient(135deg, #2d6a2d 0%, #52b052 100%);
        padding: 1.2rem 2rem;
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }
    .eco-header h1 {
        color: white !important;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: 1px;
    }
    .eco-header .eco-icon {
        font-size: 2.4rem;
        vertical-align: middle;
        margin-right: 0.5rem;
    }
    .status-healthy {
        background-color: #2d6a2d;
        color: white;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .status-moderate {
        background-color: #b37700;
        color: white;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .status-critical {
        background-color: #8b0000;
        color: white;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .priority-high { background-color:#8b0000; color:white; padding:5px 14px; border-radius:6px; font-weight:bold; display:inline-block; }
    .priority-medium { background-color:#b37700; color:white; padding:5px 14px; border-radius:6px; font-weight:bold; display:inline-block; }
    .priority-low { background-color:#2d6a2d; color:white; padding:5px 14px; border-radius:6px; font-weight:bold; display:inline-block; }
    .priority-none { background-color:#444444; color:white; padding:5px 14px; border-radius:6px; font-weight:bold; display:inline-block; }
    .action-box {
        background-color: #f5f9f5;
        border-left: 4px solid #2d6a2d;
        padding: 14px 18px;
        border-radius: 6px;
        font-size: 1rem;
        line-height: 1.6;
    }
    .eco-footer {
        text-align: center;
        color: #888;
        font-size: 0.85rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #ddd;
    }
    div[data-testid="metric-container"] {
        background-color: #f0f7f0;
        border: 1px solid #c8e6c8;
        border-radius: 10px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ── INDIAN STATES ─────────────────────────────────────────────────────────────
INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
    "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands", "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"
]


# ── DEMO IMAGE GENERATOR ──────────────────────────────────────────────────────
def generate_demo_image(demo_type):
    """Generate a synthetic numpy RGB image simulating different field conditions."""
    np.random.seed(42)
    h, w = 300, 300

    if demo_type == 1:  # Healthy Field
        # Mostly green (high NIR proxy), low red
        red = np.random.uniform(0.1, 0.25, (h, w)).astype(np.float32)
        green = np.random.uniform(0.55, 0.85, (h, w)).astype(np.float32)
        blue = np.random.uniform(0.1, 0.3, (h, w)).astype(np.float32)

    elif demo_type == 2:  # Drought Stress
        # High red, low green in large patches
        red = np.random.uniform(0.5, 0.85, (h, w)).astype(np.float32)
        green = np.random.uniform(0.1, 0.3, (h, w)).astype(np.float32)
        blue = np.random.uniform(0.05, 0.2, (h, w)).astype(np.float32)
        # Add some healthy corners
        red[:80, :80] = np.random.uniform(0.1, 0.25, (80, 80))
        green[:80, :80] = np.random.uniform(0.55, 0.75, (80, 80))

    elif demo_type == 3:  # Waterlogging
        # Mixed: edges very stressed, centre moderate
        red = np.random.uniform(0.3, 0.6, (h, w)).astype(np.float32)
        green = np.random.uniform(0.2, 0.45, (h, w)).astype(np.float32)
        blue = np.random.uniform(0.3, 0.6, (h, w)).astype(np.float32)
        # Edges heavily stressed (waterlogging)
        red[:50, :] = np.random.uniform(0.7, 0.9, (50, w))
        green[:50, :] = np.random.uniform(0.05, 0.15, (50, w))
        red[-50:, :] = np.random.uniform(0.7, 0.9, (50, w))
        green[-50:, :] = np.random.uniform(0.05, 0.15, (50, w))

    else:  # Mixed Conditions
        red = np.random.uniform(0.15, 0.7, (h, w)).astype(np.float32)
        green = np.random.uniform(0.15, 0.7, (h, w)).astype(np.float32)
        blue = np.random.uniform(0.1, 0.4, (h, w)).astype(np.float32)
        # Healthy patch
        red[50:130, 50:130] = np.random.uniform(0.1, 0.2, (80, 80))
        green[50:130, 50:130] = np.random.uniform(0.6, 0.8, (80, 80))
        # Stressed patch
        red[160:240, 160:240] = np.random.uniform(0.65, 0.85, (80, 80))
        green[160:240, 160:240] = np.random.uniform(0.08, 0.18, (80, 80))

    image = np.stack([red, green, blue], axis=-1)
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    return image


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌐 " + t('language_label'))
    lang_choice = st.selectbox(
        t('language_label'),
        options=['English', 'हिंदी'],
        label_visibility='collapsed'
    )
    lang = 'en' if lang_choice == 'English' else 'hi'
    st.session_state['lang'] = lang

    st.markdown("---")
    st.markdown(f"### {t('step1_header', lang)}")

    farm_name = st.text_input(t('farm_name_label', lang), value="")
    farmer_name = st.text_input(t('farmer_name_label', lang), value="")
    state = st.selectbox(t('state_label', lang), options=INDIAN_STATES,
                         index=INDIAN_STATES.index("Madhya Pradesh"))
    latitude = st.number_input(t('latitude_label', lang), min_value=6.0, max_value=37.5,
                               value=23.0, step=0.0001, format="%.4f",
                               help=t('lat_help', lang))
    longitude = st.number_input(t('longitude_label', lang), min_value=68.0, max_value=97.5,
                                value=78.0, step=0.0001, format="%.4f")

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="eco-header">
    <h1><span class="eco-icon">🌱</span> {t('app_title', lang)}</h1>
</div>
""", unsafe_allow_html=True)
st.markdown(f"**{t('app_subtitle', lang)}**")
st.markdown("---")

# ── STEP 2: IMAGE UPLOAD ──────────────────────────────────────────────────────
st.markdown(f"### {t('step2_header', lang)}")

col_upload, col_demo = st.columns([1, 1])

with col_upload:
    uploaded_file = st.file_uploader(
        t('upload_label', lang),
        type=['png', 'jpg', 'jpeg', 'tif', 'tiff'],
        label_visibility='visible'
    )

with col_demo:
    demo_options = [
        'None',
        t('demo_option1', lang),
        t('demo_option2', lang),
        t('demo_option3', lang),
        t('demo_option4', lang),
    ]
    demo_choice = st.selectbox(t('demo_label', lang), options=demo_options)

# ── ANALYSE BUTTON ────────────────────────────────────────────────────────────
analyse_clicked = st.button(t('analyse_button', lang), use_container_width=True,
                            type='primary')

# ── ANALYSIS LOGIC ────────────────────────────────────────────────────────────
if analyse_clicked:
    # Validate inputs
    has_image = (uploaded_file is not None) or (demo_choice != 'None')
    if not has_image:
        st.error(t('error_no_image', lang))
        st.stop()
    if not farm_name.strip():
        st.error(t('error_no_farm', lang))
        st.stop()

    try:
        with st.spinner(t('processing_msg', lang)):

            processor = ImageProcessor()
            ndvi_calc = NDVICalculator()
            stress_detector = WaterStressDetector()
            weather_integrator = WeatherIntegrator()
            report_gen = ReportGenerator()

            # Step 3: Load image
            if uploaded_file is not None:
                image_array = processor.validate_and_load(uploaded_file)
            else:
                demo_index = demo_options.index(demo_choice)  # 1-4
                image_array = generate_demo_image(demo_index)

            # Step 4: Preprocess
            bands = processor.preprocess(image_array)
            red_band = bands['red']
            nir_band = bands['nir']

            # Step 5-6: NDVI
            ndvi_array = ndvi_calc.calculate(red_band, nir_band)
            health_map = ndvi_calc.classify(ndvi_array)

            # Step 7: Stats
            ndvi_stats = ndvi_calc.get_statistics(ndvi_array, health_map)

            # Step 8: Heatmap
            ndvi_fig, ndvi_buffer = ndvi_calc.generate_heatmap(ndvi_array)

            # Step 9-10: Water stress
            zones, total_stressed_pct = stress_detector.detect(ndvi_array)
            stress_summary = stress_detector.get_summary(zones, total_stressed_pct)

            # Step 11-12: Weather
            weather_data = weather_integrator.fetch_weather(latitude, longitude)
            diagnosis = weather_integrator.get_stress_diagnosis(ndvi_stats, weather_data, lang)

            # Step 13: Build analysis_data
            analysis_data = {
                'farm_name': farm_name.strip(),
                'farmer_name': farmer_name.strip(),
                'state': state,
                'latitude': latitude,
                'longitude': longitude,
                'analysis_date': datetime.datetime.now().strftime('%d %B %Y, %H:%M'),
                'ndvi_stats': ndvi_stats,
                'zones': zones,
                'stress_summary': stress_summary,
                'weather_data': weather_data,
                'diagnosis': diagnosis,
                'ndvi_heatmap_buffer': ndvi_buffer,
            }

            # Step 14-16: Reports
            _, pdf_buffer = report_gen.generate_pdf(analysis_data, lang)
            json_str = report_gen.generate_json(analysis_data)
            csv_str = report_gen.generate_csv(analysis_data)

            # Step 17: Store in session state
            st.session_state['results'] = {
                'ndvi_stats': ndvi_stats,
                'ndvi_fig': ndvi_fig,
                'ndvi_buffer': ndvi_buffer,
                'ndvi_array': ndvi_array,
                'health_map': health_map,
                'zones': zones,
                'stress_summary': stress_summary,
                'weather_data': weather_data,
                'diagnosis': diagnosis,
                'pdf_buffer': pdf_buffer,
                'json_str': json_str,
                'csv_str': csv_str,
                'image_array': image_array,
                'farm_name': farm_name.strip(),
                'analysis_date': analysis_data['analysis_date'],
            }

        st.success(t('analysis_complete', lang))

    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.stop()

# ── RESULTS ───────────────────────────────────────────────────────────────────
if 'results' in st.session_state:
    r = st.session_state['results']
    ndvi_stats = r['ndvi_stats']
    zones = r['zones']
    weather_data = r['weather_data']
    diagnosis = r['diagnosis']

    st.markdown("---")
    st.markdown(f"## {t('results_header', lang)}")

    # ── Section 1: Overall Score ──────────────────────────────────────────────
    overall_status = ndvi_stats['overall_status']
    status_class = {
        'Healthy': 'status-healthy',
        'Moderate Concern': 'status-moderate',
        'Critical': 'status-critical'
    }.get(overall_status, 'status-moderate')

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(t('overall_status', lang), overall_status)
    with col2:
        st.metric(t('mean_ndvi', lang), ndvi_stats['mean_ndvi'])
    with col3:
        st.metric(t('total_stressed', lang), f"{r['stress_summary']['total_stressed_pct']}%")

    # ── Section 2: NDVI Analysis ──────────────────────────────────────────────
    st.markdown(f"### 🌿 {t('ndvi_section', lang)}")
    col_heatmap, col_bar = st.columns([1, 1])

    with col_heatmap:
        st.pyplot(r['ndvi_fig'])

    with col_bar:
        fig_bar, ax_bar = plt.subplots(figsize=(6, 3))
        categories = [t('healthy_label', lang), t('moderate_label', lang), t('severe_label', lang)]
        values = [ndvi_stats['healthy_pct'], ndvi_stats['moderate_pct'], ndvi_stats['severe_pct']]
        colours = ['#2d6a2d', '#f0a500', '#8b0000']
        left = 0
        for val, colour, label in zip(values, colours, categories):
            ax_bar.barh(['Health'], [val], left=left, color=colour, label=label, height=0.5)
            if val > 5:
                ax_bar.text(left + val / 2, 0, f'{val}%', ha='center', va='center',
                            color='white', fontsize=10, fontweight='bold')
            left += val
        ax_bar.set_xlim(0, 100)
        ax_bar.set_xlabel('Percentage (%)')
        ax_bar.set_title('Crop Health Distribution', fontweight='bold')
        ax_bar.legend(loc='upper right', fontsize=8)
        ax_bar.set_yticks([])
        fig_bar.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    col_h, col_m, col_s = st.columns(3)
    with col_h:
        st.metric(f"✅ {t('healthy_label', lang)}", f"{ndvi_stats['healthy_pct']}%")
    with col_m:
        st.metric(f"⚠️ {t('moderate_label', lang)}", f"{ndvi_stats['moderate_pct']}%")
    with col_s:
        st.metric(f"🔴 {t('severe_label', lang)}", f"{ndvi_stats['severe_pct']}%")

    # ── Section 3: Water Stress ───────────────────────────────────────────────
    st.markdown(f"### 💧 {t('stress_section', lang)}")

    if not zones:
        st.success(t('zones_none', lang))
    else:
        import pandas as pd
        zone_rows = []
        for z in zones:
            zone_rows.append({
                t('zones_header', lang): z['id'],
                t('zone_type', lang): z['type'],
                t('zone_severity', lang): z['severity'],
                t('zone_area', lang): z['area_pct']
            })
        df = pd.DataFrame(zone_rows)
        st.dataframe(df, use_container_width=True)

        # Three-panel visualisation
        stress_fig = WaterStressDetector().generate_visualization(
            r['image_array'], r['ndvi_array'], zones
        )
        st.pyplot(stress_fig)
        plt.close(stress_fig)

    # ── Section 4: Weather ────────────────────────────────────────────────────
    st.markdown(f"### 🌦️ {t('weather_section', lang)}")

    if not weather_data.get('data_available', False):
        st.warning(t('weather_unavailable', lang))
    else:
        wc1, wc2, wc3, wc4, wc5 = st.columns(5)
        with wc1:
            st.metric(t('max_temp', lang), f"{weather_data.get('avg_max_temp', 'N/A')} °C")
        with wc2:
            st.metric(t('min_temp', lang), f"{weather_data.get('avg_min_temp', 'N/A')} °C")
        with wc3:
            st.metric(t('humidity', lang), f"{weather_data.get('avg_humidity', 'N/A')} %")
        with wc4:
            st.metric(t('precip_14d', lang), f"{weather_data.get('total_precipitation_14d', 'N/A')} mm")
        with wc5:
            st.metric(t('precip_7d', lang), f"{weather_data.get('recent_precipitation_7d', 'N/A')} mm")

    # ── Section 5: Diagnosis ──────────────────────────────────────────────────
    st.markdown(f"### 🩺 {t('diagnosis_section', lang)}")

    priority = diagnosis.get('priority', 'NONE')
    priority_map = {
        'HIGH': 'priority-high', 'उच्च': 'priority-high',
        'MEDIUM': 'priority-medium', 'मध्यम': 'priority-medium',
        'LOW': 'priority-low', 'निम्न': 'priority-low',
        'NONE': 'priority-none', 'कोई नहीं': 'priority-none'
    }
    p_class = priority_map.get(priority, 'priority-none')

    st.markdown(
        f'<span class="{p_class}">{t("priority_label", lang)}: {priority}</span>',
        unsafe_allow_html=True
    )
    st.markdown(f"**{t('cause_label', lang)}:** {diagnosis.get('cause', '')}")
    st.markdown(
        f'<div class="action-box">🌾 <b>{t("action_label", lang)}:</b><br>{diagnosis.get("action", "")}</div>',
        unsafe_allow_html=True
    )

    # ── Section 6: Downloads ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📥 Download Reports")

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label=t('download_pdf', lang),
            data=r['pdf_buffer'],
            file_name=f"ecovision_{r['farm_name']}_{datetime.date.today()}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    with dl2:
        st.download_button(
            label=t('download_json', lang),
            data=r['json_str'],
            file_name=f"ecovision_{r['farm_name']}_{datetime.date.today()}.json",
            mime="application/json",
            use_container_width=True
        )
    with dl3:
        st.download_button(
            label=t('download_csv', lang),
            data=r['csv_str'],
            file_name=f"ecovision_{r['farm_name']}_{datetime.date.today()}.csv",
            mime="text/csv",
            use_container_width=True
        )

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="eco-footer">
    🌱 EcoVision &nbsp;|&nbsp; BCA Final Year Project &nbsp;|&nbsp;
    Manipal University Jaipur 2026 &nbsp;|&nbsp; Kapil Shastri (2214506485)
</div>
""", unsafe_allow_html=True)
