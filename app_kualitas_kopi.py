import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Sistem Klasifikasi Tingkat Kualitas Kopi | Decision Tree",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan modern bertema Specialty Coffee
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Hero Header Banner */
    .hero-card {
        background: linear-gradient(135deg, #241309 0%, #4A2C18 55%, #7B4B2A 100%);
        padding: 2rem 2.2rem;
        border-radius: 22px;
        color: #FFFDF9;
        box-shadow: 0 14px 32px rgba(36, 19, 9, 0.16);
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 215, 160, 0.18);
        color: #FFD9A0;
        border: 1px solid rgba(255, 217, 160, 0.35);
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: rgba(255, 248, 238, 0.85);
        margin: 0;
    }

    /* KPI Stat Cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
        border: 1px solid #E8DDD0;
        box-shadow: 0 6px 18px rgba(36, 22, 11, 0.05);
        text-align: left;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #7D634E;
        letter-spacing: 0.5px;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #24160B;
        margin: 0;
    }
    .kpi-hint {
        font-size: 0.78rem;
        color: #8C7662;
        margin-top: 0.2rem;
    }

    /* Result Banner */
    .result-banner-ok {
        background: linear-gradient(135deg, #ECFDF3 0%, #D1FAE5 100%);
        border: 2px solid #10B981;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
        color: #064E3B;
    }
    .result-banner-reject {
        background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
        border: 2px solid #EF4444;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
        color: #7F1D1D;
    }
    .result-grade {
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0.2rem 0;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #EFE5D8;
        padding: 6px;
        border-radius: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 18px;
        font-weight: 700;
        color: #5C4330;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #24160B !important;
        box-shadow: 0 3px 10px rgba(0, 0, 0, 0.08);
    }

    /* Primary Submit Button */
    div.stFormSubmitButton > button {
        background: linear-gradient(135deg, #8B5A2B 0%, #5C3A1B 100%);
        color: #FFFFFF;
        font-weight: 700;
        border-radius: 12px;
        padding: 0.65rem 1.2rem;
        border: none;
        box-shadow: 0 6px 16px rgba(92, 58, 27, 0.25);
        transition: all 0.2s ease;
    }
    div.stFormSubmitButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(92, 58, 27, 0.35);
    }
</style>
""", unsafe_allow_html=True)

MODEL_FILE = "model_decision_tree_kualitas_kopi.joblib"
DATASET_FILE = "dataset_kualitas_biji_kopi.csv"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        import train_model
        train_model.main()
    return joblib.load(MODEL_FILE)


def ekstrak_karakteristik_citra(pil_image):
    img = pil_image.convert("RGB").resize((320, 240))
    arr = np.asarray(img, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = (r + g + b) / 3.0

    dark_ratio = float(np.mean(brightness < 50.0))
    bean_mask = (r >= b) & (brightness >= 50.0) & (brightness <= 195.0)
    bean_ratio = float(np.mean(bean_mask))

    est_ukuran = round(float(np.clip(5.2 + bean_ratio * 5.0, 4.5, 9.2)), 1)
    est_defect = int(np.clip(round(dark_ratio * 55.0), 1, 45))
    est_warna = round(float(np.clip(9.6 - est_defect * 0.16, 2.5, 9.8)), 1)
    est_densitas = round(float(np.clip(0.55 + (est_ukuran - 4.5) * 0.032, 0.50, 0.76)), 2)
    est_kadar_air = round(float(np.clip(11.2 + (est_defect * 0.08), 11.0, 15.8)), 1)
    est_flavor = round(float(np.clip(8.6 - (est_defect * 0.11), 3.5, 9.0)), 1)

    return {
        "ukuran_biji": est_ukuran,
        "kadar_air": est_kadar_air,
        "jumlah_defect": est_defect,
        "skor_flavor": est_flavor,
        "densitas_gr_ml": est_densitas,
        "warna_biji_skor": est_warna,
    }


def simpan_riwayat_sesi(sumber, nama_sampel, data_dict, hasil_grade, keyakinan):
    if "riwayat_uji" not in st.session_state:
        st.session_state["riwayat_uji"] = []
    st.session_state["riwayat_uji"].insert(0, {
        "Waktu": datetime.now().strftime("%H:%M:%S"),
        "Metode": sumber,
        "Nama Sampel": nama_sampel,
        "Ukuran": data_dict["ukuran_biji"],
        "Kadar Air (%)": data_dict["kadar_air"],
        "Defect": data_dict["jumlah_defect"],
        "Flavor": data_dict["skor_flavor"],
        "Hasil Klasifikasi": hasil_grade,
        "Keyakinan": f"{keyakinan:.1f}%"
    })


def tampilkan_hasil_card(pred, conf, sumber_label):
    deskripsi_map = {
        "Grade 1 (Specialty)": "Mutu terbaik kelas ekspor/specialty. Biji seragam, kadar air ideal, dan cacat sangat minimal.",
        "Grade 2 (Premium)": "Mutu tinggi kelas premium. Layak dipasarkan untuk roastery komersial menengah-atas.",
        "Grade 3 (Commercial)": "Mutu standar pasar komersial. Layak konsumsi untuk kebutuhan kopi harian.",
        "Tidak Layak (Reject)": "Tidak memenuhi standar mutu pasar akibat cacat biji tinggi, kadar air berlebih, atau skor rasa rendah."
    }
    ket = deskripsi_map.get(pred, "")

    if "Tidak Layak" in pred:
        st.markdown(f"""
        <div class="result-banner-reject">
            <div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;opacity:0.8;">Hasil Klasifikasi ({sumber_label})</div>
            <div class="result-grade">❌ {pred}</div>
            <div style="font-weight:700;margin-bottom:6px;">Tingkat Keyakinan Decision Tree: {conf:.1f}%</div>
            <div style="font-size:0.92rem;">{ket}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-banner-ok">
            <div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;opacity:0.8;">Hasil Klasifikasi ({sumber_label})</div>
            <div class="result-grade">✅ LAYAK — {pred}</div>
            <div style="font-weight:700;margin-bottom:6px;">Tingkat Keyakinan Decision Tree: {conf:.1f}%</div>
            <div style="font-size:0.92rem;">{ket}</div>
        </div>
        """, unsafe_allow_html=True)


bundle = load_model()
clf = bundle["model"]
feature_cols = bundle["feature_cols"]
accuracy = bundle.get("accuracy", 0.0)
total_latih = len(pd.read_csv(DATASET_FILE)) if os.path.exists(DATASET_FILE) else 210

# Sidebar Informasi & Panduan Standar Mutu
with st.sidebar:
    st.markdown("### ☕ Panel Informasi Sistem")
    st.info(
        "**Algoritma:** Decision Tree (Entropy)

"
        "**Parameter Uji:** Ukuran Biji, Kadar Air, Jumlah Defect, Skor Flavor, Densitas, & Warna Biji."
    )
    st.markdown("#### 📋 Acuan Standar Mutu")
    st.markdown("""
    - **Grade 1 (Specialty):** Defect ≤ 5, Kadar Air ≤ 12%, Flavor ≥ 8.0
    - **Grade 2 (Premium):** Defect 6–15, Kadar Air ≤ 13%, Flavor 6.5–7.9
    - **Grade 3 (Commercial):** Defect 16–29, Kadar Air ≤ 14.3%
    - **Tidak Layak (Reject):** Defect ≥ 30 atau Kadar Air > 14.5%
    """)
    if st.button("🔄 Latih Ulang Model Decision Tree", use_container_width=True):
        import train_model
        train_model.main()
        st.cache_resource.clear()
        st.success("Model berhasil dilatih ulang!")

# Hero Banner Utama
st.markdown("""
<div class="hero-card">
    <div class="hero-badge">MACHINE LEARNING • DECISION TREE CLASSIFIER</div>
    <h1 class="hero-title">Sistem Klasifikasi Tingkat Kualitas Kopi Berdasarkan Karakteristik Biji</h1>
    <p class="hero-sub">Analisis kelayakan dan mutu biji kopi secara real-time melalui pemindaian kamera, pengujian parameter laboratorium, maupun batch CSV.</p>
</div>
""", unsafe_allow_html=True)

# 4 Kartu Statistik KPI
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Akurasi Model</div>
        <div class="kpi-value">{accuracy * 100:.2f}%</div>
        <div class="kpi-hint">Evaluasi Decision Tree</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Dataset Latih</div>
        <div class="kpi-value">{total_latih} Sampel</div>
        <div class="kpi-hint">Arabika & Robusta</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label">Atribut Biji</div>
        <div class="kpi-value">6 Fitur</div>
        <div class="kpi-hint">Fisik & Cita Rasa</div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label">Kelas Mutu</div>
        <div class="kpi-value">4 Grade</div>
        <div class="kpi-hint">Specialty s/d Reject</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Navigasi Tab Utama
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📷 Scan Kamera Biji Kopi",
    "🔬 Input Manual Parameter",
    "📂 Klasifikasi Batch CSV",
    "📊 Pohon Keputusan & Evaluasi",
    "🗂️ Riwayat Pengujian"
])

with tab1:
    st.markdown("#### Pemindaian Kamera Langsung atau Upload Foto Sampel")
    st.caption("Ambil foto biji kopi menggunakan kamera atau unggah gambar untuk ekstraksi karakteristik visual otomatis.")

    mode_gambar = st.radio(
        "Pilih Sumber Gambar:",
        ["Kamera Langsung (Webcam)", "Upload File Foto (JPG/PNG)"],
        horizontal=True
    )

    gambar_input = None
    if mode_gambar == "Kamera Langsung (Webcam)":
        gambar_input = st.camera_input("Arahkan kamera ke sampel biji kopi lalu klik 'Take Photo'")
    else:
        gambar_input = st.file_uploader("Unggah foto biji kopi", type=["jpg", "jpeg", "png"])

    if gambar_input is not None:
        pil_img = Image.open(gambar_input)
        ekstraksi = ekstrak_karakteristik_citra(pil_img)

        col_img, col_form = st.columns([1, 1.35], gap="large")
        with col_img:
            st.image(pil_img, caption="Citra Sampel Biji Kopi", use_container_width=True)
            st.success("Ekstraksi fitur citra selesai! Sesuaikan nilai parameter di samping jika diperlukan.")

        with col_form:
            with st.form("form_kamera_kopi"):
                nama_cam = st.text_input("Nama / Kode Sampel", value="Sampel Kamera 01")
                c1, c2 = st.columns(2)
                ukuran_cam = c1.number_input("Ukuran Biji (1 - 10)", 1.0, 10.0, ekstraksi["ukuran_biji"], 0.1)
                kadar_air_cam = c2.number_input("Kadar Air (%)", 5.0, 25.0, ekstraksi["kadar_air"], 0.1)

                c3, c4 = st.columns(2)
                defect_cam = c3.number_input("Jumlah Defect / Cacat", 0, 100, ekstraksi["jumlah_defect"], 1)
                flavor_cam = c4.number_input("Skor Cita Rasa / Cupping (1 - 10)", 1.0, 10.0, ekstraksi["skor_flavor"], 0.1)

                c5, c6 = st.columns(2)
                densitas_cam = c5.number_input("Densitas Biji (gr/ml)", 0.30, 1.00, ekstraksi["densitas_gr_ml"], 0.01)
                warna_cam = c6.number_input("Skor Warna Biji (1 - 10)", 1.0, 10.0, ekstraksi["warna_biji_skor"], 0.1)

                btn_cam = st.form_submit_button("☕ Klasifikasikan Hasil Scan Kamera", use_container_width=True)

            if btn_cam:
                sample_dict = {
                    "ukuran_biji": ukuran_cam,
                    "kadar_air": kadar_air_cam,
                    "jumlah_defect": defect_cam,
                    "skor_flavor": flavor_cam,
                    "densitas_gr_ml": densitas_cam,
                    "warna_biji_skor": warna_cam
                }
                df_cam = pd.DataFrame([sample_dict])
                pred_cam = clf.predict(df_cam[feature_cols])[0]
                conf_cam = max(clf.predict_proba(df_cam[feature_cols])[0]) * 100
                simpan_riwayat_sesi("Kamera", nama_cam, sample_dict, pred_cam, conf_cam)
                tampilkan_hasil_card(pred_cam, conf_cam, f"Scan Kamera • {nama_cam}")

with tab2:
    st.markdown("#### Pengujian Parameter Karakteristik Biji Kopi")
    st.caption("Masukkan hasil pengukuran fisik dan uji cita rasa (cupping) untuk menentukan tingkat kualitas biji kopi.")

    with st.form("form_klasifikasi_kopi"):
        nama_manual = st.text_input("Nama / Kode Sampel Kopi", value="Arabika Gayo Lot-01")
        col1, col2, col3 = st.columns(3)
        ukuran_biji = col1.number_input("Ukuran Biji (Screen Size 1 - 10)", 1.0, 10.0, 8.2, 0.1)
        kadar_air = col2.number_input("Kadar Air (%)", 5.0, 25.0, 11.5, 0.1)
        jumlah_defect = col3.number_input("Jumlah Defect / Cacat Biji", 0, 100, 3, 1)

        col4, col5, col6 = st.columns(3)
        skor_flavor = col4.number_input("Skor Cita Rasa / Cupping (1 - 10)", 1.0, 10.0, 8.4, 0.1)
        densitas = col5.number_input("Densitas Biji (gr/ml)", 0.30, 1.00, 0.67, 0.01)
        warna_skor = col6.number_input("Skor Keseragaman Warna Biji (1 - 10)", 1.0, 10.0, 9.3, 0.1)

        submitted = st.form_submit_button("☕ Klasifikasikan Kualitas Kopi", use_container_width=True)

    if submitted:
        sample_dict = {
            "ukuran_biji": ukuran_biji,
            "kadar_air": kadar_air,
            "jumlah_defect": jumlah_defect,
            "skor_flavor": skor_flavor,
            "densitas_gr_ml": densitas,
            "warna_biji_skor": warna_skor
        }
        input_df = pd.DataFrame([sample_dict])
        pred = clf.predict(input_df[feature_cols])[0]
        conf = max(clf.predict_proba(input_df[feature_cols])[0]) * 100
        simpan_riwayat_sesi("Input Manual", nama_manual, sample_dict, pred, conf)
        tampilkan_hasil_card(pred, conf, nama_manual)

with tab3:
    st.markdown("#### Klasifikasi Banyak Sampel Sekaligus (Batch CSV)")
    st.caption("Unggah file CSV seperti `uji_30_sampel_kopi.csv` untuk memprediksi seluruh sampel secara otomatis.")

    uploaded_file = st.file_uploader("Pilih file CSV sampel biji kopi", type=["csv"])
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        if set(feature_cols).issubset(df_batch.columns):
            df_batch["hasil_klasifikasi_kualitas"] = clf.predict(df_batch[feature_cols])

            st.success(f"Berhasil mengklasifikasikan **{len(df_batch)}** sampel biji kopi!")
            st.dataframe(df_batch, use_container_width=True)

            csv_out = df_batch.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Hasil Klasifikasi (.CSV)",
                data=csv_out,
                file_name="hasil_klasifikasi_kualitas_kopi.csv",
                mime="text/csv"
            )
        else:
            st.error(f"Kolom CSV tidak lengkap. Pastikan memuat kolom: {', '.join(feature_cols)}")

with tab4:
    st.markdown("#### Visualisasi Algoritma Decision Tree & Evaluasi Model")
    c_left, c_right = st.columns(2, gap="large")
    if os.path.exists("confusion_matrix.png"):
        c_left.image("confusion_matrix.png", caption="Confusion Matrix Pengujian Model", use_container_width=True)
    if os.path.exists("feature_importance.png"):
        c_right.image("feature_importance.png", caption="Tingkat Kepentingan Fitur (Feature Importance)", use_container_width=True)

    st.divider()
    if os.path.exists("pohon_keputusan_kualitas_kopi.png"):
        st.image("pohon_keputusan_kualitas_kopi.png", caption="Diagram Struktur Pohon Keputusan (Decision Tree)", use_container_width=True)

with tab5:
    st.markdown("#### Riwayat Pengujian Sesi Ini")
    riwayat = st.session_state.get("riwayat_uji", [])
    if riwayat:
        df_riwayat = pd.DataFrame(riwayat)
        st.dataframe(df_riwayat, use_container_width=True)
        col_dl, col_clr = st.columns([1, 1])
        with col_dl:
            st.download_button(
                "📥 Export Riwayat ke CSV",
                data=df_riwayat.to_csv(index=False).encode("utf-8"),
                file_name="riwayat_uji_kualitas_kopi.csv",
                mime="text/csv"
            )
        with col_clr:
            if st.button("🗑️ Hapus Semua Riwayat"):
                st.session_state["riwayat_uji"] = []
                st.rerun()
    else:
        st.info("Belum ada pengujian pada sesi ini. Silakan lakukan klasifikasi melalui tab **Scan Kamera** atau **Input Manual**.")
