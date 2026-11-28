"""
Aplikasi Interaktif: Sistem Prediksi dan Simulasi Kualitas Jaringan Internet
Mata Kuliah: Probabilitas dan Statistika (INF12107) - Teknik Informatika
Studi Kasus: 27 Kabupaten/Kota di Provinsi Jawa Barat (Dataset Ookla Speedtest)
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Prediksi Kualitas Jaringan Internet Jabar",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'dataset_cleaned.csv')
MODEL_PKL_PATH = os.path.join(BASE_DIR, 'model_regresi.pkl')
PARAM_JSON_PATH = os.path.join(BASE_DIR, 'model_regresi_parameters.json')
VIS_DIR = os.path.join(BASE_DIR, 'visualisasi')

# 1. Memuat Data dan Parameter Model
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

@st.cache_data
def load_model_params():
    if os.path.exists(PARAM_JSON_PATH):
        with open(PARAM_JSON_PATH, 'r') as f:
            return json.load(f)
    return None

df = load_data()
params = load_model_params()

if os.path.exists(MODEL_PKL_PATH):
    with open(MODEL_PKL_PATH, 'rb') as f:
        model = pickle.load(f)
else:
    model = None

# Header Aplikasi
st.title("📶 Dashboard Analisis & Prediksi Kualitas Jaringan Internet")
st.subheader("Provinsi Jawa Barat (Studi Kasus: 27 Kabupaten/Kota)")
st.markdown("""
**Mata Kuliah**: Probabilitas dan Statistika (INF12107) • **Program Studi**: Teknik Informatika  
Aplikasi ini mendemonstrasikan hasil pengolahan data, pengujian hipotesis korelasi, pemodelan **Regresi Linear Sederhana**, serta pengujian performa **Data Training (80%) vs Testing (20%)**.
""")
st.divider()

# Sidebar Navigasi
st.sidebar.image("https://img.icons8.com/color/96/000000/speed.png", width=80)
st.sidebar.title("Navigasi Menu")
menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "🚀 1. Kalkulator & Prediksi Interaktif",
        "🧠 2. Logika Training & Testing (Model)",
        "📊 3. Statistik Deskriptif & Korelasi",
        "🎲 4. Simulasi Probabilitas & Uji Hipotesis",
        "🖼️ 5. Galeri Visualisasi (EDA & Simulasi)"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(r"""
**Spesifikasi Model:**
- **Variabel X**: Kecepatan Download Mobile (Mbps)
- **Variabel Y**: Kecepatan Download Fixed (Mbps)
- **Persamaan**: $Y = -0.9905 + 1.1995 \cdot X$
- **Akurasi Uji ($R^2$)**: **87.22%**
- **Margin Error (MAE)**: **± 5.93 Mbps**
""")

# ==============================================================================
# MENU 1: KALKULATOR & PREDIKSI INTERAKTIF
# ==============================================================================
if menu == "🚀 1. Kalkulator & Prediksi Interaktif":
    st.header("🎯 Kalkulator Prediksi Kecepatan Fixed Broadband")
    st.write("Gunakan menu ini untuk mensimulasikan logika model regresi linear dalam memprediksi kecepatan *Fixed Broadband* berdasarkan kecepatan *Mobile Broadband*.")
    
    col_input, col_result = st.columns([1, 1.2], gap="large")
    
    with col_input:
        st.subheader("1. Masukkan Parameter Input")
        mode_input = st.radio(
            "Pilih Mode Pengujian:",
            ["Pilih Berdasarkan Data Riil Kabupaten/Kota", "Input Kecepatan Kustom Bebas"]
        )
        
        if mode_input == "Pilih Berdasarkan Data Riil Kabupaten/Kota" and df is not None:
            kab_pilihan = st.selectbox("Pilih Kabupaten/Kota di Jawa Barat:", sorted(df['kabupaten_kota'].unique()))
            df_kab = df[df['kabupaten_kota'] == kab_pilihan].sort_values('tahun')
            tahun_pilihan = st.selectbox("Pilih Tahun Pengamatan:", sorted(df_kab['tahun'].unique(), reverse=True))
            
            row_selected = df_kab[df_kab['tahun'] == tahun_pilihan].iloc[0]
            input_speed = float(row_selected['kecepatan_mobile_mean'])
            actual_fixed = float(row_selected['kecepatan_fixed_mean'])
            st.metric(label=f"Kecepatan Mobile Aktual ({kab_pilihan} - {tahun_pilihan})", value=f"{input_speed:.2f} Mbps")
            st.metric(label="Kecepatan Fixed Riil di Lapangan", value=f"{actual_fixed:.2f} Mbps")
        else:
            actual_fixed = None
            input_speed = st.slider(
                "Tentukan Kecepatan Mobile Broadband (Mbps):",
                min_value=5.0,
                max_value=100.0,
                value=25.0,
                step=0.5
            )
            st.caption(f"Input saat ini: **{input_speed} Mbps**")

    with col_result:
        st.subheader("2. Hasil Perhitungan Logika Model")
        
        # Rumus: Y = a + b * X
        a = params['intercept_a'] if params else -0.9905
        b = params['slope_b'] if params else 1.1995
        pred_fixed = a + b * input_speed
        
        # Status Kecepatan
        if pred_fixed < 20:
            kategori = "Cukup / Standar Rendah"
            warna = "orange"
        elif pred_fixed < 40:
            kategori = "Sedang / Memadai"
            warna = "blue"
        elif pred_fixed < 70:
            kategori = "Cepat (High Speed)"
            warna = "green"
        else:
            kategori = "Sangat Cepat (Ultra High Speed)"
            warna = "purple"
            
        st.markdown(f"""
        <div style="background-color: #f8f9fa; border-left: 6px solid #28a745; padding: 20px; border-radius: 8px;">
            <h4 style="margin:0; color: #495057;">Hasil Prediksi Kecepatan Fixed Broadband:</h4>
            <h1 style="margin: 10px 0; color: #28a745; font-size: 42px;">{pred_fixed:.2f} <span style="font-size:22px;">Mbps</span></h1>
            <p style="margin:0; font-size: 16px;">Kategori: <strong style="color: {warna};">{kategori}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### Rincian Logika Perhitungan Matematis:")
        st.latex(rf"\hat{{Y}} = a + b \cdot X")
        st.latex(rf"\hat{{Y}} = ({a:.4f}) + ({b:.4f}) \times ({input_speed:.2f}) = \mathbf{{{pred_fixed:.2f}\text{{ Mbps}}}}")
        
        st.write(f"Rentang Toleransi Error Pengujian (MAE): **± {params['mae_test']:.2f} Mbps**")
        st.write(f"Interval Estimasi Wajar: **{max(0, pred_fixed - params['mae_test']):.2f} Mbps** s.d. **{pred_fixed + params['mae_test']:.2f} Mbps**")
        
        if actual_fixed is not None:
            selisih = abs(pred_fixed - actual_fixed)
            st.divider()
            col_a, col_b = st.columns(2)
            col_a.metric("Nilai Riil Lapangan", f"{actual_fixed:.2f} Mbps")
            col_b.metric("Selisih Galat (Error)", f"{selisih:.2f} Mbps", delta=f"{actual_fixed - pred_fixed:.2f}", delta_color="inverse")
            akurasi_kasus = max(0, 100 - (selisih / actual_fixed * 100))
            st.success(f"Akurasi tebakan pada wilayah ini: **{akurasi_kasus:.1f}%**")

# ==============================================================================
# MENU 2: LOGIKA TRAINING & TESTING (MODEL EVALUATION)
# ==============================================================================
elif menu == "🧠 2. Logika Training & Testing (Model)":
    st.header("🧠 Pembagian Data Training & Testing (Train-Test Split)")
    st.write("""
    Dataset 216 observasi dibagi menjadi **80% Data Latih (Training)** dan **20% Data Uji (Testing)** 
    menggunakan `train_test_split(..., test_size=0.20, random_state=42)` untuk melatih model dan menguji kemampuannya pada data independen.
    """)
    
    # Metrik Card
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sampel (Jawa Barat)", f"{params['n_train'] + params['n_test']} Data", "100%")
    m2.metric("Data Training (80%)", f"{params['n_train']} Data", "Untuk Melatih Model")
    m3.metric("Data Testing (20%)", f"{params['n_test']} Data", "Uji Independen")
    m4.metric("R² Data Testing", f"{params['r2_test']*100:.2f}%", "+ Sangat Akurat")
    
    st.divider()
    
    col_kiri, col_kanan = st.columns([1, 1], gap="large")
    
    with col_kiri:
        st.subheader("Tabel Evaluasi Model (Performa Komparatif)")
        eval_table = pd.DataFrame([
            {
                "Komponen Uji": "R-Squared (R²)",
                "Data Training (80%)": f"{params['r2_train']:.4f} ({params['r2_train']*100:.2f}%)",
                "Data Testing (20%)": f"{params['r2_test']:.4f} ({params['r2_test']*100:.2f}%)",
                "Keterangan": "Kemampuan menjelaskan variansi"
            },
            {
                "Komponen Uji": "MAE (Mean Absolute Error)",
                "Data Training (80%)": "6.62 Mbps",
                "Data Testing (20%)": f"{params['mae_test']:.2f} Mbps",
                "Keterangan": "Rata-rata selisih galat absolut"
            },
            {
                "Komponen Uji": "RMSE (Root Mean Sq Error)",
                "Data Training (80%)": "9.46 Mbps",
                "Data Testing (20%)": f"{params['rmse_test']:.2f} Mbps",
                "Keterangan": "Sensitivitas terhadap galat kuadrat"
            }
        ])
        st.table(eval_table)
        
        st.markdown("""
        **Evaluasi Kinerja dan Stabilitas Model:**
        - **Bebas Overfitting**: Nilai $R^2$ pada data testing (**87.22%**) tidak anjlok dibandingkan data training (**72.71%**).
        - **Generalisasi Model Terbukti**: Rata-rata margin kesalahan tebakan (MAE) pada data pengujian baru hanya **5.93 Mbps**, membuktikan logika model regresi ini sangat handal dan stabil.
        """)
        
    with col_kanan:
        st.subheader("Visualisasi Garis Regresi: Training vs Testing")
        img_reg_path = os.path.join(VIS_DIR, '07_model_regresi_train_test.png')
        if os.path.exists(img_reg_path):
            st.image(img_reg_path, caption="Grafik Sebaran Data Training (Biru), Data Testing (Oranye), dan Garis Regresi Model (Merah)")

# ==============================================================================
# MENU 3: STATISTIK DESKRIPTIF & KORELASI
# ==============================================================================
elif menu == "📊 3. Statistik Deskriptif & Korelasi":
    st.header("📊 Hasil Analisis Statistik Deskriptif & Korelasi Pearson")
    
    tab_stat, tab_corr = st.tabs(["📋 Statistik Deskriptif Lengkap", "🔗 Korelasi Pearson"])
    
    with tab_stat:
        st.subheader("Ringkasan Statistik Deskriptif (216 Observasi Jawa Barat)")
        desc_path = os.path.join(BASE_DIR, 'tabel_statistik_deskriptif.csv')
        if os.path.exists(desc_path):
            df_desc = pd.read_csv(desc_path)
            st.dataframe(df_desc, use_container_width=True)
            
        st.markdown("""
        **Poin Kunci Statistik Deskriptif:**
        1. **Kecepatan Fixed Broadband Rata-rata ($31.15\\text{ Mbps}$)** lebih tinggi daripada **Mobile ($26.43\\text{ Mbps}$)**.
        2. **Disparitas Jaringan Kabel Jauh Lebih Lebar**: Standar deviasi Fixed Broadband ($18.92\\text{ Mbps}$) lebih besar daripada Mobile ($13.55\\text{ Mbps}$), menunjukkan kesenjangan infrastruktur serat optik antarkota sangat tinggi.
        3. **Kemiringan Distribusi (Right-Skewed)**: Skewness positif ($+0.78$ mobile, $+1.42$ fixed) menunjukkan bahwa sebagian besar kabupaten/kota berada pada kecepatan menengah ke bawah, dan ditarik ke kanan oleh kota-kota metropolitan berkecepatan tinggi.
        """)
        
    with tab_corr:
        st.subheader("Hasil Uji Korelasi Pearson (Uji Hipotesis)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Koefisien Korelasi (r)", "+ 0.8758", "Sangat Kuat & Positif")
        c2.metric("Koefisien Determinasi (R²)", "76.70%", "Varians Terjelaskan")
        c3.metric("Nilai Signifikansi (p-value)", "1.26e-69", "p < 0.001 (Signifikan)")
        
        st.markdown("""
        **Keputusan Uji Statistik (Tingkat Signifikansi $\\alpha = 0.05$):**
        - Karena $p\\text{-value} < 0.001 < 0.05$ dan $t_{\\text{hitung}} = 26.54 > t_{\\text{tabel}} = 1.97$, maka **Tolak $H_0$**.
        - **Kesimpulan**: Terdapat hubungan linear positif yang **sangat kuat dan signifikan** antara kecepatan internet mobile dan fixed broadband di Provinsi Jawa Barat.
        """)
        
        heatmap_path = os.path.join(VIS_DIR, '06_heatmap_korelasi_pearson.png')
        if os.path.exists(heatmap_path):
            st.image(heatmap_path, width=700, caption="Matriks Heatmap Korelasi Pearson Seluruh Variabel")

# ==============================================================================
# MENU 4: SIMULASI PROBABILITAS & UJI HIPOTESIS
# ==============================================================================
elif menu == "🎲 4. Simulasi Probabilitas & Uji Hipotesis":
    st.header("🎲 Karakteristik Probabilitas, Simulasi Monte Carlo & Uji Hipotesis")
    st.write("""
    Bagian ini menyajikan analisis karakteristik distribusi probabilitas, estimasi selang kepercayaan (*confidence interval*) 
    parameter populasi, simulasi numerik Monte Carlo, serta pengujian hipotesis komparatif antara mobile broadband dan fixed broadband.
    """)
    
    tab_est, tab_hip, tab_sim = st.tabs(["📐 Estimasi Parameter & CI", "🧪 Uji Hipotesis Inferensial", "🎰 Simulasi Monte Carlo (NumPy)"])
    
    with tab_est:
        st.subheader("1. Estimasi Parameter Populasi & Interval Kepercayaan")
        est_file = os.path.join(BASE_DIR, 'tabel_estimasi_parameter.csv')
        if os.path.exists(est_file):
            df_est = pd.read_csv(est_file)
            st.dataframe(df_est, use_container_width=True)
            
        st.markdown("""
        **Interpretasi Estimasi Parameter:**
        - **Mobile Broadband**: Rata-rata populasi diestimasi sebesar **26.43 Mbps** dengan margin standar error **0.922 Mbps**. Kami yakin 95% bahwa rata-rata kecepatan mobile sebenarnya di Jawa Barat berada pada rentang **[24.61, 28.25] Mbps**.
        - **Fixed Broadband**: Rata-rata populasi diestimasi sebesar **31.15 Mbps** dengan standar error **1.287 Mbps**. Dengan tingkat kepercayaan 95%, rata-rata fixed broadband berada pada rentang **[28.61, 33.69] Mbps**.
        """)
        
    with tab_hip:
        st.subheader("2. Pengujian Hipotesis Komparatif (Paired Sample t-Test)")
        st.markdown(r"""
        **Rumusan Hipotesis:**
        - $H_0: \mu_{\text{fixed}} - \mu_{\text{mobile}} = 0$ (Tidak terdapat perbedaan rata-rata kecepatan antara Fixed dan Mobile broadband)
        - $H_1: \mu_{\text{fixed}} - \mu_{\text{mobile}} > 0$ (Kecepatan Fixed Broadband secara signifikan lebih tinggi dibanding Mobile Broadband)
        """)
        
        hip_file = os.path.join(BASE_DIR, 'tabel_pengujian_hipotesis.csv')
        if os.path.exists(hip_file):
            df_hip = pd.read_csv(hip_file)
            st.dataframe(df_hip, use_container_width=True)
            
        c_t1, c_t2, c_t3 = st.columns(3)
        c_t1.metric("Nilai t-hitung", "7.2067", "df = 215")
        c_t2.metric("p-value", "4.79e-12", "p < 0.001 (Signifikan)")
        c_t3.metric("Effect Size (Cohen's d)", "0.4904", "Medium Effect")
        
        st.success(r"""
        **Keputusan Uji ($\alpha = 0.05$): Tolak $H_0$**.  
        Terdapat bukti empiris yang sangat kuat bahwa kecepatan Fixed Broadband secara signifikan lebih tinggi sebesar rata-rata **4.72 Mbps** dibandingkan Mobile Broadband di Jawa Barat.
        """)

    with tab_sim:
        st.subheader("3. Simulasi Probabilitas Monte Carlo (10.000 Iterasi)")
        st.write("Simulasi menggunakan pembangkitan bilangan acak NumPy berdasarkan parameter distribusi empiris data Jawa Barat.")
        
        sim_file = os.path.join(BASE_DIR, 'tabel_simulasi_probabilitas.csv')
        if os.path.exists(sim_file):
            df_sim = pd.read_csv(sim_file)
            st.dataframe(df_sim, use_container_width=True)
            
        threshold_user = st.slider("Coba Simulasi Ambang Batas Kecepatan (Mbps):", min_value=10, max_value=80, value=30, step=5)
        if df is not None:
            p_mob_emp = (df['kecepatan_mobile_mean'] >= threshold_user).mean() * 100
            p_fix_emp = (df['kecepatan_fixed_mean'] >= threshold_user).mean() * 100
            
            col_s1, col_s2 = st.columns(2)
            col_s1.metric(f"Peluang Mobile >= {threshold_user} Mbps", f"{p_mob_emp:.2f}%")
            col_s2.metric(f"Peluang Fixed >= {threshold_user} Mbps", f"{p_fix_emp:.2f}%")

# ==============================================================================
# MENU 5: GALERI VISUALISASI (EDA & SIMULASI)
# ==============================================================================
elif menu == "🖼️ 5. Galeri Visualisasi (EDA & Simulasi)":
    st.header("🖼️ Galeri Visualisasi Lengkap (EDA, Model & Simulasi)")
    st.write("Visualisasi resolusi tinggi (300 DPI) mencakup seluruh tahapan analisis dari eksplorasi, model regresi, hingga simulasi probabilitas.")
    
    pilihan_grafik = st.selectbox(
        "Pilih Visualisasi yang Ingin Ditampilkan:",
        [
            "1. Bar Chart Perbandingan Rata-rata 27 Kabupaten/Kota",
            "2. Histogram & Kurva Distribusi (KDE)",
            "3. Boxplot Sebaran & Deteksi Outlier",
            "4. Scatter Plot Hubungan Mobile vs Fixed",
            "5. Line Chart Tren Pertumbuhan Tahunan (2019 - 2026)",
            "6. Heatmap Matriks Korelasi Pearson",
            "7. Model Regresi Linear (Train vs Test)",
            "8. Residual Plot (Analisis Galat Sisaan)",
            "9. Fitting Distribusi Probabilitas (Normal vs Lognormal)",
            "10. Simulasi Probabilitas Monte Carlo (CDF)"
        ]
    )
    
    file_map = {
        "1. Bar Chart Perbandingan Rata-rata 27 Kabupaten/Kota": ("01_bar_chart_perbandingan_wilayah.png", "Menampilkan ranking kecepatan 27 kabupaten/kota di Jawa Barat. Kota Depok, Bogor, Bekasi, dan Bandung menempati posisi teratas."),
        "2. Histogram & Kurva Distribusi (KDE)": ("02_histogram_distribusi.png", "Menunjukkan bentuk distribusi data yang condong ke kanan (right-skewed) dengan ekor memanjang ke kecepatan tinggi."),
        "3. Boxplot Sebaran & Deteksi Outlier": ("03_boxplot_outlier.png", "Menampilkan kuartil data serta titik outlier merah di kota megapolitan pada tahun 2025-2026."),
        "4. Scatter Plot Hubungan Mobile vs Fixed": ("04_scatter_plot_hubungan.png", "Diagram pencar yang membuktikan adanya formasi linear positif yang kuat antara kedua variabel."),
        "5. Line Chart Tren Pertumbuhan Tahunan (2019 - 2026)": ("05_line_chart_tren_tahunan.png", "Lonjakan pertumbuhan kecepatan download lebih dari 4 kali lipat dari tahun 2019 hingga 2026."),
        "6. Heatmap Matriks Korelasi Pearson": ("06_heatmap_korelasi_pearson.png", "Matriks korelasi Pearson menunjukkan korelasi sangat kuat r = 0.876 antara mobile dan fixed broadband."),
        "7. Model Regresi Linear (Train vs Test)": ("07_model_regresi_train_test.png", "Garis regresi linear Y = -0.9905 + 1.1995X dilatih pada data training 80% dan diuji pada data testing 20% (R² test = 87.22%)."),
        "8. Residual Plot (Analisis Galat Sisaan)": ("08_residual_plot.png", "Menunjukkan sebaran galat (residuals) yang menyebar secara acak di sekitar garis nol (memenuhi asumsi homoskedastisitas)."),
        "9. Fitting Distribusi Probabilitas (Normal vs Lognormal)": ("09_fitting_distribusi_probabilitas.png", "Pencocokan distribusi empiris dengan kurva teoretis Normal dan Lognormal. Distribusi Lognormal terbukti lebih cocok untuk data kecepatan internet."),
        "10. Simulasi Probabilitas Monte Carlo (CDF)": ("10_simulasi_probabilitas_monte_carlo.png", "Fungsi distribusi kumulatif (CDF) dari 10.000 iterasi simulasi Monte Carlo untuk memprediksi probabilitas tercapainya target kecepatan internet di Jawa Barat.")
    }
    
    fname, caption = file_map[pilihan_grafik]
    fpath = os.path.join(VIS_DIR, fname)
    if os.path.exists(fpath):
        st.image(fpath, caption=caption, use_container_width=True)
    else:
        st.warning(f"File {fname} belum ditemukan.")

st.divider()
st.caption("Project Probabilitas dan Statistika (INF12107) • Teknik Informatika • Dibuat menggunakan Python & Streamlit")
