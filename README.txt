# README: DOKUMENTASI DAN PETUNJUK PROYEK PENELITIAN PROBABILITAS DAN STATISTIKA (INF12107)
# Topik: Analisis Kualitas Jaringan Internet di Provinsi Jawa Barat
# Dataset: Ookla Speedtest Admin 2 Annual (World Bank Data Catalog / Ookla Open Data)

================================================================================
1. INFORMASI PROYEK
================================================================================
- Mata Kuliah        : Probabilitas dan Statistika (INF12107) - Semester V
- Program Studi      : Teknik Informatika
- Subtema            : Wireless Network Quality
- Wilayah Penelitian : 27 Kabupaten/Kota di Provinsi Jawa Barat
- Periode Data       : 2019 - 2026 (Annual Data, 216 Observasi Bersih)
- Sumber Dataset     : Ookla Speedtest Open Data / World Bank Data Catalog
                       File asli: OOKLA_ST_ADM2_A.csv (60.14 MB)

================================================================================
2. PERSYARATAN LINGKUNGAN DAN PUSTAKA (LIBRARIES)
================================================================================
Proyek ini dikembangkan menggunakan Python 3.10+ dengan pustaka standar:
- pandas        : Manipulasi, filtering, pivoting, dan agregasi data tabular
- numpy         : Komputasi numerik, simulasi Monte Carlo, operasi array
- scipy         : Fitting distribusi probabilitas (scipy.stats), uji t, uji normalitas
- scikit-learn  : Pembagian train-test split (80:20), pemodelan regresi linear, metrik R², MAE, RMSE
- matplotlib    : Pustaka dasar visualisasi grafik ilmiah beresolusi tinggi (300 DPI)
- seaborn       : Visualisasi statistik lanjutan (KDE, Boxplot, Scatter, Heatmap)
- streamlit     : Dashboard aplikasi web interaktif untuk demonstrasi logika model

Instalasi pustaka (jika diperlukan):
pip install pandas numpy scipy scikit-learn matplotlib seaborn streamlit

================================================================================
3. STRUKTUR FILE DAN ARSITEKTUR PROYEK
================================================================================
Folder Proyek:
├── OOKLA_ST_ADM2_A.csv                   : Dataset asli dari Ookla (60.14 MB)
├── dataset_jabar_raw.csv                 : Data mentah khusus Jawa Barat (432 baris)
├── dataset_cleaned.csv                   : Dataset hasil preprocessing (216 observasi)
│
├── tahap1_pemeriksaan_dataset.py         : Script verifikasi struktur dataset
├── tahap2_preprocessing.py               : Script pembersihan, pivoting, dan deteksi outlier
├── tahap3_statistik_deskriptif.py        : Script perhitungan mean, median, modus, kuartil, IQR
├── tahap4_visualisasi_data.py            : Script pembuatan 5 grafik EDA visual
├── tahap5_korelasi_pearson.py            : Script uji korelasi Pearson, p-value, 95% CI
├── tahap6_regresi_linear.py              : Script regresi linear & train-test split (80:20)
├── tahap_probabilitas_inferensi.py       : Script fitting distribusi, simulasi Monte Carlo, uji-t
│
├── tabel_statistik_deskriptif.csv        : Output ringkasan statistik deskriptif
├── tabel_hasil_korelasi.csv              : Output hasil uji korelasi Pearson
├── tabel_evaluasi_regresi.csv            : Output evaluasi performa model regresi
├── tabel_estimasi_parameter.csv          : Output estimasi titik dan interval kepercayaan (CI)
├── tabel_pengujian_hipotesis.csv         : Output hasil paired sample t-test
├── tabel_simulasi_probabilitas.csv       : Output probabilitas simulasi Monte Carlo
│
├── model_regresi.pkl                     : File binary model terlatih (Scikit-Learn pickle)
├── model_regresi_parameters.json         : Metadata parameter regresi (intercept, slope, evaluasi)
├── app.py                                : Aplikasi interaktif Streamlit dashboard
├── jalankan_aplikasi.bat                 : Shortcut satu klik menjalankan aplikasi di Windows
│
├── visualisasi/                          : Folder 10 gambar grafik ilmiah (300 DPI)
│   ├── 01_bar_chart_perbandingan_wilayah.png
│   ├── 02_histogram_distribusi.png
│   ├── 03_boxplot_outlier.png
│   ├── 04_scatter_plot_hubungan.png
│   ├── 05_line_chart_tren_tahunan.png
│   ├── 06_heatmap_korelasi_pearson.png
│   ├── 07_model_regresi_train_test.png
│   ├── 08_residual_plot.png
│   ├── 09_fitting_distribusi_probabilitas.png
│   └── 10_simulasi_probabilitas_monte_carlo.png
│
├── analisis_probstat.ipynb               : Jupyter Notebook lengkap yang dapat direproduksi
└── README.txt                            : Petunjuk ini

================================================================================
4. PETUNJUK MENJALANKAN ANALISIS DAN APLIKASI
================================================================================
A. Menjalankan Seluruh Rangkaian Analisis Script Python:
   1. Buka Terminal / Command Prompt pada direktori proyek.
   2. Jalankan script tahap demi tahap:
      python tahap1_pemeriksaan_dataset.py
      python tahap2_preprocessing.py
      python tahap3_statistik_deskriptif.py
      python tahap4_visualisasi_data.py
      python tahap5_korelasi_pearson.py
      python tahap6_regresi_linear.py
      python tahap_probabilitas_inferensi.py

B. Menjalankan Aplikasi Web Interaktif Streamlit:
   - Cukup klik ganda file `jalankan_aplikasi.bat`
   - Atau ketik di terminal:
     streamlit run app.py
   - Buka browser pada alamat: http://localhost:8501

C. Menjalankan Jupyter Notebook:
   - Buka file `analisis_probstat.ipynb` pada Jupyter Notebook, JupyterLab, VS Code,
     atau Google Colaboratory, kemudian pilih "Run All Cells".

================================================================================
5. RINGKASAN TEMUAN UTAMA PENELITIAN
================================================================================
1. Kecepatan download Mobile Broadband di Jawa Barat rata-rata 26.43 Mbps (Median: 24.10 Mbps).
2. Kecepatan download Fixed Broadband rata-rata 31.15 Mbps (Median: 24.95 Mbps).
3. Terdapat korelasi linear positif yang SANGAT KUAT dan SIGNIFIKAN antara kecepatan Mobile
   dan Fixed Broadband (r = 0.8758, R² = 76.70%, p-value = 1.26e-69).
4. Persamaan Regresi Linear Sederhana yang diperoleh:
   Fixed_Speed = -0.9905 + 1.1995 * (Mobile_Speed)
5. Pembagian Data Latih (80%) dan Data Uji (20%) membuktikan model bebas dari overfitting:
   - R² Training : 72.71%
   - R² Testing  : 87.22%
   - MAE Testing : 5.93 Mbps
6. Paired Sample t-Test membuktikan bahwa Fixed Broadband secara signifikan lebih cepat
   sebesar rata-rata 4.72 Mbps dibandingkan Mobile Broadband di Jawa Barat (t = 7.2067, p < 0.001).
