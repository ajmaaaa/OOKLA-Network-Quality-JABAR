"""
Master Test Suite: Pengujian Komprehensif Seluruh Tahap 1-6 & Luaran Proyek
Memastikan 100% bebas error, semua file ter-generate lengkap, dan valid.
"""

import os
import sys
import subprocess
import pandas as pd

def run_test():
    print("=" * 80)
    print("MEMULAI PENGUJIAN OTOMATIS SELURUH TAHAP (1 s.d. 6 + INFERENSI STATISTIK)")
    print("=" * 80)
    
    scripts = [
        ('Tahap 1: Pemeriksaan Dataset', 'tahap1_pemeriksaan_dataset.py'),
        ('Tahap 2: Data Preprocessing', 'tahap2_preprocessing.py'),
        ('Tahap 3: Statistik Deskriptif', 'tahap3_statistik_deskriptif.py'),
        ('Tahap 4: Visualisasi Data (EDA)', 'tahap4_visualisasi_data.py'),
        ('Tahap 5: Korelasi Pearson', 'tahap5_korelasi_pearson.py'),
        ('Tahap 6: Regresi Linear & Train-Test', 'tahap6_regresi_linear.py'),
        ('Analisis Probabilitas & Inferensi', 'tahap_probabilitas_inferensi.py')
    ]
    
    all_success = True
    for title, script in scripts:
        print(f"\n[RUNNING] {title} ({script})...")
        res = subprocess.run([sys.executable, script], capture_output=True, text=True)
        if res.returncode == 0:
            print(f" -> STATUS: [BERHASIL / PASS] (Code 0)")
        else:
            print(f" -> STATUS: [GAGAL / FAIL] (Code {res.returncode})")
            print("STDERR:\n", res.stderr)
            all_success = False
            
    print("\n" + "=" * 80)
    print("MEMERIKSA INTEGRITAS FILE OUTPUT / DELIVERABLES")
    print("=" * 80)
    
    required_files = [
        'dataset_cleaned.csv',
        'dataset_jabar_raw.csv',
        'tabel_statistik_deskriptif.csv',
        'tabel_hasil_korelasi.csv',
        'tabel_evaluasi_regresi.csv',
        'tabel_estimasi_parameter.csv',
        'tabel_pengujian_hipotesis.csv',
        'tabel_simulasi_probabilitas.csv',
        'model_regresi.pkl',
        'model_regresi_parameters.json',
        'analisis_probstat.ipynb',
        'README.txt',
        'app.py',
        'jalankan_aplikasi.bat',
        'visualisasi/01_bar_chart_perbandingan_wilayah.png',
        'visualisasi/02_histogram_distribusi.png',
        'visualisasi/03_boxplot_outlier.png',
        'visualisasi/04_scatter_plot_hubungan.png',
        'visualisasi/05_line_chart_tren_tahunan.png',
        'visualisasi/06_heatmap_korelasi_pearson.png',
        'visualisasi/07_model_regresi_train_test.png',
        'visualisasi/08_residual_plot.png',
        'visualisasi/09_fitting_distribusi_probabilitas.png',
        'visualisasi/10_simulasi_probabilitas_monte_carlo.png'
    ]
    
    for f in required_files:
        if os.path.exists(f) and os.path.getsize(f) > 0:
            size_kb = os.path.getsize(f) / 1024
            print(f"  [OK] {f:<55} ({size_kb:8.1f} KB)")
        else:
            print(f"  [MISSING/EMPTY] {f}")
            all_success = False
            
    # Validasi dataset cleaned
    df_clean = pd.read_csv('dataset_cleaned.csv')
    assert len(df_clean) == 216, f"Expected 216 rows, got {len(df_clean)}"
    assert len(df_clean.columns) == 8, f"Expected 8 cols, got {len(df_clean.columns)}"
    assert df_clean.isnull().sum().sum() == 0, "Null values found in dataset_cleaned.csv"
    print(f"\n  [ASSERT PASSED] dataset_cleaned.csv: 216 baris, 8 kolom, 0 missing value.")
    
    if all_success:
        print("\n" + "=" * 80)
        print("SEMUA TAHAP (1-6 + INFERENSI) DAN SELURUH 24 ARTEFAK TERVERIFIKASI 100% SUKSES!")
        print("TIDAK ADA KESALAHAN SAMA SEKALI. SIAP MELANJUTKAN KE TAHAP 7: LAPORAN PENELITIAN.")
        print("=" * 80)
    else:
        print("\nTerdapat kesalahan pada eksekusi pengujian.")

if __name__ == '__main__':
    run_test()
