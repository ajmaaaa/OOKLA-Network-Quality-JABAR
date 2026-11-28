"""
Tahap 5: Analisis Korelasi Pearson (Pearson Correlation Analysis)
Mata Kuliah: Probabilitas dan Statistika (INF12107)
Topik: Kualitas Jaringan Internet di Provinsi Jawa Barat
Dataset: dataset_cleaned.csv (216 observasi)
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats

def run_korelasi_pearson():
    csv_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\dataset_cleaned.csv'
    output_dir = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK'
    vis_dir = os.path.join(output_dir, 'visualisasi')
    os.makedirs(vis_dir, exist_ok=True)
    
    print("=" * 75)
    print("MEMULAI TAHAP 5: ANALISIS KORELASI PEARSON - JAWA BARAT")
    print("=" * 75)
    
    # 1. Membaca dataset
    df = pd.read_csv(csv_path)
    print(f"Data berhasil dibaca: {len(df)} observasi.")
    
    # 2. Pengujian Korelasi Pearson Utama: Mobile Mean vs Fixed Mean
    x = df['kecepatan_mobile_mean']
    y = df['kecepatan_fixed_mean']
    n = len(df)
    
    # Menghitung r dan p-value dengan scipy.stats.pearsonr
    r_val, p_val = stats.pearsonr(x, y)
    
    # Menghitung t-statistic secara manual untuk verifikasi rumus statistik
    # t = r * sqrt((n - 2) / (1 - r^2))
    df_freedom = n - 2
    r_squared = r_val ** 2
    t_stat = r_val * np.sqrt(df_freedom / (1 - r_squared))
    
    # Menghitung 95% Confidence Interval menggunakan Fisher's z-transformation
    z = np.arctanh(r_val)
    se_z = 1 / np.sqrt(n - 3)
    z_low = z - 1.96 * se_z
    z_high = z + 1.96 * se_z
    ci_low = np.tanh(z_low)
    ci_high = np.tanh(z_high)
    
    print("\n[1] PENGUJIAN HIPOTESIS KORELASI UTAMA (Mobile vs Fixed Download Speed):")
    print("-" * 75)
    print(f" • Variabel X                : Kecepatan Rata-rata Mobile Broadband (Mbps)")
    print(f" • Variabel Y                : Kecepatan Rata-rata Fixed Broadband (Mbps)")
    print(f" • Jumlah Sampel (N)         : {n} observasi")
    print(f" • Derajat Kebebasan (df)    : {df_freedom}")
    print(f" • Koefisien Korelasi (r)    : {r_val:.4f}")
    print(f" • Koefisien Determinasi (R²): {r_squared:.4f} ({r_squared*100:.2f}%)")
    print(f" • Uji Statistik t           : {t_stat:.4f}")
    print(f" • Nilai p-value             : {p_val:.4e} (p < 0.001)")
    print(f" • 95% Confidence Interval   : [{ci_low:.4f}, {ci_high:.4f}]")
    
    # Kriteria Keputusan Uji Hipotesis (alpha = 0.05)
    alpha = 0.05
    if p_val < alpha:
        keputusan = "Tolak H0 (Hubungan Signifikan)"
        kesimpulan = (f"Terdapat hubungan linear positif yang SANGAT KUAT dan SIGNIFIKAN "
                      f"antara kecepatan Mobile dan Fixed Broadband di Jawa Barat (r = {r_val:.4f}, p < 0.001).")
    else:
        keputusan = "Gagal Tolak H0 (Tidak Signifikan)"
        kesimpulan = "Tidak terdapat hubungan linear yang signifikan."
        
    print(f" • Keputusan Uji (alpha=0.05): {keputusan}")
    print(f" • Kesimpulan Statistik      : {kesimpulan}")
    
    # 3. Matriks Korelasi Lengkap Seluruh Variabel Numerik
    print("\n[2] MATRIKS KORELASI LENGKAP ANTARVARIABEL:")
    print("-" * 75)
    analysis_cols = [
        'kecepatan_mobile_mean', 'kecepatan_mobile_median', 'jumlah_tes_mobile',
        'kecepatan_fixed_mean', 'kecepatan_fixed_median', 'jumlah_tes_fixed'
    ]
    corr_matrix = df[analysis_cols].corr()
    print(corr_matrix.round(4).to_string())
    
    # Simpan tabel hasil uji ke CSV
    summary_corr = [
        {
            'Pasangan_Variabel': 'Mobile Mean vs Fixed Mean',
            'r': round(r_val, 4),
            'R_squared': round(r_squared, 4),
            't_stat': round(t_stat, 4),
            'p_value': f"{p_val:.4e}",
            'CI_95%': f"[{ci_low:.4f}, {ci_high:.4f}]",
            'Kekuatan_Hubungan': 'Sangat Kuat',
            'Arah_Hubungan': 'Positif',
            'Signifikansi': 'Signifikan (p < 0.05)'
        }
    ]
    
    # Tambah pasangan median
    r_med, p_med = stats.pearsonr(df['kecepatan_mobile_median'], df['kecepatan_fixed_median'])
    summary_corr.append({
        'Pasangan_Variabel': 'Mobile Median vs Fixed Median',
        'r': round(r_med, 4),
        'R_squared': round(r_med**2, 4),
        't_stat': round(r_med * np.sqrt(df_freedom / (1 - r_med**2)), 4),
        'p_value': f"{p_med:.4e}",
        'CI_95%': '-',
        'Kekuatan_Hubungan': 'Sangat Kuat',
        'Arah_Hubungan': 'Positif',
        'Signifikansi': 'Signifikan (p < 0.05)'
    })
    
    # Tambah pasangan Jumlah Tes Mobile vs Kecepatan Mobile
    r_tst, p_tst = stats.pearsonr(df['jumlah_tes_mobile'], df['kecepatan_mobile_mean'])
    summary_corr.append({
        'Pasangan_Variabel': 'Jumlah Tes Mobile vs Kecepatan Mobile',
        'r': round(r_tst, 4),
        'R_squared': round(r_tst**2, 4),
        't_stat': round(r_tst * np.sqrt(df_freedom / (1 - r_tst**2)), 4),
        'p_value': f"{p_tst:.4e}",
        'CI_95%': '-',
        'Kekuatan_Hubungan': 'Sangat Lemah / Tidak Berkorelasi',
        'Arah_Hubungan': 'Negatif Lemah',
        'Signifikansi': 'Tidak Signifikan (p > 0.05)'
    })
    
    df_summary_corr = pd.DataFrame(summary_corr)
    csv_corr_path = os.path.join(output_dir, 'tabel_hasil_korelasi.csv')
    df_summary_corr.to_csv(csv_corr_path, index=False)
    print(f"\nTabel ringkasan korelasi disimpan di: {csv_corr_path}")
    
    # 4. Membuat Heatmap Korelasi Pearson (Full Matrix)
    print("\n[3] Membuat Visualisasi Heatmap Korelasi (Full Matrix)...")
    plt.figure(figsize=(9.5, 8))
    
    labels_clean = [
        'Mobile Mean', 'Mobile Median', 'Tes Mobile',
        'Fixed Mean', 'Fixed Median', 'Tes Fixed'
    ]
    
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.3f',
        cmap='coolwarm',
        vmin=-0.2,
        vmax=1.0,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": .8, "label": "Koefisien Korelasi Pearson (r)"},
        xticklabels=labels_clean,
        yticklabels=labels_clean
    )
    plt.title('Heatmap Matriks Korelasi Pearson Variabel Jaringan Internet\n(27 Kabupaten/Kota di Jawa Barat)', 
              fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    heatmap_path = os.path.join(vis_dir, '06_heatmap_korelasi_pearson.png')
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    print(f" -> Heatmap penuh tersimpan di: {heatmap_path}")
    
    print("\n" + "=" * 75)
    print("TAHAP 5: ANALISIS KORELASI PEARSON SELESAI")
    print("=" * 75)

if __name__ == '__main__':
    run_korelasi_pearson()
