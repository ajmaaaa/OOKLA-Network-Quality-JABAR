"""
Tahap 3: Analisis Statistik Deskriptif (Descriptive Statistics)
Mata Kuliah: Probabilitas dan Statistika (INF12107)
Wilayah Penelitian: 27 Kabupaten/Kota di Provinsi Jawa Barat (2019-2026)
Dataset: dataset_cleaned.csv (216 observasi)
"""

import os
import pandas as pd
import numpy as np
from scipy import stats

def run_statistik_deskriptif():
    file_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\dataset_cleaned.csv'
    
    print("=" * 75)
    print("TAHAP 3: ANALISIS STATISTIK DESKRIPTIF - JAWA BARAT")
    print("=" * 75)
    
    # 1. Membaca dataset bersih
    df = pd.read_csv(file_path)
    print(f"\n[1] Membaca dataset: {file_path}")
    print(f"Total observasi : {len(df)} baris")
    print(f"Total variabel  : {len(df.columns)} variabel\n")
    
    # Variabel numerik utama yang dianalisis
    var_list = [
        ('kecepatan_mobile_mean', 'Kecepatan Rata-rata Mobile (Mbps)'),
        ('kecepatan_mobile_median', 'Kecepatan Median Mobile (Mbps)'),
        ('jumlah_tes_mobile', 'Jumlah Pengujian Mobile (Tes)'),
        ('kecepatan_fixed_mean', 'Kecepatan Rata-rata Fixed (Mbps)'),
        ('kecepatan_fixed_median', 'Kecepatan Median Fixed (Mbps)'),
        ('jumlah_tes_fixed', 'Jumlah Pengujian Fixed (Tes)')
    ]
    
    # 2. Menghitung parameter statistik deskriptif lengkap
    summary_data = []
    
    for col, label in var_list:
        data = df[col].dropna()
        n = len(data)
        mean_val = data.mean()
        median_val = data.median()
        # Modus untuk data kontinu (menggunakan data pembulatan 1 desimal untuk melihat frekuensi terbanyak)
        rounded_data = data.round(1)
        mode_val = rounded_data.mode().iloc[0] if not rounded_data.mode().empty else np.nan
        std_val = data.std()
        var_val = data.var()
        min_val = data.min()
        max_val = data.max()
        range_val = max_val - min_val
        q1_val = data.quantile(0.25)
        q3_val = data.quantile(0.75)
        iqr_val = q3_val - q1_val
        skew_val = data.skew()
        kurt_val = data.kurtosis()
        
        summary_data.append({
            'Variabel': label,
            'N': n,
            'Mean': round(mean_val, 2),
            'Median': round(median_val, 2),
            'Modus (Round)': round(mode_val, 2),
            'Std Dev': round(std_val, 2),
            'Varians': round(var_val, 2),
            'Min': round(min_val, 2),
            'Max': round(max_val, 2),
            'Range': round(range_val, 2),
            'Q1': round(q1_val, 2),
            'Q3': round(q3_val, 2),
            'IQR': round(iqr_val, 2),
            'Skewness': round(skew_val, 2),
            'Kurtosis': round(kurt_val, 2)
        })
        
    df_summary = pd.DataFrame(summary_data)
    
    # Simpan ringkasan tabel ke CSV
    output_summary_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\tabel_statistik_deskriptif.csv'
    df_summary.to_csv(output_summary_path, index=False)
    
    print("[2] TABEL RINGKASAN STATISTIK DESKRIPTIF:")
    print("-" * 75)
    # Tampilkan kolom utama
    main_cols = ['Variabel', 'N', 'Mean', 'Median', 'Std Dev', 'Min', 'Max', 'Q1', 'Q3', 'IQR']
    print(df_summary[main_cols].to_string(index=False))
    
    print("\n[3] PARAMETER BENTUK DISTRIBUSI (SKEWNESS & KURTOSIS):")
    print("-" * 75)
    dist_cols = ['Variabel', 'Mean', 'Median', 'Skewness', 'Kurtosis']
    print(df_summary[dist_cols].to_string(index=False))
    
    # 3. Analisis perbandingan antar tahun
    print("\n[4] TREN RATA-RATA KECEPATAN DARI TAHUN KE TAHUN (2019 - 2026):")
    print("-" * 75)
    yearly = df.groupby('tahun')[['kecepatan_mobile_mean', 'kecepatan_fixed_mean']].mean().round(2)
    yearly.columns = ['Rata-rata Mobile (Mbps)', 'Rata-rata Fixed (Mbps)']
    print(yearly.to_string())
    
    # 4. Kabupaten/Kota dengan kecepatan tertinggi dan terendah (akumulasi)
    print("\n[5] TOP 5 KABUPATEN/KOTA DENGAN KECEPATAN RATA-RATA TERTINGGI:")
    print("-" * 75)
    top_mobile = df.groupby('kabupaten_kota')['kecepatan_mobile_mean'].mean().round(2).sort_values(ascending=False).head(5)
    top_fixed = df.groupby('kabupaten_kota')['kecepatan_fixed_mean'].mean().round(2).sort_values(ascending=False).head(5)
    
    print("Mobile Broadband (Seluler):")
    for rank, (kab, val) in enumerate(top_mobile.items(), 1):
        print(f" {rank}. {kab:<20}: {val:.2f} Mbps")
        
    print("\nFixed Broadband (Kabel/Wi-Fi):")
    for rank, (kab, val) in enumerate(top_fixed.items(), 1):
        print(f" {rank}. {kab:<20}: {val:.2f} Mbps")

    print("\n[6] TOP 5 KABUPATEN/KOTA DENGAN KECEPATAN RATA-RATA TERENDAH:")
    print("-" * 75)
    bot_mobile = df.groupby('kabupaten_kota')['kecepatan_mobile_mean'].mean().round(2).sort_values().head(5)
    bot_fixed = df.groupby('kabupaten_kota')['kecepatan_fixed_mean'].mean().round(2).sort_values().head(5)
    
    print("Mobile Broadband (Seluler):")
    for rank, (kab, val) in enumerate(bot_mobile.items(), 1):
        print(f" {rank}. {kab:<20}: {val:.2f} Mbps")
        
    print("\nFixed Broadband (Kabel/Wi-Fi):")
    for rank, (kab, val) in enumerate(bot_fixed.items(), 1):
        print(f" {rank}. {kab:<20}: {val:.2f} Mbps")
        
    print("\n" + "=" * 75)
    print(f"Ringkasan statistik tersimpan di: {output_summary_path}")
    print("TAHAP 3: STATISTIK DESKRIPTIF SELESAI")
    print("=" * 75)

if __name__ == '__main__':
    run_statistik_deskriptif()
