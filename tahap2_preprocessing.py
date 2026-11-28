"""
Tahap 2: Data Preprocessing
Project Probabilitas dan Statistika - Wilayah Jawa Barat
Dataset: Ookla Speedtest Admin 2 Annual
"""

import os
import pandas as pd
import numpy as np

def run_preprocessing():
    raw_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\OOKLA_ST_ADM2_A.csv'
    output_dir = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK'
    
    print("=" * 60)
    print("MEMULAI TAHAP 2: DATA PREPROCESSING (WILAYAH JAWA BARAT)")
    print("=" * 60)
    
    # 1. Membaca dataset asli
    print("\n[1] Membaca dataset asli...")
    df = pd.read_csv(raw_path)
    print(f"Total baris asli: {len(df):,} baris")
    
    # 2. Filter data Indonesia & Jawa Barat
    print("\n[2] Memfilter data Indonesia & Provinsi Jawa Barat...")
    df_jabar = df[(df['REF_AREA_0'] == 'IDN') & (df['REF_AREA_1_NAME'] == 'Jawa Barat')].copy()
    print(f"Jumlah baris setelah filter Jawa Barat: {len(df_jabar)} baris")
    
    # Simpan raw Jawa Barat
    raw_jabar_path = os.path.join(output_dir, 'dataset_jabar_raw.csv')
    df_jabar.to_csv(raw_jabar_path, index=False)
    print(f"File mentah Jawa Barat disimpan ke: {raw_jabar_path}")
    
    # 3. Pemeriksaan Missing Values & Duplikasi
    print("\n[3] Memeriksa Missing Values dan Duplikasi...")
    missing_counts = df_jabar.isnull().sum()
    print("Jumlah Missing Values:")
    print(missing_counts[missing_counts > 0] if missing_counts.sum() > 0 else "Tidak ditemukan missing value (0 null).")
    
    dup_count = df_jabar.duplicated(subset=['REF_AREA_2_NAME', 'TIME_PERIOD', 'INDICATOR']).sum()
    print(f"Jumlah baris duplikat unik (Kab/Kota, Tahun, Indikator): {dup_count}")
    
    # 4. Melakukan Pivot Tabel
    # Menata data agar setiap baris merepresentasikan 1 observasi (Kab/Kota dan Tahun)
    # yang memiliki nilai kecepatan Mobile dan Fixed secara berdampingan.
    print("\n[4] Melakukan pivot data agar siap untuk analisis korelasi dan regresi...")
    pivot_df = df_jabar.pivot(
        index=['REF_AREA_2_NAME', 'TIME_PERIOD'],
        columns='INDICATOR',
        values=['MEAN_VALUE', 'MEDIAN_VALUE', 'NUM_TESTS']
    ).reset_index()
    
    # Merapikan nama kolom ke bahasa Indonesia yang jelas
    pivot_df.columns = [
        'kabupaten_kota',
        'tahun',
        'kecepatan_fixed_mean',
        'kecepatan_mobile_mean',
        'kecepatan_fixed_median',
        'kecepatan_mobile_median',
        'jumlah_tes_fixed',
        'jumlah_tes_mobile'
    ]
    
    # Menyusun urutan kolom secara logis
    clean_df = pivot_df[[
        'kabupaten_kota',
        'tahun',
        'kecepatan_mobile_mean',
        'kecepatan_mobile_median',
        'jumlah_tes_mobile',
        'kecepatan_fixed_mean',
        'kecepatan_fixed_median',
        'jumlah_tes_fixed'
    ]].copy()
    
    # Memastikan tipe data numerik
    numeric_cols = [
        'kecepatan_mobile_mean', 'kecepatan_mobile_median', 'jumlah_tes_mobile',
        'kecepatan_fixed_mean', 'kecepatan_fixed_median', 'jumlah_tes_fixed'
    ]
    for col in numeric_cols:
        clean_df[col] = pd.to_numeric(clean_df[col])
    clean_df['tahun'] = clean_df['tahun'].astype(int)
    
    # 5. Deteksi Outlier Sederhana (IQR Method)
    print("\n[5] Deteksi Outlier (Metode IQR):")
    for col in ['kecepatan_mobile_mean', 'kecepatan_fixed_mean']:
        q1 = clean_df[col].quantile(0.25)
        q3 = clean_df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = clean_df[(clean_df[col] < lower_bound) | (clean_df[col] > upper_bound)]
        print(f" - {col}: Q1={q1:.2f}, Q3={q3:.2f}, Batas=[{lower_bound:.2f}, {upper_bound:.2f}], Outlier={len(outliers)} baris")
    
    # 6. Menyimpan Dataset Bersih (Cleaned)
    clean_path = os.path.join(output_dir, 'dataset_cleaned.csv')
    clean_df.to_csv(clean_path, index=False)
    print(f"\n[6] Dataset bersih berhasil disimpan ke: {clean_path}")
    print(f"Total baris bersih : {len(clean_df)} observasi")
    print(f"Total kolom        : {len(clean_df.columns)} kolom")
    
    print("\n--- 5 Baris Pertama Dataset Bersih (dataset_cleaned.csv) ---")
    print(clean_df.head(5).to_string())
    
    print("\n--- Ringkasan Statistik Singkat Dataset Bersih ---")
    print(clean_df.describe().to_string())
    
    print("\n" + "=" * 60)
    print("TAHAP 2: DATA PREPROCESSING SELESAI")
    print("=" * 60)

if __name__ == '__main__':
    run_preprocessing()
