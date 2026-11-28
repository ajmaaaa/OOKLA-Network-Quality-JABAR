"""
Tahap 1: Pemeriksaan Dataset (Dataset Inspection)
Mata Kuliah: Probabilitas dan Statistika (INF12107)
Topik: Kualitas Jaringan Internet (Dataset Ookla Speedtest Admin 2 Annual)
"""

import os
import pandas as pd

def run_pemeriksaan_dataset():
    file_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\OOKLA_ST_ADM2_A.csv'
    
    print("=" * 70)
    print("TAHAP 1: PEMERIKSAAN DATASET OOKLA SPEEDTEST")
    print("=" * 70)
    
    # 1. Memeriksa keberadaan file dan ukuran file
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} tidak ditemukan!")
        return
    
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"\n[1] Informasi File:")
    print(f" - Lokasi File : {file_path}")
    print(f" - Ukuran File : {file_size_mb:.2f} MB")
    
    # 2. Membaca dataset
    print("\n[2] Membaca dataset ke dalam DataFrame Pandas...")
    df = pd.read_csv(file_path)
    total_baris, total_kolom = df.shape
    print(f" - Total Baris : {total_baris:,} baris")
    print(f" - Total Kolom : {total_kolom} kolom")
    
    # 3. Menampilkan nama kolom dan tipe data
    print("\n[3] Daftar Kolom dan Tipe Data:")
    for idx, (col_name, dtype) in enumerate(zip(df.columns, df.dtypes), 1):
        print(f"   {idx:2d}. {col_name:<20} : {dtype}")
        
    # 4. Menampilkan 5 baris pertama
    print("\n[4] Cuplikan 5 Baris Pertama Dataset Asli:")
    print(df.head(5).to_string())
    
    # 5. Memeriksa nilai unik Indikator Jaringan (Pemisahan Mobile vs Fixed)
    print("\n[5] Pemeriksaan Pemisahan Jenis Jaringan (Kolom 'INDICATOR'):")
    ind_counts = df['INDICATOR'].value_counts()
    for ind, count in ind_counts.items():
        desc = "Jaringan Seluler (Mobile)" if "MOB" in ind else "Jaringan Kabel (Fixed Broadband)"
        print(f" - {ind:<20}: {count:,} baris ({desc})")
        
    # 6. Memeriksa ketersediaan data Indonesia & Jawa Barat
    print("\n[6] Pemeriksaan Ketersediaan Wilayah Indonesia dan Jawa Barat:")
    df_idn = df[df['REF_AREA_0'] == 'IDN']
    df_jabar = df[(df['REF_AREA_0'] == 'IDN') & (df['REF_AREA_1_NAME'] == 'Jawa Barat')]
    
    print(f" - Jumlah data Indonesia (kode 'IDN') : {len(df_idn):,} baris")
    print(f" - Jumlah data Provinsi Jawa Barat   : {len(df_jabar)} baris")
    
    kab_kota_list = sorted(df_jabar['REF_AREA_2_NAME'].unique())
    print(f"\n[7] Daftar 27 Kabupaten/Kota di Jawa Barat yang Tercatat:")
    for i, kab in enumerate(kab_kota_list, 1):
        print(f"   {i:2d}. {kab}")
        
    tahun_list = sorted(df_jabar['TIME_PERIOD'].unique())
    print(f"\n[8] Rentang Tahun Pengamatan di Jawa Barat: {tahun_list}")
    
    # 9. Evaluasi kecukupan data (Syarat minimal 100 data)
    print("\n[9] Evaluasi Syarat Minimal 100 Observasi:")
    print(f" - Total data Jawa Barat tersedia: {len(df_jabar)} baris.")
    if len(df_jabar) >= 100:
        print(" - KESIMPULAN: Dataset Jawa Barat SANGAT MEMENUHI SYARAT (>= 100 observasi).")
    else:
        print(" - KESIMPULAN: Data kurang dari 100 observasi.")
        
    print("\n" + "=" * 70)
    print("PEMERIKSAAN TAHAP 1 SELESAI")
    print("=" * 70)

if __name__ == '__main__':
    run_pemeriksaan_dataset()
