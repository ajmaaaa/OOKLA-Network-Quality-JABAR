"""
Tahap 4: Eksplorasi dan Visualisasi Data (EDA & Data Visualization)
Mata Kuliah: Probabilitas dan Statistika (INF12107)
Topik: Kualitas Jaringan Internet di Provinsi Jawa Barat
Dataset: dataset_cleaned.csv (216 observasi)
"""

import os
import matplotlib
matplotlib.use('Agg')  # Headless backend untuk penyimpanan file gambar yang stabil
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def run_visualisasi():
    csv_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\dataset_cleaned.csv'
    output_dir = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\visualisasi'
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("MEMULAI TAHAP 4: VISUALISASI DATA (EDA) - JAWA BARAT")
    print("=" * 70)
    
    # 1. Membaca dataset
    df = pd.read_csv(csv_path)
    print(f"Dataset berhasil dimuat: {len(df)} observasi, {len(df.columns)} kolom.")
    
    # Konfigurasi gaya visualisasi
    sns.set_theme(style='whitegrid', palette='muted')
    plt.rcParams.update({'font.sans-serif': 'Arial', 'font.size': 11})
    
    # =========================================================================
    # VISUALISASI 1: Bar Chart Perbandingan Kecepatan Antar 27 Kabupaten/Kota
    # =========================================================================
    print("\n[1] Membuat Visualisasi 1: Bar Chart Perbandingan Antar Wilayah...")
    kab_avg = df.groupby('kabupaten_kota')[['kecepatan_mobile_mean', 'kecepatan_fixed_mean']].mean()
    # Urutkan berdasarkan rata-rata kecepatan fixed broadband
    kab_avg = kab_avg.sort_values(by='kecepatan_fixed_mean', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 11))
    y_indices = np.arange(len(kab_avg))
    bar_height = 0.4
    
    ax.barh(y_indices - bar_height/2, kab_avg['kecepatan_mobile_mean'], height=bar_height,
            label='Mobile Broadband (Seluler)', color='#3498db', alpha=0.9, edgecolor='black', linewidth=0.5)
    ax.barh(y_indices + bar_height/2, kab_avg['kecepatan_fixed_mean'], height=bar_height,
            label='Fixed Broadband (Kabel/Wi-Fi)', color='#e74c3c', alpha=0.9, edgecolor='black', linewidth=0.5)
    
    ax.set_yticks(y_indices)
    ax.set_yticklabels(kab_avg.index, fontsize=10)
    ax.set_xlabel('Rata-rata Kecepatan Download (Mbps)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Kabupaten / Kota di Jawa Barat', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title('Perbandingan Rata-rata Kecepatan Download Mobile vs Fixed Broadband\npada 27 Kabupaten/Kota di Provinsi Jawa Barat (2019-2026)', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', frameon=True, fontsize=11)
    ax.set_xlim(0, 50)
    
    # Anotasi nilai di ujung bar
    for idx, (m_val, f_val) in enumerate(zip(kab_avg['kecepatan_mobile_mean'], kab_avg['kecepatan_fixed_mean'])):
        ax.text(m_val + 0.5, idx - bar_height/2, f"{m_val:.1f}", va='center', fontsize=8, color='#1f618d')
        ax.text(f_val + 0.5, idx + bar_height/2, f"{f_val:.1f}", va='center', fontsize=8, color='#922b21')
        
    plt.tight_layout()
    v1_path = os.path.join(output_dir, '01_bar_chart_perbandingan_wilayah.png')
    plt.savefig(v1_path, dpi=300)
    plt.close()
    print(f" -> Tersimpan: {v1_path}")
    
    # =========================================================================
    # VISUALISASI 2: Histogram dan Distribusi Frekuensi (KDE)
    # =========================================================================
    print("\n[2] Membuat Visualisasi 2: Histogram dan Kurva Distribusi (KDE)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Subplot A: Mobile
    sns.histplot(df['kecepatan_mobile_mean'], kde=True, color='#2980b9', bins=15, ax=axes[0], edgecolor='black')
    axes[0].set_title('Distribusi Kecepatan Download Mobile Broadband', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Kecepatan Mobile (Mbps)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Frekuensi Observasi', fontsize=11, fontweight='bold')
    axes[0].axvline(df['kecepatan_mobile_mean'].mean(), color='red', linestyle='--', linewidth=1.5, label=f"Mean: {df['kecepatan_mobile_mean'].mean():.2f}")
    axes[0].axvline(df['kecepatan_mobile_mean'].median(), color='green', linestyle='-', linewidth=1.5, label=f"Median: {df['kecepatan_mobile_mean'].median():.2f}")
    axes[0].legend()
    
    # Subplot B: Fixed
    sns.histplot(df['kecepatan_fixed_mean'], kde=True, color='#c0392b', bins=15, ax=axes[1], edgecolor='black')
    axes[1].set_title('Distribusi Kecepatan Download Fixed Broadband', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Kecepatan Fixed (Mbps)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Frekuensi Observasi', fontsize=11, fontweight='bold')
    axes[1].axvline(df['kecepatan_fixed_mean'].mean(), color='red', linestyle='--', linewidth=1.5, label=f"Mean: {df['kecepatan_fixed_mean'].mean():.2f}")
    axes[1].axvline(df['kecepatan_fixed_mean'].median(), color='green', linestyle='-', linewidth=1.5, label=f"Median: {df['kecepatan_fixed_mean'].median():.2f}")
    axes[1].legend()
    
    plt.suptitle('Histogram dan Kurva Kepadatan Distribusi Kecepatan Internet di Jawa Barat', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    v2_path = os.path.join(output_dir, '02_histogram_distribusi.png')
    plt.savefig(v2_path, dpi=300)
    plt.close()
    print(f" -> Tersimpan: {v2_path}")
    
    # =========================================================================
    # VISUALISASI 3: Boxplot Sebaran Data dan Identifikasi Outlier
    # =========================================================================
    print("\n[3] Membuat Visualisasi 3: Boxplot Sebaran dan Outlier...")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    plot_data = pd.DataFrame({
        'Mobile Broadband': df['kecepatan_mobile_mean'],
        'Fixed Broadband': df['kecepatan_fixed_mean']
    })
    
    box = sns.boxplot(data=plot_data, palette=['#5dade2', '#f1948a'], width=0.45,
                      flierprops={'marker': 'o', 'markersize': 6, 'markerfacecolor': 'red', 'alpha': 0.7},
                      ax=ax)
    
    # Menambahkan titik observasi asli (jitter) dengan stripplot
    sns.stripplot(data=plot_data, color='black', alpha=0.2, jitter=0.15, size=4, ax=ax)
    
    ax.set_title('Boxplot Sebaran dan Deteksi Outlier Kecepatan Internet di Jawa Barat', fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Kecepatan Download (Mbps)', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 105)
    
    # Catatan kuartil
    ax.text(0, df['kecepatan_mobile_mean'].quantile(0.75) + 2, f"Q3: {df['kecepatan_mobile_mean'].quantile(0.75):.1f}", ha='center', fontsize=9, color='#154360')
    ax.text(1, df['kecepatan_fixed_mean'].quantile(0.75) + 2, f"Q3: {df['kecepatan_fixed_mean'].quantile(0.75):.1f}", ha='center', fontsize=9, color='#78281f')
    
    plt.tight_layout()
    v3_path = os.path.join(output_dir, '03_boxplot_outlier.png')
    plt.savefig(v3_path, dpi=300)
    plt.close()
    print(f" -> Tersimpan: {v3_path}")
    
    # =========================================================================
    # VISUALISASI 4: Scatter Plot Hubungan Kecepatan Mobile vs Fixed Broadband
    # =========================================================================
    print("\n[4] Membuat Visualisasi 4: Scatter Plot Hubungan Mobile vs Fixed...")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    
    sns.scatterplot(
        data=df,
        x='kecepatan_mobile_mean',
        y='kecepatan_fixed_mean',
        hue='tahun',
        palette='viridis',
        size='jumlah_tes_fixed',
        sizes=(40, 250),
        alpha=0.85,
        edgecolor='black',
        linewidth=0.5,
        ax=ax
    )
    
    # Tambahkan garis tren linear referensi
    sns.regplot(
        data=df,
        x='kecepatan_mobile_mean',
        y='kecepatan_fixed_mean',
        scatter=False,
        ax=ax,
        color='red',
        line_kws={'linestyle': '--', 'linewidth': 1.8, 'label': 'Garis Tren Linear'}
    )
    
    ax.set_title('Scatter Plot Hubungan Kecepatan Mobile Broadband vs Fixed Broadband\npada 27 Kabupaten/Kota Jawa Barat (2019-2026)', 
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Kecepatan Rata-rata Mobile Broadband (Mbps) [Variabel X]', fontsize=11, fontweight='bold')
    ax.set_ylabel('Kecepatan Rata-rata Fixed Broadband (Mbps) [Variabel Y]', fontsize=11, fontweight='bold')
    
    # Legenda teratur
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=9)
    
    plt.tight_layout()
    v4_path = os.path.join(output_dir, '04_scatter_plot_hubungan.png')
    plt.savefig(v4_path, dpi=300)
    plt.close()
    print(f" -> Tersimpan: {v4_path}")
    
    # =========================================================================
    # VISUALISASI 5: Line Chart Tren Pertumbuhan Tahunan (2019-2026)
    # =========================================================================
    print("\n[5] Membuat Visualisasi 5: Line Chart Tren Pertumbuhan Tahunan...")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    
    yearly = df.groupby('tahun')[['kecepatan_mobile_mean', 'kecepatan_fixed_mean']].mean()
    
    ax.plot(yearly.index, yearly['kecepatan_mobile_mean'], marker='o', linewidth=2.5, color='#2980b9', label='Mobile Broadband (Seluler)')
    ax.plot(yearly.index, yearly['kecepatan_fixed_mean'], marker='s', linewidth=2.5, color='#c0392b', label='Fixed Broadband (Kabel/Wi-Fi)')
    
    for x_val in yearly.index:
        y_m = yearly.loc[x_val, 'kecepatan_mobile_mean']
        y_f = yearly.loc[x_val, 'kecepatan_fixed_mean']
        ax.annotate(f"{y_m:.1f}", (x_val, y_m), textcoords="offset points", xytext=(0, -15), ha='center', fontsize=9, color='#154360', fontweight='bold')
        ax.annotate(f"{y_f:.1f}", (x_val, y_f), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9, color='#78281f', fontweight='bold')
        
    ax.set_title('Tren Pertumbuhan Kecepatan Internet di Jawa Barat (2019 - 2026)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Tahun Pengamatan', fontsize=11, fontweight='bold')
    ax.set_ylabel('Rata-rata Kecepatan Download (Mbps)', fontsize=11, fontweight='bold')
    ax.set_xticks(yearly.index)
    ax.set_ylim(5, 75)
    ax.legend(loc='upper left', frameon=True)
    
    plt.tight_layout()
    v5_path = os.path.join(output_dir, '05_line_chart_tren_tahunan.png')
    plt.savefig(v5_path, dpi=300)
    plt.close()
    print(f" -> Tersimpan: {v5_path}")
    
    print("\n" + "=" * 70)
    print("TAHAP 4: SELURUH 5 VISUALISASI BERHASIL DIBUAT DENGAN RESOLUSI TINGGI")
    print(f"Folder penyimpanan: {output_dir}")
    print("=" * 70)

if __name__ == '__main__':
    run_visualisasi()
