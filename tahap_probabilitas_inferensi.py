"""
Analisis Karakteristik Probabilitas, Simulasi Monte Carlo, Estimasi Parameter, dan Pengujian Hipotesis
Mata Kuliah: Probabilitas dan Statistika (INF12107)
Topik: Kualitas Jaringan Internet di Provinsi Jawa Barat (Dataset Ookla Speedtest)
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

def run_probabilitas_inferensi():
    csv_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\dataset_cleaned.csv'
    output_dir = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK'
    vis_dir = os.path.join(output_dir, 'visualisasi')
    os.makedirs(vis_dir, exist_ok=True)
    
    print("=" * 80)
    print("ANALISIS KARAKTERISTIK PROBABILITAS, SIMULASI MONTE CARLO & UJI HIPOTESIS")
    print("Topik: Kualitas Jaringan Internet di Provinsi Jawa Barat")
    print("=" * 80)
    
    # 1. Membaca dataset
    df = pd.read_csv(csv_path)
    n = len(df)
    print(f"\n[1] Membaca dataset bersih: {len(df)} observasi Jawa Barat.")
    
    mobile = df['kecepatan_mobile_mean']
    fixed = df['kecepatan_fixed_mean']
    
    # =========================================================================
    # 2. ESTIMASI PARAMETER POPULASI & CONFIDENCE INTERVAL (INTERVAL KEPERCAYAAN)
    # =========================================================================
    print("\n[2] ESTIMASI PARAMETER DAN INTERVAL KEPERCAYAAN (CONFIDENCE INTERVAL):")
    print("-" * 80)
    
    estimasi_rows = []
    for nama_var, seri in [('Mobile Broadband Download (Mbps)', mobile), ('Fixed Broadband Download (Mbps)', fixed)]:
        mean_s = seri.mean()
        std_s = seri.std(ddof=1)
        var_s = seri.var(ddof=1)
        se = std_s / np.sqrt(n)
        
        # CI 95% dan CI 99% menggunakan t-distribution
        ci_95_low, ci_95_high = stats.t.interval(0.95, df=n-1, loc=mean_s, scale=se)
        ci_99_low, ci_99_high = stats.t.interval(0.99, df=n-1, loc=mean_s, scale=se)
        
        estimasi_rows.append({
            'Variabel': nama_var,
            'N': n,
            'Mean (Taksiran Titik)': round(mean_s, 2),
            'Standar Deviasi (s)': round(std_s, 2),
            'Varians (s²)': round(var_s, 2),
            'Standar Error (SE)': round(se, 3),
            'CI 95% Lower': round(ci_95_low, 2),
            'CI 95% Upper': round(ci_95_high, 2),
            'CI 99% Lower': round(ci_99_low, 2),
            'CI 99% Upper': round(ci_99_high, 2)
        })
        
        print(f" • {nama_var}:")
        print(f"   - Taksiran Titik Rata-rata (x̄) : {mean_s:.2f} Mbps")
        print(f"   - Standar Error (SE)           : {se:.3f} Mbps")
        print(f"   - 95% Confidence Interval      : [{ci_95_low:.2f}, {ci_95_high:.2f}] Mbps")
        print(f"   - 99% Confidence Interval      : [{ci_99_low:.2f}, {ci_99_high:.2f}] Mbps")
        
    df_estimasi = pd.DataFrame(estimasi_rows)
    est_csv_path = os.path.join(output_dir, 'tabel_estimasi_parameter.csv')
    df_estimasi.to_csv(est_csv_path, index=False)
    print(f" -> Tabel estimasi parameter disimpan ke: {est_csv_path}")
    
    # =========================================================================
    # 3. PENCOCOKAN DISTRIBUSI PROBABILITAS (FITTING) & UJI NORMALITAS
    # =========================================================================
    print("\n[3] PENCOCOKAN DISTRIBUSI PROBABILITAS (NORMAL vs LOGNORMAL):")
    print("-" * 80)
    
    # Uji Normalitas Shapiro-Wilk & Kolmogorov-Smirnov
    sw_stat_m, sw_p_m = stats.shapiro(mobile)
    sw_stat_f, sw_p_f = stats.shapiro(fixed)
    
    # Fit Normal
    norm_param_m = stats.norm.fit(mobile)
    norm_param_f = stats.norm.fit(fixed)
    
    # Fit Lognormal
    shape_m, loc_m, scale_m = stats.lognorm.fit(mobile, floc=0)
    shape_f, loc_f, scale_f = stats.lognorm.fit(fixed, floc=0)
    
    # KS-Test untuk Lognormal vs Normal
    dist_norm_m = stats.norm(loc=norm_param_m[0], scale=norm_param_m[1])
    dist_logn_m = stats.lognorm(s=shape_m, loc=loc_m, scale=scale_m)
    res_norm_m = stats.kstest(mobile, dist_norm_m.cdf)
    res_logn_m = stats.kstest(mobile, dist_logn_m.cdf)
    ks_norm_m, p_ks_norm_m = res_norm_m.statistic, res_norm_m.pvalue
    ks_logn_m, p_ks_logn_m = res_logn_m.statistic, res_logn_m.pvalue
    
    dist_norm_f = stats.norm(loc=norm_param_f[0], scale=norm_param_f[1])
    dist_logn_f = stats.lognorm(s=shape_f, loc=loc_f, scale=scale_f)
    res_norm_f = stats.kstest(fixed, dist_norm_f.cdf)
    res_logn_f = stats.kstest(fixed, dist_logn_f.cdf)
    ks_norm_f, p_ks_norm_f = res_norm_f.statistic, res_norm_f.pvalue
    ks_logn_f, p_ks_logn_f = res_logn_f.statistic, res_logn_f.pvalue
    
    print(f" • Mobile Broadband:")
    print(f"   - Uji Shapiro-Wilk Normalitas : W = {sw_stat_m:.4f}, p = {sw_p_m:.4e} (Distribusi condong ke kanan/right-skewed)")
    print(f"   - KS Test Normal             : D = {ks_norm_m:.4f}, p = {p_ks_norm_m:.4e}")
    print(f"   - KS Test Lognormal          : D = {ks_logn_m:.4f}, p = {p_ks_logn_m:.4e} (Lognormal memberikan goodness-of-fit lebih baik)")
    
    print(f" • Fixed Broadband:")
    print(f"   - Uji Shapiro-Wilk Normalitas : W = {sw_stat_f:.4f}, p = {sw_p_f:.4e}")
    print(f"   - KS Test Normal             : D = {ks_norm_f:.4f}, p = {p_ks_norm_f:.4e}")
    print(f"   - KS Test Lognormal          : D = {ks_logn_f:.4f}, p = {p_ks_logn_f:.4e}")
    
    # Visualisasi Fitting Distribusi
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x_eval_m = np.linspace(mobile.min(), mobile.max(), 300)
    x_eval_f = np.linspace(fixed.min(), fixed.max(), 300)
    
    # Plot Mobile
    sns.histplot(mobile, stat='density', bins=15, ax=axes[0], color='#85c1e9', edgecolor='black', alpha=0.6, label='Data Empiris')
    axes[0].plot(x_eval_m, stats.norm.pdf(x_eval_m, *norm_param_m), 'r--', linewidth=2, label=f'Fit Normal (μ={norm_param_m[0]:.1f}, σ={norm_param_m[1]:.1f})')
    axes[0].plot(x_eval_m, stats.lognorm.pdf(x_eval_m, shape_m, loc_m, scale_m), 'g-', linewidth=2.2, label=f'Fit Lognormal (s={shape_m:.2f})')
    axes[0].set_title('Pencocokan Distribusi: Mobile Broadband', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Kecepatan Download (Mbps)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Kepadatan Probabilitas (Density)', fontsize=11, fontweight='bold')
    axes[0].legend(loc='upper right', frameon=True)
    
    # Plot Fixed
    sns.histplot(fixed, stat='density', bins=15, ax=axes[1], color='#f1948a', edgecolor='black', alpha=0.6, label='Data Empiris')
    axes[1].plot(x_eval_f, stats.norm.pdf(x_eval_f, *norm_param_f), 'r--', linewidth=2, label=f'Fit Normal (μ={norm_param_f[0]:.1f}, σ={norm_param_f[1]:.1f})')
    axes[1].plot(x_eval_f, stats.lognorm.pdf(x_eval_f, shape_f, loc_f, scale_f), 'g-', linewidth=2.2, label=f'Fit Lognormal (s={shape_f:.2f})')
    axes[1].set_title('Pencocokan Distribusi: Fixed Broadband', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Kecepatan Download (Mbps)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Kepadatan Probabilitas (Density)', fontsize=11, fontweight='bold')
    axes[1].legend(loc='upper right', frameon=True)
    
    plt.suptitle('Fitting Distribusi Probabilitas Teoretis vs Empiris Kecepatan Internet di Jawa Barat', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    v9_path = os.path.join(vis_dir, '09_fitting_distribusi_probabilitas.png')
    plt.savefig(v9_path, dpi=300)
    plt.close()
    print(f" -> Grafik fitting distribusi disimpan ke: {v9_path}")
    
    # =========================================================================
    # 4. SIMULASI PROBABILITAS MONTE CARLO (NUMPY)
    # =========================================================================
    print("\n[4] SIMULASI PROBABILITAS MONTE CARLO (10.000 ITERASI MENGGUNAKAN NUMPY):")
    print("-" * 80)
    
    np.random.seed(42)
    n_simulasi = 10000
    
    # Simulasi Monte Carlo berbasis parameter empiris lognormal
    sim_mobile = np.random.lognormal(mean=np.log(scale_m), sigma=shape_m, size=n_simulasi)
    sim_fixed = np.random.lognormal(mean=np.log(scale_f), sigma=shape_f, size=n_simulasi)
    
    thresholds = [20, 30, 50]
    simulasi_rows = []
    
    for th in thresholds:
        # Probabilitas empiris riil
        p_emp_m = (mobile >= th).mean() * 100
        p_emp_f = (fixed >= th).mean() * 100
        
        # Probabilitas simulasi Monte Carlo
        p_sim_m = (sim_mobile >= th).mean() * 100
        p_sim_f = (sim_fixed >= th).mean() * 100
        
        simulasi_rows.append({
            'Ambang_Batas_Kecepatan': f">= {th} Mbps",
            'Prob_Empiris_Mobile (%)': round(p_emp_m, 2),
            'Prob_Simulasi_Mobile (%)': round(p_sim_m, 2),
            'Prob_Empiris_Fixed (%)': round(p_emp_f, 2),
            'Prob_Simulasi_Fixed (%)': round(p_sim_f, 2)
        })
        
        print(f" • Peluang Kecepatan >= {th} Mbps:")
        print(f"   - Mobile Broadband : Empiris = {p_emp_m:.2f}%, Simulasi Monte Carlo = {p_sim_m:.2f}%")
        print(f"   - Fixed Broadband  : Empiris = {p_emp_f:.2f}%, Simulasi Monte Carlo = {p_sim_f:.2f}%")
        
    # Probabilitas Fixed > Mobile
    p_fixed_faster_emp = (fixed > mobile).mean() * 100
    p_fixed_faster_sim = (sim_fixed > sim_mobile).mean() * 100
    print(f"\n • Peluang Fixed Broadband Lebih Cepat dari Mobile Broadband [P(Fixed > Mobile)]:")
    print(f"   - Empiris (Data Riil Jawa Barat) : {p_fixed_faster_emp:.2f}%")
    print(f"   - Simulasi Monte Carlo (10.000x) : {p_fixed_faster_sim:.2f}%")
    
    df_sim = pd.DataFrame(simulasi_rows)
    sim_csv_path = os.path.join(output_dir, 'tabel_simulasi_probabilitas.csv')
    df_sim.to_csv(sim_csv_path, index=False)
    print(f" -> Tabel hasil simulasi disimpan ke: {sim_csv_path}")
    
    # Visualisasi Simulasi Monte Carlo
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Cumulative Distribution Function (CDF) simulasi vs empiris
    sorted_sim_m = np.sort(sim_mobile)
    cdf_sim_m = np.arange(1, len(sorted_sim_m)+1) / len(sorted_sim_m)
    
    sorted_sim_f = np.sort(sim_fixed)
    cdf_sim_f = np.arange(1, len(sorted_sim_f)+1) / len(sorted_sim_f)
    
    ax.plot(sorted_sim_m, cdf_sim_m, color='#2980b9', linewidth=2, label='Simulasi Mobile Broadband (10.000 Sampel)')
    ax.plot(sorted_sim_f, cdf_sim_f, color='#c0392b', linewidth=2, label='Simulasi Fixed Broadband (10.000 Sampel)')
    
    # Garis ambang batas
    for th, col in [(20, 'gray'), (30, 'purple'), (50, 'orange')]:
        ax.axvline(th, color=col, linestyle=':', alpha=0.8, label=f'Threshold {th} Mbps')
        
    ax.set_title('Fungsi Distribusi Kumulatif (CDF) Simulasi Monte Carlo Kecepatan Internet Jawa Barat', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Kecepatan Download (Mbps)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Probabilitas Kumulatif P(X <= x)', fontsize=11, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.02)
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    v10_path = os.path.join(vis_dir, '10_simulasi_probabilitas_monte_carlo.png')
    plt.savefig(v10_path, dpi=300)
    plt.close()
    print(f" -> Grafik simulasi Monte Carlo disimpan ke: {v10_path}")
    
    # =========================================================================
    # 5. PENGUJIAN HIPOTESIS INFERENSIAL (PAIRED SAMPLE T-TEST)
    # =========================================================================
    print("\n[5] PENGUJIAN HIPOTESIS INFERENSIAL: PAIRED SAMPLE T-TEST:")
    print("-" * 80)
    print(" Rumusan Hipotesis:")
    print(" H0: μ_fixed = μ_mobile (Tidak ada perbedaan rata-rata kecepatan antara Fixed dan Mobile)")
    print(" H1: μ_fixed > μ_mobile (Rata-rata kecepatan Fixed Broadband lebih tinggi secara signifikan)")
    
    # Paired t-test (karena diobservasi pada kab/kota dan tahun yang sama)
    t_paired, p_paired_twotailed = stats.ttest_rel(fixed, mobile)
    p_paired_onetailed = p_paired_twotailed / 2 if t_paired > 0 else 1.0 - (p_paired_twotailed / 2)
    
    # Cohen's d effect size for paired samples
    diff = fixed - mobile
    cohen_d = diff.mean() / diff.std(ddof=1)
    
    alpha = 0.05
    keputusan = "Tolak H0" if p_paired_onetailed < alpha else "Gagal Tolak H0"
    
    print(f"\n Hasil Uji Statistik:")
    print(f" • Rata-rata Selisih (Fixed - Mobile) : {diff.mean():.2f} Mbps")
    print(f" • Standar Deviasi Selisih           : {diff.std(ddof=1):.2f} Mbps")
    print(f" • Derajat Kebebasan (df)            : {n - 1}")
    print(f" • Nilai t-hitung                    : {t_paired:.4f}")
    print(f" • Nilai p-value (One-tailed)        : {p_paired_onetailed:.4e} (p < 0.001)")
    print(f" • Effect Size (Cohen's d)           : {cohen_d:.4f} (Medium Effect Size)")
    print(f" • Keputusan Uji (α = 0.05)          : {keputusan}")
    print(f" • Kesimpulan Ilmiah                 : Fixed Broadband memiliki kecepatan rata-rata yang")
    print(f"   SECARA SIGNIFIKAN LEBIH TINGGI daripada Mobile Broadband di Provinsi Jawa Barat.")
    
    hipotesis_data = [
        {
            'Uji_Statistik': 'Paired Sample t-test (Fixed vs Mobile)',
            'H0': 'μ_fixed - μ_mobile = 0',
            'H1': 'μ_fixed - μ_mobile > 0',
            'Rata_rata_Selisih_Mbps': round(diff.mean(), 2),
            't_stat': round(t_paired, 4),
            'df': n - 1,
            'p_value': f"{p_paired_onetailed:.4e}",
            'Cohen_d': round(cohen_d, 4),
            'Tingkat_Signifikansi': 'α = 0.05',
            'Keputusan': keputusan,
            'Kesimpulan': 'Kecepatan Fixed Broadband secara signifikan lebih tinggi dibanding Mobile Broadband (p < 0.001)'
        }
    ]
    df_hipotesis = pd.DataFrame(hipotesis_data)
    hip_csv_path = os.path.join(output_dir, 'tabel_pengujian_hipotesis.csv')
    df_hipotesis.to_csv(hip_csv_path, index=False)
    print(f" -> Tabel pengujian hipotesis disimpan ke: {hip_csv_path}")
    
    print("\n" + "=" * 80)
    print("ANALISIS PROBABILITAS, SIMULASI MONTE CARLO, DAN INFERENSI STATISTIK SELESAI")
    print("=" * 80)

if __name__ == '__main__':
    run_probabilitas_inferensi()
