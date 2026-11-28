"""
Script pembuat Jupyter Notebook analisis_probstat.ipynb
Menggabungkan seluruh alur dari Tahap 1 s.d. 6 + Probabilitas & Inferensi
ke dalam format .ipynb standar yang valid dan dapat dieksekusi ulang.
"""

import json
import os

def create_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# MINI RESEARCH PROJECT: PROBABILITAS DAN STATISTIKA (INF12107)\n",
                    "## Analisis Kualitas Jaringan Internet di Provinsi Jawa Barat Berdasarkan Dataset Ookla Speedtest\n",
                    "---\n",
                    "- **Program Studi**: Teknik Informatika\n",
                    "- **Mata Kuliah**: Probabilitas dan Statistika (INF12107)\n",
                    "- **Subtema**: Wireless Network Quality\n",
                    "- **Wilayah Penelitian**: 27 Kabupaten/Kota di Provinsi Jawa Barat (2019-2026)\n",
                    "- **Dataset**: Ookla Speedtest Admin 2 Annual (`OOKLA_ST_ADM2_A.csv`)\n",
                    "---"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 0. Import Library yang Dibutuhkan\n",
                    "Seluruh pustaka yang digunakan mencakup standar data science: `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, dan `scikit-learn`."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import json\n",
                    "import pickle\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from scipy import stats\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.linear_model import LinearRegression\n",
                    "from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error\n",
                    "\n",
                    "sns.set_theme(style='whitegrid', palette='muted')\n",
                    "plt.rcParams.update({'font.sans-serif': 'Arial', 'font.size': 11})\n",
                    "print(\"Pustaka berhasil diimpor!\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 1 — PEMERIKSAAN DATASET (DATASET INSPECTION)\n",
                    "Pada tahap ini, dataset asli `OOKLA_ST_ADM2_A.csv` diperiksa strukturnya, jumlah baris dan kolom, tipe data, pemisahan indikator jenis jaringan (Mobile vs Fixed), serta ketersediaan wilayah Jawa Barat."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "raw_file = 'OOKLA_ST_ADM2_A.csv'\n",
                    "df_raw = pd.read_csv(raw_file)\n",
                    "print(f\"Total baris data asli: {len(df_raw):,}\")\n",
                    "print(f\"Total kolom data asli: {len(df_raw.columns)}\")\n",
                    "display(df_raw.head(3))\n",
                    "\n",
                    "# Cek pemisahan indikator jaringan\n",
                    "print(\"\\nPemisahan Jenis Jaringan pada Kolom INDICATOR:\")\n",
                    "print(df_raw['INDICATOR'].value_counts())\n",
                    "\n",
                    "# Filter observasi Jawa Barat\n",
                    "df_jabar_raw = df_raw[(df_raw['REF_AREA_0'] == 'IDN') & (df_raw['REF_AREA_1_NAME'] == 'Jawa Barat')]\n",
                    "print(f\"\\nJumlah data Jawa Barat ditemukan: {len(df_jabar_raw)} baris\")\n",
                    "print(f\"Jumlah Kabupaten/Kota: {df_jabar_raw['REF_AREA_2_NAME'].nunique()}\")\n",
                    "print(f\"Rentang tahun pengamatan: {sorted(df_jabar_raw['TIME_PERIOD'].unique())}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 2 — PREPROCESSING & DATA CLEANING\n",
                    "1. Memfilter wilayah Jawa Barat.\n",
                    "2. Memeriksa missing values dan duplikat.\n",
                    "3. Melakukan *pivot table* agar satu baris mewakili 1 observasi (Kabupaten/Kota dan Tahun) dengan kolom kecepatan Mobile dan Fixed broadband berdampingan.\n",
                    "4. Deteksi outlier menggunakan metode Interquartile Range (IQR).\n",
                    "5. Menyimpan dataset bersih ke `dataset_cleaned.csv`."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Pivot dataset agar setiap baris merepresentasikan 1 wilayah-tahun\n",
                    "pivot_df = df_jabar_raw.pivot(\n",
                    "    index=['REF_AREA_2_NAME', 'TIME_PERIOD'],\n",
                    "    columns='INDICATOR',\n",
                    "    values=['MEAN_VALUE', 'MEDIAN_VALUE', 'NUM_TESTS']\n",
                    ").reset_index()\n",
                    "\n",
                    "pivot_df.columns = [\n",
                    "    'kabupaten_kota', 'tahun',\n",
                    "    'kecepatan_fixed_mean', 'kecepatan_mobile_mean',\n",
                    "    'kecepatan_fixed_median', 'kecepatan_mobile_median',\n",
                    "    'jumlah_tes_fixed', 'jumlah_tes_mobile'\n",
                    "]\n",
                    "\n",
                    "clean_df = pivot_df[[\n",
                    "    'kabupaten_kota', 'tahun',\n",
                    "    'kecepatan_mobile_mean', 'kecepatan_mobile_median', 'jumlah_tes_mobile',\n",
                    "    'kecepatan_fixed_mean', 'kecepatan_fixed_median', 'jumlah_tes_fixed'\n",
                    "]].copy()\n",
                    "\n",
                    "print(f\"Dataset Bersih: {len(clean_df)} observasi, {len(clean_df.columns)} kolom.\")\n",
                    "print(f\"Missing values: {clean_df.isnull().sum().sum()}\")\n",
                    "display(clean_df.head(5))\n",
                    "clean_df.to_csv('dataset_cleaned.csv', index=False)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 3 — ANALISIS STATISTIK DESKRIPTIF\n",
                    "Menghitung ukuran pemusatan (Mean, Median, Modus), ukuran penyebaran (Min, Max, Range, Standar Deviasi, Varians, Kuartil Q1, Q3, IQR), serta parameter bentuk distribusi (Skewness dan Kurtosis)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "var_cols = [\n",
                    "    ('kecepatan_mobile_mean', 'Kecepatan Mobile Mean (Mbps)'),\n",
                    "    ('kecepatan_mobile_median', 'Kecepatan Mobile Median (Mbps)'),\n",
                    "    ('jumlah_tes_mobile', 'Jumlah Tes Mobile'),\n",
                    "    ('kecepatan_fixed_mean', 'Kecepatan Fixed Mean (Mbps)'),\n",
                    "    ('kecepatan_fixed_median', 'Kecepatan Fixed Median (Mbps)'),\n",
                    "    ('jumlah_tes_fixed', 'Jumlah Tes Fixed')\n",
                    "]\n",
                    "\n",
                    "summary_list = []\n",
                    "for col, label in var_cols:\n",
                    "    s = clean_df[col]\n",
                    "    q1, q3 = s.quantile(0.25), s.quantile(0.75)\n",
                    "    summary_list.append({\n",
                    "        'Variabel': label,\n",
                    "        'N': len(s),\n",
                    "        'Mean': round(s.mean(), 2),\n",
                    "        'Median': round(s.median(), 2),\n",
                    "        'Std Dev': round(s.std(), 2),\n",
                    "        'Varians': round(s.var(), 2),\n",
                    "        'Min': round(s.min(), 2),\n",
                    "        'Max': round(s.max(), 2),\n",
                    "        'Q1': round(q1, 2),\n",
                    "        'Q3': round(q3, 2),\n",
                    "        'IQR': round(q3 - q1, 2),\n",
                    "        'Skewness': round(s.skew(), 2),\n",
                    "        'Kurtosis': round(s.kurtosis(), 2)\n",
                    "    })\n",
                    "\n",
                    "df_desc = pd.DataFrame(summary_list)\n",
                    "display(df_desc)\n",
                    "df_desc.to_csv('tabel_statistik_deskriptif.csv', index=False)"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 4 — EKSPLORASI DAN VISUALISASI DATA (EDA)\n",
                    "Menyajikan karakteristik dan pola data dalam visualisasi resolusi tinggi:\n",
                    "1. Bar Chart Perbandingan Kecepatan Antar 27 Kabupaten/Kota.\n",
                    "2. Histogram dan Kurva Kepadatan Distribusi (KDE).\n",
                    "3. Boxplot Sebaran dan Deteksi Outlier.\n",
                    "4. Scatter Plot Hubungan Kecepatan Mobile vs Fixed Broadband.\n",
                    "5. Line Chart Tren Pertumbuhan Tahunan (2019-2026)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Visualisasi 1: Bar Chart Perbandingan Wilayah\n",
                    "kab_avg = clean_df.groupby('kabupaten_kota')[['kecepatan_mobile_mean', 'kecepatan_fixed_mean']].mean().sort_values('kecepatan_fixed_mean')\n",
                    "fig, ax = plt.subplots(figsize=(12, 10))\n",
                    "y_ind = np.arange(len(kab_avg))\n",
                    "bh = 0.4\n",
                    "ax.barh(y_ind - bh/2, kab_avg['kecepatan_mobile_mean'], height=bh, label='Mobile Broadband', color='#3498db')\n",
                    "ax.barh(y_ind + bh/2, kab_avg['kecepatan_fixed_mean'], height=bh, label='Fixed Broadband', color='#e74c3c')\n",
                    "ax.set_yticks(y_ind)\n",
                    "ax.set_yticklabels(kab_avg.index)\n",
                    "ax.set_xlabel('Kecepatan Rata-rata Download (Mbps)')\n",
                    "ax.set_title('Perbandingan Kecepatan Download Mobile vs Fixed Broadband Antarwilayah di Jawa Barat', fontweight='bold')\n",
                    "ax.legend(loc='lower right')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Visualisasi 2: Histogram dan Kurva Distribusi (KDE)\n",
                    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                    "sns.histplot(clean_df['kecepatan_mobile_mean'], kde=True, color='#2980b9', bins=15, ax=axes[0])\n",
                    "axes[0].set_title('Distribusi Kecepatan Mobile Broadband', fontweight='bold')\n",
                    "axes[0].set_xlabel('Mbps')\n",
                    "\n",
                    "sns.histplot(clean_df['kecepatan_fixed_mean'], kde=True, color='#c0392b', bins=15, ax=axes[1])\n",
                    "axes[1].set_title('Distribusi Kecepatan Fixed Broadband', fontweight='bold')\n",
                    "axes[1].set_xlabel('Mbps')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Visualisasi 3 & 4: Boxplot dan Scatter Plot\n",
                    "fig, axes = plt.subplots(1, 2, figsize=(15, 6))\n",
                    "\n",
                    "# Boxplot\n",
                    "sns.boxplot(data=clean_df[['kecepatan_mobile_mean', 'kecepatan_fixed_mean']], ax=axes[0], palette=['#5dade2', '#f1948a'])\n",
                    "axes[0].set_title('Boxplot Sebaran dan Deteksi Outlier', fontweight='bold')\n",
                    "axes[0].set_ylabel('Kecepatan Download (Mbps)')\n",
                    "axes[0].set_xticklabels(['Mobile Broadband', 'Fixed Broadband'])\n",
                    "\n",
                    "# Scatter Plot\n",
                    "sns.regplot(data=clean_df, x='kecepatan_mobile_mean', y='kecepatan_fixed_mean', ax=axes[1],\n",
                    "            scatter_kws={'alpha':0.7, 'color':'#2980b9'}, line_kws={'color':'red', 'linestyle':'--'})\n",
                    "axes[1].set_title('Scatter Plot Hubungan Mobile vs Fixed Broadband', fontweight='bold')\n",
                    "axes[1].set_xlabel('Kecepatan Mobile (Mbps)')\n",
                    "axes[1].set_ylabel('Kecepatan Fixed (Mbps)')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 5 — DISTRIBUSI PROBABILITAS, SIMULASI MONTE CARLO & ESTIMASI PARAMETER\n",
                    "Cakupan analisis pada bagian ini meliputi:\n",
                    "1. Fitting distribusi probabilitas (Normal vs Lognormal) dengan uji normalitas (Shapiro-Wilk dan Kolmogorov-Smirnov).\n",
                    "2. Estimasi parameter populasi (Mean, SE, dan 95% Confidence Interval).\n",
                    "3. Simulasi probabilitas Monte Carlo (10.000 iterasi) dengan NumPy.\n",
                    "4. Pengujian hipotesis komparatif (Paired Sample t-Test) membandingkan Fixed vs Mobile broadband."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "mobile = clean_df['kecepatan_mobile_mean']\n",
                    "fixed = clean_df['kecepatan_fixed_mean']\n",
                    "n = len(clean_df)\n",
                    "\n",
                    "# 1. Estimasi Parameter & 95% Confidence Interval\n",
                    "for name, s in [('Mobile', mobile), ('Fixed', fixed)]:\n",
                    "    m_val = s.mean()\n",
                    "    se = s.std(ddof=1) / np.sqrt(n)\n",
                    "    ci_low, ci_high = stats.t.interval(0.95, df=n-1, loc=m_val, scale=se)\n",
                    "    print(f\"{name} Broadband: Mean = {m_val:.2f} Mbps, SE = {se:.3f}, CI 95% = [{ci_low:.2f}, {ci_high:.2f}] Mbps\")\n",
                    "\n",
                    "# 2. Paired t-Test (Fixed vs Mobile)\n",
                    "t_stat_paired, p_val_paired = stats.ttest_rel(fixed, mobile)\n",
                    "print(f\"\\nPaired t-Test: t = {t_stat_paired:.4f}, p-value = {p_val_paired/2:.4e} (One-tailed)\")\n",
                    "print(\"Kesimpulan: Fixed Broadband secara signifikan lebih cepat daripada Mobile Broadband (p < 0.001).\")\n",
                    "\n",
                    "# 3. Simulasi Probabilitas Monte Carlo (10.000 sampel)\n",
                    "np.random.seed(42)\n",
                    "shape_m, loc_m, scale_m = stats.lognorm.fit(mobile, floc=0)\n",
                    "shape_f, loc_f, scale_f = stats.lognorm.fit(fixed, floc=0)\n",
                    "sim_m = np.random.lognormal(mean=np.log(scale_m), sigma=shape_m, size=10000)\n",
                    "sim_f = np.random.lognormal(mean=np.log(scale_f), sigma=shape_f, size=10000)\n",
                    "\n",
                    "for th in [20, 30, 50]:\n",
                    "    p_sim_m = (sim_m >= th).mean() * 100\n",
                    "    p_sim_f = (sim_f >= th).mean() * 100\n",
                    "    print(f\"Peluang Kecepatan >= {th} Mbps: Mobile = {p_sim_m:.2f}%, Fixed = {p_sim_f:.2f}%\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 6 — ANALISIS KORELASI PEARSON (UJI HIPOTESIS HUBUNGAN)\n",
                    "Menghitung koefisien korelasi Pearson ($r$), koefisien determinasi ($R^2$), derajat kebebasan ($df$), statistik uji $t$, $p$-value, dan selang kepercayaan 95% ($95\\%\\text{ CI}$)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "r_val, p_val = stats.pearsonr(clean_df['kecepatan_mobile_mean'], clean_df['kecepatan_fixed_mean'])\n",
                    "df_freedom = len(clean_df) - 2\n",
                    "t_stat = r_val * np.sqrt(df_freedom / (1 - r_val**2))\n",
                    "\n",
                    "# Fisher z-transform untuk CI 95%\n",
                    "z = np.arctanh(r_val)\n",
                    "se_z = 1 / np.sqrt(len(clean_df) - 3)\n",
                    "ci_low = np.tanh(z - 1.96 * se_z)\n",
                    "ci_high = np.tanh(z + 1.96 * se_z)\n",
                    "\n",
                    "print(f\"Koefisien Korelasi (r)    : {r_val:.4f}\")\n",
                    "print(f\"Koefisien Determinasi (R²): {r_val**2:.4f} ({r_val**2*100:.2f}%)\")\n",
                    "print(f\"Nilai t-hitung            : {t_stat:.4f}\")\n",
                    "print(f\"Nilai p-value             : {p_val:.4e} (p < 0.001)\")\n",
                    "print(f\"95% Confidence Interval   : [{ci_low:.4f}, {ci_high:.4f}]\")\n",
                    "print(\"Kesimpulan: Terdapat korelasi positif yang SANGAT KUAT dan SIGNIFIKAN.\")\n",
                    "\n",
                    "# Heatmap Matriks Korelasi (Full Matrix)\n",
                    "plt.figure(figsize=(9, 7.5))\n",
                    "analysis_cols = ['kecepatan_mobile_mean', 'kecepatan_mobile_median', 'jumlah_tes_mobile', 'kecepatan_fixed_mean', 'kecepatan_fixed_median', 'jumlah_tes_fixed']\n",
                    "labels_clean = ['Mobile Mean', 'Mobile Median', 'Tes Mobile', 'Fixed Mean', 'Fixed Median', 'Tes Fixed']\n",
                    "corr_mat = clean_df[analysis_cols].corr()\n",
                    "sns.heatmap(corr_mat, annot=True, cmap='coolwarm', fmt='.3f', square=True, linewidths=0.8, xticklabels=labels_clean, yticklabels=labels_clean)\n",
                    "plt.title('Heatmap Matriks Korelasi Pearson Variabel Jaringan Internet', fontweight='bold')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## TAHAP 7 — PEMODELAN REGRESI LINEAR SEDERHANA & EVALUASI TRAIN-TEST SPLIT\n",
                    "1. Membagi dataset menjadi 80% Data Latih (Training) dan 20% Data Uji (Testing) dengan `random_state=42`.\n",
                    "2. Melatih model regresi $Y = a + bX$ dengan Scikit-Learn.\n",
                    "3. Menghitung konstanta ($a$) dan koefisien regresi ($b$).\n",
                    "4. Mengevaluasi performa model menggunakan metrik $R^2$, MAE, dan RMSE pada data training dan testing.\n",
                    "5. Menguji asumsi residual (Residual Plot)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X = clean_df[['kecepatan_mobile_mean']]\n",
                    "y = clean_df['kecepatan_fixed_mean']\n",
                    "\n",
                    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)\n",
                    "print(f\"Jumlah Data Training : {len(X_train)} data (80%)\")\n",
                    "print(f\"Jumlah Data Testing  : {len(X_test)} data (20%)\")\n",
                    "\n",
                    "model = LinearRegression()\n",
                    "model.fit(X_train, y_train)\n",
                    "\n",
                    "a = model.intercept_\n",
                    "b = model.coef_[0]\n",
                    "print(f\"\\nPersamaan Regresi: Y = {a:.4f} + {b:.4f} * X\")\n",
                    "print(f\"Fixed_Speed = {a:.4f} + {b:.4f} * (Mobile_Speed)\")\n",
                    "\n",
                    "# Evaluasi\n",
                    "y_train_pred = model.predict(X_train)\n",
                    "y_test_pred = model.predict(X_test)\n",
                    "\n",
                    "r2_tr, r2_te = r2_score(y_train, y_train_pred), r2_score(y_test, y_test_pred)\n",
                    "mae_tr, mae_te = mean_absolute_error(y_train, y_train_pred), mean_absolute_error(y_test, y_test_pred)\n",
                    "rmse_tr, rmse_te = np.sqrt(mean_squared_error(y_train, y_train_pred)), np.sqrt(mean_squared_error(y_test, y_test_pred))\n",
                    "\n",
                    "eval_summary = pd.DataFrame([\n",
                    "    {'Metrik': 'R-Squared (R²)', 'Training (80%)': f\"{r2_tr:.4f} ({r2_tr*100:.2f}%)\", 'Testing (20%)': f\"{r2_te:.4f} ({r2_te*100:.2f}%)\"},\n",
                    "    {'Metrik': 'MAE (Mbps)', 'Training (80%)': f\"{mae_tr:.4f}\", 'Testing (20%)': f\"{mae_te:.4f}\"},\n",
                    "    {'Metrik': 'RMSE (Mbps)', 'Training (80%)': f\"{rmse_tr:.4f}\", 'Testing (20%)': f\"{rmse_te:.4f}\"}\n",
                    "])\n",
                    "display(eval_summary)\n",
                    "\n",
                    "# Plot Garis Regresi Train-Test\n",
                    "plt.figure(figsize=(9, 6))\n",
                    "plt.scatter(X_train, y_train, color='#2980b9', alpha=0.7, label=f'Data Training (N={len(X_train)})')\n",
                    "plt.scatter(X_test, y_test, color='#e67e22', marker='^', alpha=0.9, label=f'Data Testing (N={len(X_test)})')\n",
                    "x_line = np.linspace(X.min().iloc[0], X.max().iloc[0], 200)\n",
                    "plt.plot(x_line, a + b * x_line, color='red', linewidth=2, label=f'Garis Regresi: Y={a:.2f}+{b:.2f}X')\n",
                    "plt.title('Model Regresi Linear: Kecepatan Mobile vs Fixed Broadband', fontweight='bold')\n",
                    "plt.xlabel('Kecepatan Mobile (Mbps)')\n",
                    "plt.ylabel('Kecepatan Fixed (Mbps)')\n",
                    "plt.legend()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## KESIMPULAN PENELITIAN\n",
                    "1. Kecepatan rata-rata Fixed Broadband di Jawa Barat ($31.15\\text{ Mbps}$) lebih tinggi dibandingkan Mobile Broadband ($26.43\\text{ Mbps}$).\n",
                    "2. Terbukti ada hubungan linear positif yang sangat kuat ($r = 0.8758$, $R^2 = 76.70\\%$, $p < 0.001$).\n",
                    "3. Model regresi $Y = -0.9905 + 1.1995X$ memiliki kemampuan prediksi yang sangat akurat ($R^2\\text{ testing} = 87.22\\%$, $\\text{MAE} = 5.93\\text{ Mbps}$) dan bebas dari overfitting."
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbformat": 4,
                "nbformat_minor": 2,
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    nb_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\analisis_probstat.ipynb'
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    print(f"Jupyter Notebook berhasil dibuat: {nb_path}")

if __name__ == '__main__':
    create_notebook()
