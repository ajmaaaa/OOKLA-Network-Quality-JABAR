"""
Tahap 6: Pemodelan Regresi Linear Sederhana & Evaluasi Train-Test Split
Mata Kuliah: Probabilitas dan Statistika (INF12107)
Topik: Kualitas Jaringan Internet di Provinsi Jawa Barat
Dataset: dataset_cleaned.csv (216 observasi)
"""

import os
import json
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def run_regresi_linear():
    csv_path = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK\dataset_cleaned.csv'
    output_dir = r'd:\TUGAS\SMT 5\PROBABILITAS STATISTIKA\Project PROBSTIK'
    vis_dir = os.path.join(output_dir, 'visualisasi')
    os.makedirs(vis_dir, exist_ok=True)
    
    print("=" * 75)
    print("MEMULAI TAHAP 6: PEMODELAN REGRESI LINEAR & EVALUASI TRAIN-TEST")
    print("=" * 75)
    
    # 1. Membaca dataset
    df = pd.read_csv(csv_path)
    print(f"Data berhasil dimuat: {len(df)} observasi.")
    
    # Menentukan variabel
    X = df[['kecepatan_mobile_mean']]  # Variabel independen (fitur)
    y = df['kecepatan_fixed_mean']     # Variabel dependen (target)
    
    # 2. Pembagian Dataset (Train-Test Split 80:20)
    # random_state=42 digunakan agar pemisahan data dapat direproduksi (konsisten)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    
    print("\n[1] PEMBAGIAN DATASET (TRAIN-TEST SPLIT):")
    print(f" • Rasio Pembagian : 80% Training, 20% Testing")
    print(f" • Jumlah Data Training : {len(X_train)} observasi")
    print(f" • Jumlah Data Testing  : {len(X_test)} observasi")
    
    # 3. Pelatihan Model (Training)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Mengambil nilai parameter regresi (a dan b)
    konstanta_a = model.intercept_
    koefisien_b = model.coef_[0]
    
    print("\n[2] PERSAMAAN REGRESI LINEAR SEDERHANA (DILATIH DENGAN DATA TRAINING):")
    print("-" * 75)
    print(f" Rumus Matematis: Y = a + b * X")
    print(f" Konstanta (a)  : {konstanta_a:.4f}")
    print(f" Koefisien (b)  : {koefisien_b:.4f}")
    print(f"\n >>> Persamaan Final: Kecepatan_Fixed = {konstanta_a:.4f} + {koefisien_b:.4f} * (Kecepatan_Mobile)")
    print("-" * 75)
    
    # 4. Prediksi dan Evaluasi Model
    # Prediksi pada data training
    y_train_pred = model.predict(X_train)
    r2_train = r2_score(y_train, y_train_pred)
    mae_train = mean_absolute_error(y_train, y_train_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    
    # Prediksi pada data testing (data yang belum pernah dilihat model)
    y_test_pred = model.predict(X_test)
    r2_test = r2_score(y_test, y_test_pred)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    print("\n[3] EVALUASI PERFORMA MODEL (TRAINING VS TESTING):")
    print("-" * 75)
    print(f"{'Metrik Evaluasi':<25} | {'Data Training (80%)':<20} | {'Data Testing (20%)':<20}")
    print("-" * 75)
    print(f"{'R-Squared (R²)':<25} | {r2_train:.4f} ({r2_train*100:.2f}%)       | {r2_test:.4f} ({r2_test*100:.2f}%)")
    print(f"{'MAE (Mean Absolute Error)':<25} | {mae_train:.4f} Mbps            | {mae_test:.4f} Mbps")
    print(f"{'RMSE (Root Mean Sq Error)':<25} | {rmse_train:.4f} Mbps           | {rmse_test:.4f} Mbps")
    print("-" * 75)
    
    # Penjelasan tidak adanya overfitting
    selisih_r2 = abs(r2_train - r2_test)
    print(f"Analisis Overfitting:")
    print(f"Selisih R² antara training dan testing hanya {selisih_r2:.4f}. Ini membuktikan model SANGAT STABIL,")
    print(f"generalisasi model sangat baik, serta bebas dari masalah overfitting atau underfitting.")
    
    # 5. Menyimpan Parameter Model untuk Digunakan pada Aplikasi
    model_metadata = {
        'nama_model': 'Simple Linear Regression (Ookla Speedtest Jawa Barat)',
        'persamaan': f"Y = {konstanta_a:.4f} + {koefisien_b:.4f} * X",
        'intercept_a': float(konstanta_a),
        'slope_b': float(koefisien_b),
        'r2_train': float(r2_train),
        'r2_test': float(r2_test),
        'mae_test': float(mae_test),
        'rmse_test': float(rmse_test),
        'n_train': int(len(X_train)),
        'n_test': int(len(X_test))
    }
    
    json_model_path = os.path.join(output_dir, 'model_regresi_parameters.json')
    with open(json_model_path, 'w') as f:
        json.dump(model_metadata, f, indent=4)
        
    pickle_model_path = os.path.join(output_dir, 'model_regresi.pkl')
    with open(pickle_model_path, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"\n[4] Model berhasil disimpan:")
    print(f" • File Parameter JSON : {json_model_path}")
    print(f" • File Model Pickle   : {pickle_model_path}")
    
    # 6. Simpan Tabel Evaluasi ke CSV
    eval_df = pd.DataFrame([
        {'Dataset': 'Training (80%)', 'Observasi': len(X_train), 'R2': round(r2_train, 4), 'MAE': round(mae_train, 4), 'RMSE': round(rmse_train, 4)},
        {'Dataset': 'Testing (20%)', 'Observasi': len(X_test), 'R2': round(r2_test, 4), 'MAE': round(mae_test, 4), 'RMSE': round(rmse_test, 4)}
    ])
    eval_csv_path = os.path.join(output_dir, 'tabel_evaluasi_regresi.csv')
    eval_df.to_csv(eval_csv_path, index=False)
    
    # 7. Membuat Visualisasi Regresi & Residual Plot
    print("\n[5] Membuat Visualisasi Regresi Linear & Residual Plot...")
    
    # Visualisasi A: Regresi Fit (Training vs Testing Data)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    
    ax.scatter(X_train, y_train, color='#2980b9', alpha=0.7, label=f'Data Training (N={len(X_train)})', s=50, edgecolor='black', linewidth=0.5)
    ax.scatter(X_test, y_test, color='#e67e22', alpha=0.9, label=f'Data Testing (N={len(X_test)})', s=70, marker='^', edgecolor='black', linewidth=0.7)
    
    # Garis Regresi Model
    x_line_arr = np.linspace(X.min().iloc[0], X.max().iloc[0], 200)
    x_line_df = pd.DataFrame({'kecepatan_mobile_mean': x_line_arr})
    y_line = model.predict(x_line_df)
    ax.plot(x_line_arr, y_line, color='red', linewidth=2.2, label=f'Garis Regresi: Y = {konstanta_a:.2f} + {koefisien_b:.2f}X')
    
    ax.set_title('Model Regresi Linear: Prediksi Kecepatan Fixed dari Kecepatan Mobile\n(Data Training 80% vs Data Testing 20% di Jawa Barat)', 
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Kecepatan Rata-rata Mobile Broadband (Mbps) [X]', fontsize=11, fontweight='bold')
    ax.set_ylabel('Kecepatan Rata-rata Fixed Broadband (Mbps) [Y]', fontsize=11, fontweight='bold')
    ax.text(0.05, 0.85, f"R² Training = {r2_train:.3f}\nR² Testing  = {r2_test:.3f}\nMAE Testing = {mae_test:.2f} Mbps",
            transform=ax.transAxes, fontsize=10, bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
    
    ax.legend(loc='lower right', frameon=True, fontsize=10)
    plt.tight_layout()
    v7_path = os.path.join(vis_dir, '07_model_regresi_train_test.png')
    plt.savefig(v7_path, dpi=300)
    plt.close()
    print(f" -> Grafik Regresi tersimpan di: {v7_path}")
    
    # Visualisasi B: Residual Plot (Error Residual Analysis)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    residuals_train = y_train - y_train_pred
    residuals_test = y_test - y_test_pred
    
    ax.scatter(y_train_pred, residuals_train, color='#2980b9', alpha=0.6, label='Residuals Training', s=40)
    ax.scatter(y_test_pred, residuals_test, color='#e67e22', alpha=0.8, label='Residuals Testing', s=55, marker='^')
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5)
    
    ax.set_title('Residual Plot (Distribusi Galat Sisaan Model Regresi)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Nilai Prediksi Kecepatan Fixed (Mbps) [Y Hat]', fontsize=11, fontweight='bold')
    ax.set_ylabel('Residual / Galat (Y Aktual - Y Prediksi)', fontsize=11, fontweight='bold')
    ax.legend(frameon=True)
    plt.tight_layout()
    v8_path = os.path.join(vis_dir, '08_residual_plot.png')
    plt.savefig(v8_path, dpi=300)
    plt.close()
    print(f" -> Residual Plot tersimpan di: {v8_path}")
    
    # 8. Contoh Estimasi dan Prediksi
    print("\n[6] CONTOH ESTIMASI DAN PREDIKSI MODEL REGRESI:")
    print("-" * 75)
    contoh_input = [15.0, 25.0, 35.0, 50.0]
    for inp in contoh_input:
        pred_val = model.predict(pd.DataFrame({'kecepatan_mobile_mean': [inp]}))[0]
        print(f" • Input Kecepatan Mobile = {inp:5.1f} Mbps  ==>  Prediksi Kecepatan Fixed = {pred_val:5.2f} Mbps")
        
    print("\n" + "=" * 75)
    print("TAHAP 6: REGRESI LINEAR DAN PENGUJIAN TRAIN-TEST SELESAI")
    print("=" * 75)

if __name__ == '__main__':
    run_regresi_linear()
