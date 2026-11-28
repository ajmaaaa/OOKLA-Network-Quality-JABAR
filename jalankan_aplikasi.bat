@echo off
title Aplikasi Prediksi Kualitas Jaringan Internet - Jawa Barat
color 0A
echo ===============================================================================
echo   APLIKASI PREDIKSI KUALITAS JARINGAN INTERNET JAWA BARAT
echo   Mata Kuliah : Probabilitas dan Statistika (INF12107) - Teknik Informatika
echo   Dataset     : Ookla Speedtest Admin 2 Annual (216 Observasi)
echo ===============================================================================
echo.
echo Sedang membuka server aplikasi Streamlit di browser default Anda...
echo Silakan tunggu beberapa saat. Tekan Ctrl+C di jendela ini jika ingin menutup.
echo.
cd /d "%~dp0"
python -m streamlit run app.py
pause
