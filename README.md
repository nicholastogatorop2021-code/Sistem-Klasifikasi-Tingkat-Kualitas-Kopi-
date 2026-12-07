# Sistem Klasifikasi Tingkat Kualitas Kopi Berdasarkan Karakteristik Biji Menggunakan Algoritma Decision Tree

Proyek sistem klasifikasi tingkat kualitas biji kopi (`Grade 1 (Specialty)`, `Grade 2 (Premium)`, `Grade 3 (Commercial)`, dan `Tidak Layak (Reject)`) menggunakan algoritma **Decision Tree** dengan tampilan antarmuka modern bertema *Specialty Coffee Roastery*.

## Fitur Utama
- **Hero Banner & 4 Kartu KPI** (Akurasi Model, Jumlah Dataset Latih, Atribut Biji, dan Kelas Mutu)
- **Scan Kamera Biji Kopi & Upload Foto** dengan ekstraksi fitur citra otomatis
- **Input Manual Parameter** fisik dan cita rasa biji kopi
- **Klasifikasi Batch CSV** (`uji_30_sampel_kopi.csv`) + unduh hasil `.csv`
- **Visualisasi Pohon Keputusan, Confusion Matrix, & Feature Importance**
- **Riwayat Pengujian Sesi** lengkap dengan tombol Export CSV & Hapus Riwayat

## Cara Menjalankan

```bash
py -m pip install -r requirements.txt
py -m streamlit run app_kualitas_kopi.py
```
