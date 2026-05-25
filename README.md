# KNN DDoS Detection — Streamlit Application

Aplikasi berbasis web untuk mendeteksi serangan DDoS pada traffic jaringan
menggunakan algoritma K-Nearest Neighbors (KNN) dengan tampilan dark elegant.

---

## Struktur Folder

```
ddos_knn_app/
├── app.py                                          # Aplikasi utama Streamlit
├── requirements.txt                                # Daftar dependensi Python
├── README.md                                       # Dokumentasi ini
└── Friday-WorkingHours-Afternoon-DDos_pcap_ISCX.csv   # Contoh dataset (opsional)
```

---

## Persyaratan Sistem

- Python 3.9 atau lebih baru
- pip (Python package manager)
- Koneksi internet (untuk mengunduh font Google Fonts saat pertama kali diakses)

---

## Cara Menjalankan

### 1. Clone atau ekstrak project

Ekstrak file ZIP ini ke folder pilihan Anda, lalu masuk ke direktori project:

```bash
cd ddos_knn_app
```

### 2. Buat virtual environment (direkomendasikan)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan otomatis terbuka di browser pada alamat:

```
http://localhost:8501
```

---

## Cara Menggunakan Aplikasi

### Halaman Dashboard
Menampilkan ringkasan keseluruhan: total data, jumlah traffic Normal dan DDoS,
akurasi model, serta grafik distribusi data. Diperbarui otomatis setelah
dataset di-upload dan model dilatih.

### Halaman Dataset
1. Klik area upload atau seret file CSV/XLSX ke dalamnya.
2. Dataset yang valid harus memiliki kolom numerik sebagai fitur dan
   kolom `Label` dengan nilai `0` (Normal) atau `1` (DDoS).
3. Setelah upload berhasil, tabel preview dan statistik deskriptif
   akan ditampilkan.

### Halaman Training Model
1. Atur konfigurasi model:
   - **K Neighbors** — jumlah tetangga terdekat (disarankan nilai ganjil)
   - **Test Set Size** — proporsi data untuk evaluasi (10%–40%)
   - **Distance Metric** — euclidean, manhattan, atau minkowski
   - **Weight Function** — uniform atau distance
2. Klik tombol **Run KNN Training**.
3. Hasil akurasi, precision, dan recall ditampilkan setelah proses selesai.

### Halaman Detection Result
Menampilkan hasil lengkap setelah model dilatih:
- Status deteksi (Normal Traffic / DDoS Attack Detected)
- Metrik performa model
- Pie chart distribusi prediksi
- Bar chart perbandingan Actual vs Predicted
- Confusion matrix heatmap
- Tabel prediksi dengan filter (All / Normal / DDoS / Incorrect only)

---

## Format Dataset

Dataset harus berformat CSV atau XLSX dengan ketentuan berikut:

| Kolom        | Tipe    | Keterangan                        |
|--------------|---------|-----------------------------------|
| Fitur 1..N   | Numerik | Fitur traffic jaringan            |
| Label        | Integer | 0 = Normal Traffic, 1 = DDoS      |

Dataset contoh yang disertakan (`Friday-WorkingHours-Afternoon-DDos_pcap_ISCX.csv`)
berasal dari dataset CICIDS2017 dengan 40.000 records dan 80 fitur jaringan.

---

## Teknologi yang Digunakan

| Library       | Versi Minimum | Fungsi                              |
|---------------|---------------|-------------------------------------|
| Streamlit     | 1.32.0        | Framework aplikasi web interaktif   |
| scikit-learn  | 1.4.0         | Algoritma KNN dan evaluasi model    |
| pandas        | 2.1.0         | Manipulasi dan analisis data        |
| numpy         | 1.26.0        | Komputasi numerik                   |
| plotly        | 5.19.0        | Visualisasi grafik interaktif       |
| openpyxl      | 3.1.0         | Dukungan baca file XLSX             |

---

## Troubleshooting

**Port sudah digunakan:**
```bash
streamlit run app.py --server.port 8502
```

**Module not found:**
Pastikan virtual environment sudah aktif sebelum menjalankan aplikasi.
```bash
pip install -r requirements.txt
```

**Dataset gagal di-upload:**
Periksa bahwa file memiliki kolom `Label` dengan nilai 0 dan 1.
Hapus baris yang mengandung nilai kosong (NaN) atau infinite sebelum upload.

**Aplikasi lambat saat training:**
Dataset besar dengan KNN memerlukan waktu lebih lama karena KNN
menghitung jarak ke seluruh data training. Kurangi ukuran dataset
atau gunakan nilai K yang lebih kecil untuk mempercepat proses.

---

## Lisensi

Project ini dibuat untuk keperluan akademik dan demonstrasi implementasi
KNN dalam deteksi serangan DDoS pada jaringan komputer.
