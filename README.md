# Everyday Object Detection dengan YOLO11n

Prototipe deteksi objek ringan (*lightweight*) untuk mengenali 3 barang pribadi yang sering hilang atau tercecer: **`charging_cable`**, **`eyeglasses`**, dan **`key`**. Model dilatih menggunakan `yolo11n.pt` (Ultralytics) dengan fokus pada keseimbangan antara ukuran model kecil, kecepatan inferensi tinggi, dan alur kerja *end-to-end* yang rapi.

### Highlight
* **Ukuran model ringan:** `best.pt` (~5,5 MB)
* **Inferensi cepat:** `3.5 ms` per gambar saat validasi akhir `train-3` (`6.3 ms` pada evaluasi ulang `val-3`) di GPU Tesla T4
* **Performa keseluruhan (`best.pt`):** mAP50 **`0.788`** (`0.789` di `val-3`) dan mAP50-95 **`0.444`**

![Contoh Prediksi Validasi](val_batch0_pred.jpg)

---

## Dataset & Konfigurasi Training

* **Sumber dataset:** Roboflow
* **Kelas (3):** `charging_cable`, `eyeglasses`, `key`
* **Jumlah data:** 189 gambar *train* dan 54 gambar *val* (57 *instance* total, 0 *background images*)
* **Model dasar:** `yolo11n.pt`
* **Parameter & jalannya training (`train-3`):**
  * Durasi: ~6,5 menit (`0,109` jam) di Tesla T4 (Google Colab)
  * *Early stopping*: berhenti di epoch 120 (`patience=25`), bobot terbaik dipilih dari **epoch 95** (`mAP50=0.792`, `mAP50-95=0.445` pada log training)
  * Augmentasi terkait: `close_mosaic=10`, `erasing=0.1`
* **Environment:** `ultralytics==8.4.266`, `torch==2.14.1+cu130`
* **Keamanan API key:** Diambil melalui Colab Secrets (`userdata.get("ROBOFLOW_API_KEY")`), tidak ditulis langsung di dalam kode.

---

## Hasil Evaluasi (`best.pt` — Epoch 95)

Hasil evaluasi akhir pada split validasi (`train-3`):

| Kelas | Gambar | Instance | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **all** | 54 | 57 | 0.763 | 0.735 | 0.788 | 0.444 |
| `charging_cable` | 15 | 15 | 0.791 | 0.759 | 0.899 | 0.588 |
| `eyeglasses` | 21 | 22 | 0.753 | 0.545 | 0.595 | 0.295 |
| `key` | 18 | 20 | 0.746 | 0.900 | 0.871 | 0.448 |

*(Verifikasi ulang dengan `model.val()` di `val-3` menghasilkan angka yang hampir identik: `all` mAP50 `0.789`, mAP50-95 `0.444`.)*

### Visualisasi Evaluasi

**Perbandingan Label Asli (Ground Truth)**
![Ground Truth Validasi](val_batch0_labels.jpg)

**Kurva Loss & Metrik per Epoch**
![Results](results.svg)

**Confusion Matrix (Normalized & Jumlah)**
![Confusion Matrix Normalized](confusion_matrix_normalized.svg)
![Confusion Matrix](confusion_matrix.svg)

**Kurva F1**
![F1 Curve](BoxF1_curve.svg)

---

## Analisis Error & Keterbatasan

* **Bottleneck utama ada di `eyeglasses`:** Precision cukup baik (`0.753`), namun Recall hanya `0.545` (mAP50-95 `0.295`), sehingga hampir separuh objek kacamata masih terlewat. Objek berbingkai tipis dan reflektif dengan data latih terbatas menjadi tantangan utama.
* **Ketepatan *bounding box* pada `key`:** Model sangat mudah mendeteksi keberadaan kunci (Recall `0.900`, mAP50 `0.871`), tetapi terdapat selisih `0.423` poin menuju mAP50-95 (`0.448`)—lebih lebar dibanding `charging_cable` (`0.311`). Artinya lokasi objek terdeteksi, namun batas *bounding box*-nya masih kurang rapat.
* **Indikasi *overfitting* setelah epoch 95:** Sempat terjadi puncak mAP50 sesaat di epoch 100 (`0.802`), namun mAP50-95 turun (`0.422`). Setelah `close_mosaic=10` aktif di 10 epoch terakhir, *train loss* turun tajam (`box_loss` `0.8038` → `0.6313`, `cls_loss` `0.716` → `0.4614`) sementara mAP50 validasi menurun ke `0.764` pada epoch 120.
* **Keterbatasan data evaluasi:** Dataset belum menyertakan *background images* (gambar negatif tanpa objek target) yang berperan menjaga Precision, dan evaluasi akhir masih menggunakan split `valid` (54 gambar).

---

## Rencana Pengembangan Selanjutnya

* Menambahkan variasi foto `eyeglasses` (sudut miring, frame tipis/transparan, kondisi terlipat, latar ramai, pencahayaan berbeda) serta menyisipkan *background images* tanpa label.
* Membandingkan nilai `erasing=0.0` terhadap `erasing=0.1` agar bagian objek yang tipis tidak terpotong acak saat augmentasi.
* Menguji kapasitas model yang lebih besar (`yolo11s.pt`) atau resolusi lebih tinggi (`imgsz=800`) sambil mengontrol risiko *overfitting*.
* Melakukan evaluasi akhir pada `split="test"` yang terpisah dari proses pemilihan bobot terbaik.

---

## Struktur Repositori

```text
everyday-object-detection-yolo11n/
├── Group1_FineTuning_YOLO11_fixed.ipynb  # Notebook training & evaluasi
├── best.pt                               # Bobot model terbaik (epoch 95, ~5,5 MB)
├── val_batch0_pred.jpg                   # Contoh hasil prediksi validasi
├── val_batch0_labels.jpg                 # Label asli batch validasi
├── results.svg                           # Kurva loss & mAP
├── confusion_matrix_normalized.svg       # Confusion matrix (proporsi)
├── confusion_matrix.svg                  # Confusion matrix (jumlah)
├── BoxF1_curve.svg                       # Kurva F1
├── requirements.txt                      # Dependensi utama
└── README.md
```

---

## Cara Menjalankan Inferensi Cepat

```bash
pip install -r requirements.txt
```

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict(source="path/ke/gambar.jpg", save=True)
```
