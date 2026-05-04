# ITIN Multimodal Emotion Classifier — Pipeline Full Model (Skenario 6)

Dokumen ini berisi urutan instruksi untuk menjalankan pipeline Full Model (Skenario 6).

> **Ablation Study Skenario 1 (Baseline):** lihat `Docs/Instructions_Ablation_Skenario_1.md`

Catatan PowerShell: gunakan backtick `` ` `` di akhir baris jika ingin multi-line.

## 1) Aktivasi Environment
```powershell
venv\Scripts\activate
```

## 2) Install PyTorch CUDA
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 3) Install Dependencies
```powershell
pip install -r requirements.txt
```

## 4) Extract Region Features (Ink-BBox)

### 4.1 Full Extraction (tuning yang dipakai sekarang)
```powershell
python extract_regions.py --dataset_dir "./Dataset" --backbone resnet50 --k 36 `
  --min_area 350 --dilate 7 --close_iter 2 --open_iter 0 --merge_iou 0.25 `
  --binarize adaptive --viz --viz_samples 20 --viz_masks --overwrite
```

### 4.2 Test 50 Gambar (opsional, untuk inspeksi cepat)
```powershell
python extract_regions.py --dataset_dir "./Dataset" --backbone resnet50 --k 36 `
  --min_area 350 --dilate 7 --close_iter 2 --open_iter 0 --merge_iou 0.25 `
  --binarize adaptive --viz --viz_samples 20 --viz_masks --max_images 50 --shuffle --overwrite
```

## 5) Train VA Regressor (EmoBank)
```powershell
python train_va_regressor.py --epochs 10 --batch_size 16 --loss_type ccc_mse --ccc_weight 0.5
```

## 5.1) Plot Training Curves VA (setelah training selesai)

### 5.1.1 Grafik Lengkap (6-panel + semua grafik individual)
```powershell
python plot_va_curves.py
```

### 5.1.2 Hanya Grafik 6-panel Utama (lebih cepat, untuk BAB 4)
```powershell
python plot_va_curves.py --full_only
```

### 5.1.3 Resolusi Tinggi untuk Publikasi (DPI 300)
```powershell
python plot_va_curves.py --dpi 300
```

### 5.1.4 Output ke Folder Berbeda
```powershell
python plot_va_curves.py --dpi 300 --out_dir "./Dataset/Results"
```

**Output:**
- `va_training_full.png` — Grafik 6-panel komprehensif (Train Loss, RMSE, CCC, Pearson, Spearman, MSE per dimensi)
- `va_training_ccc.png` — Grafik CCC Valence & Arousal (metrik utama)
- `va_training_loss.png`, `va_training_mse.png`, `va_training_rmse.png`, `va_training_pearson.png`, `va_training_spearman.png`
- `va_training_full.md` — Tabel data numerik lengkap per epoch

## 6) Extract VA Features dari Teks Dataset
```powershell
python extract_va.py --dataset_dir "./Dataset" --va_model_dir "./Dataset/Checkpoints/va_regressor"
```

## 7) Train ITIN Model

### 7.1 Training Standard (baseline)
```powershell
python train_itin.py --epochs 20 --batch_size 16 --use_va `
  --k_regions 36 --img_dim 2048 --feature_mode bbox `
  --error_gallery_max 16 --error_gallery_cols 4
```

### 7.2 Fine Tuning (lebih optimal)
```powershell
python train_itin.py --epochs 30 --batch_size 16 --lr 3e-4 --weight_decay 1e-4 `
  --dropout 0.2 --val_ratio 0.2 --freeze_bert --use_va `
  --k_regions 36 --img_dim 2048 --feature_mode bbox `
  --error_gallery_max 16 --error_gallery_cols 4
```

## 8) Prediction
```powershell
python predict.py --viz --viz_dir "./Dataset/Predict/Visuals" --viz_samples 12 `
  --va_model_dir "./Dataset/Checkpoints/va_regressor" --va_stats "./Dataset/VA/va_summary.json" `
  --backbone resnet50 --k 36
```

---

## 9) Menjalankan FastAPI Server (untuk Frontend)

### 9.1 Install Dependency FastAPI
```powershell
pip install fastapi uvicorn[standard] python-multipart jinja2
```

### 9.2 Jalankan Server
```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Atau jalankan langsung:
```powershell
python main.py
```

### 9.3 Akses
- **Web UI (halaman utama):** http://localhost:8000/
- **Swagger UI (interaktif):** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **Prediction Endpoint:** `POST http://localhost:8000/predict`

### 9.4 Contoh Request (curl)
```powershell
curl -X POST "http://localhost:8000/predict" `
  -F "image=@./Dataset/Predict/Images/1.png" `
  -F "text=I feel so happy today"
```

### 9.5 Contoh Response
```json
{
  "prediction": "Happy",
  "confidence": 0.8523,
  "probabilities": {
    "Happy": 0.8523,
    "Sad": 0.0712,
    "Angry": 0.0401,
    "Neutral": 0.0364
  },
  "inference_time_s": 1.234,
  "va": {
    "valence": 0.7123,
    "arousal": 0.3456
  },
  "va_emotion_8": "Happy"
}
```
