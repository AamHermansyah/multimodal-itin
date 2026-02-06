# ITIN Multimodal Emotion Classifier

Dokumen ini berisi urutan instruksi yang benar untuk menjalankan pipeline end-to-end.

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
