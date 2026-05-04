## ITIN-Terbaik saat ini

```powershell
python train_itin.py `
  --epochs 29 `
  --batch_size 16 `
  --lr 1e-4 `
  --weight_decay 1e-5 `
  --dropout 0.2 `
  --val_ratio 0.15 `
  --freeze_bert `
  --use_va `
  --va_proj_dim 64 `
  --k_regions 36 `
  --img_dim 2048 `
  --feature_mode bbox `
  --seed 42 `
  --error_gallery_max 16 `
  --error_gallery_cols 4
```