# Global-Local Alignment Implementation Walkthrough

## Summary

Berhasil mengimplementasikan fitur **Global-Local Alignment** untuk model ITIN yang menggabungkan:
- **Local Alignment**: Interaksi region-word (existing)
- **Global Alignment**: Interaksi holistic image-sentence (NEW)

---

## Changes Made

### 1. New Modules in `itin_model.py`

#### `GlobalCrossModalAlignment` class
Modul untuk alignment cross-modal pada level global:
- Input: Global image features (512-dim dari ResNet18) + Sentence context (1024-dim dari BiGRU)
- Menggunakan **bilinear interaction** untuk menangkap hubungan multiplikatif
- Gating mechanism untuk mengontrol kontribusi fusion
- Output: Globally aligned features (1024-dim)

```python
class GlobalCrossModalAlignment(nn.Module):
    def __init__(self, img_dim, txt_dim, out_dim, dropout=0.1):
        self.img_proj = nn.Linear(img_dim, out_dim)
        self.txt_proj = nn.Linear(txt_dim, out_dim)
        self.bilinear = nn.Bilinear(out_dim, out_dim, out_dim)
        self.gate_fc = nn.Sequential(...)
```

#### `LocalGlobalFusion` class
Modul untuk menggabungkan local dan global alignment secara adaptif:
- Learnable attention untuk menentukan bobot local vs global
- Residual connection untuk menjaga informasi local
- Returns: fused features + alignment weights untuk visualization

```python
class LocalGlobalFusion(nn.Module):
    def forward(self, local_feat, global_feat):
        # Compute importance scores
        weights = softmax([local_score, global_score])
        # Adaptive combination
        fused = proj(weighted_local + weighted_global)
        return fused, weights  # weights for visualization
```

---

### 2. Updated `ITINConfig`

Tambahan parameter baru:
```python
use_global_alignment: bool = True      # Enable/disable global alignment
global_img_dim: int = 512              # ResNet18 feature dimension
```

---

### 3. Updated `ITINEmotionClassifier`

- Renamed `fuser` → `local_fuser` untuk clarity
- Added `global_aligner` (GlobalCrossModalAlignment)
- Added `local_global_fusion` (LocalGlobalFusion)
- Forward method now supports `return_alignment_weights` parameter

```python
def forward(self, region_feats, input_ids, attention_mask, image_tensor,
            return_alignment_weights=False):
    # Local alignment
    local_fused, _ = self.local_fuser(img_seq, txt_seq)
    
    # Global alignment (NEW)
    if self.cfg.use_global_alignment:
        global_fused = self.global_aligner(img_ctx, txt_ctx)
        fused, alignment_weights = self.local_global_fusion(local_fused, global_fused)
    
    if return_alignment_weights:
        return logits, alignment_weights
    return logits
```

---

### 4. Updated `predict.py`

#### Visualization Function
Fungsi baru `visualize_alignment_weights()` yang menghasilkan:
- Bar chart per sample (local vs global weights)
- Average distribution chart

Output disimpan ke `Dataset/Predict/alignment_weights.png`

#### Backward Compatibility
- Deteksi checkpoint lama tanpa global alignment
- Konversi key names (`fuser.*` → `local_fuser.*`)
- Load dengan `strict=False`

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        INPUT                                 │
│   Image [B, 3, 224, 224]          Text [B, T]               │
└──────────────┬────────────────────────┬─────────────────────┘
               │                        │
    ┌──────────▼──────────┐   ┌─────────▼─────────┐
    │ Faster R-CNN        │   │ BERT + BiGRU      │
    │ Region Features     │   │ Token Features    │
    │ [B, 36, 1024]       │   │ [B, T, 1024]      │
    └──────────┬──────────┘   └─────────┬─────────┘
               │                        │
               └────────────┬───────────┘
                           │
            ┌──────────────▼──────────────┐
            │   LOCAL ALIGNMENT           │
            │   (GatedFusionNew)          │
            │   Region ↔ Word             │
            └──────────────┬──────────────┘
                           │
                    local_fused [B, 1024]
                           │
    ┌──────────────────────┴──────────────────────┐
    │                                             │
    │   ┌─────────────────────────────────────┐   │
    │   │   GLOBAL ALIGNMENT (NEW)            │   │
    │   │   GlobalCrossModalAlignment         │   │
    │   │                                     │   │
    │   │   ResNet18 [B,512] ↔ Sentence [B,1024] │
    │   │           Bilinear + Gating         │   │
    │   │                                     │   │
    │   │         global_fused [B, 1024]      │   │
    │   └─────────────────┬───────────────────┘   │
    │                     │                       │
    └─────────────────────┼───────────────────────┘
                          │
           ┌──────────────▼──────────────┐
           │   LOCAL-GLOBAL FUSION       │
           │   Adaptive α × L + β × G    │
           │   α + β = 1 (softmax)       │
           └──────────────┬──────────────┘
                          │
                   fused [B, 1024]
                          │
           ┌──────────────▼──────────────┐
           │   CLASSIFICATION            │
           │   FC → Softmax              │
           └──────────────┬──────────────┘
                          │
                   Emotion Prediction
```

---

## Output Example

Saat menjalankan `python predict.py`, output akan menampilkan:

```
📷 sample1.png
   📝 Text: "Saya merasa senang hari ini..."
   🎯 Prediction: Happiness (87.3%)
   ⚖️ Alignment: Local=62.5% | Global=37.5%
   📊 Top-3: Happiness: 87.3% | Sadness: 12.7%
```

Dan file `alignment_weights.png` berisi visualisasi:
- Per-sample local vs global weight comparison
- Average alignment distribution

---

## Verification Results

```
Testing new modules...

1. GlobalCrossModalAlignment:
   Input: img=(4, 512), txt=(4, 1024)
   Output: (4, 1024)
   ✓ PASSED

2. LocalGlobalFusion:
   Input: local=(4, 1024), global=(4, 1024)
   Output: fused=(4, 1024), weights=(4, 2)
   ✓ PASSED

3. ITINConfig:
   use_global_alignment: True
   global_img_dim: 512
   ✓ PASSED

All module tests PASSED!
```

---

## Files Modified

| File | Changes |
|------|---------|
| [itin_model.py](file:///c:/Users/Asus/Desktop/TA/Program/itin_model.py) | Added `GlobalCrossModalAlignment`, `LocalGlobalFusion`, updated `ITINConfig` and `ITINEmotionClassifier` |
| [predict.py](file:///c:/Users/Asus/Desktop/TA/Program/predict.py) | Added visualization function, alignment weights output, backward compatibility |
| [docs/global_local_alignment_plan.md](file:///c:/Users/Asus/Desktop/TA/Program/docs/global_local_alignment_plan.md) | Implementation plan document |

---

## Next Steps

1. **Training**: Jalankan training dengan model baru:
   ```bash
   python train_itin.py --dataset_dir "./Dataset" --epochs 10
   ```

2. **Comparison**: Bandingkan akurasi model baru vs model lama

3. **Analysis**: Lihat visualisasi alignment weights untuk memahami kapan global alignment lebih dominan
