# Perhitungan Skor Akhir Region — Persamaan (2)

**Gambar sampel**: `101-1Q-181-F-S.jpg`  
**Parameter**: α = 0.7, β = 5.0  
**Formula**: $S_r = \alpha \cdot R_{ink} + (1 - \alpha) \cdot \min(1.0,\ R_{area} \times \beta)$

| Region ke- | $R_{ink}$ | $R_{area}$ | $\alpha \cdot R_{ink}$ | $\min(1.0,\ R_{area} \times \beta)$ | $(1-\alpha) \cdot \min(1.0,\ R_{area} \times \beta)$ | $S_r$ (Hasil Akhir) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ![Region 1](region_01.png) | 0.6880 | 0.0142 | 0.4816 | 0.0709 | 0.0213 | **0.5029** |
| ![Region 2](region_02.png) | 0.6609 | 0.0195 | 0.4626 | 0.0974 | 0.0292 | **0.4918** |
| ![Region 3](region_03.png) | 0.6798 | 0.0045 | 0.4758 | 0.0227 | 0.0068 | **0.4826** |
| ![Region 4](region_04.png) | 0.6448 | 0.0057 | 0.4513 | 0.0283 | 0.0085 | **0.4598** |
| ![Region 5](region_05.png) | 0.2287 | 0.1851 | 0.1601 | 0.9254 | 0.2776 | **0.4377** |
| ![Region 6](region_06.png) | 0.5339 | 0.0053 | 0.3738 | 0.0266 | 0.0080 | **0.3817** |
| ![Region 7](region_07.png) | 0.5230 | 0.0063 | 0.3661 | 0.0317 | 0.0095 | **0.3756** |
| ![Region 8](region_08.png) | 0.5179 | 0.0042 | 0.3625 | 0.0211 | 0.0063 | **0.3689** |
| ![Region 9](region_09.png) | 0.5088 | 0.0037 | 0.3561 | 0.0185 | 0.0055 | **0.3617** |
| ![Region 10](region_10.png) | 0.4923 | 0.0056 | 0.3446 | 0.0281 | 0.0084 | **0.3530** |

> Keterangan: Region diurutkan berdasarkan nilai $S_r$ dari tertinggi ke terendah.
> α = 0.7 (bobot ink ratio), β = 5.0 (faktor normalisasi area)