# Perhitungan Transformasi Z-Score — Persamaan (18)

**Statistik himpunan latih KIDO**: μ_V = 3.0620 (σ_V = 0.9848) | μ_A = 3.4697 (σ_A = 0.2642)  
**Formula**: $Z = \frac{x - \mu}{\sigma}$  
**Threshold**: Z ≥ 0.5 → *High* | Z ≤ -0.5 → *Low* | lainnya → *Mid*

| No | Teks Refleksi | $V$ | $Z_V = \frac{V - \mu_V}{\sigma_V}$ | Level $V$ | $A$ | $Z_A = \frac{A - \mu_A}{\sigma_A}$ | Level $A$ | Label Emosi |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | "Ali was bored at home and Cem was very upset because..." | 2.3416 | -0.732 | *Low* | 3.2255 | -0.924 | *Low* | **Depressed** |
| 2 | "It hurts me so much to harm nature" | 2.0270 | -1.051 | *Low* | 3.7085 | +0.904 | *High* | **Tense** |
| 3 | "I am so unhappy" | 1.6841 | -1.399 | *Low* | 3.9638 | +1.870 | *High* | **Tense** |
| 4 | "I am so sad and got mad" | 1.6962 | -1.387 | *Low* | 3.7532 | +1.073 | *High* | **Tense** |
| 5 | "What makes me miserable is outside my friends do not..." | 2.1292 | -0.947 | *Low* | 3.3684 | -0.383 | *Mid* | **Sad** |
| 6 | "Happiness is family for me" | 4.0577 | +1.011 | *High* | 3.6043 | +0.510 | *High* | **Excited** |
| 7 | "Eating ice cream makes me happy" | 4.2914 | +1.248 | *High* | 3.7558 | +1.083 | *High* | **Excited** |
| 8 | "Happiness is for me, I feel like I am flying like bi..." | 4.2194 | +1.175 | *High* | 3.7778 | +1.166 | *High* | **Excited** |
| 9 | "Happiness for me is going to space with a space rock..." | 3.8835 | +0.834 | *High* | 3.6115 | +0.537 | *High* | **Excited** |
| 10 | "While I was drawing the picture of happiness, I thou..." | 3.7557 | +0.704 | *High* | 3.4525 | -0.065 | *Mid* | **Happy** |

> Keterangan: V = Valence, A = Arousal (skala 1–5). Z-Score dihitung menggunakan statistik populasi himpunan latih KIDO (N=9.228).