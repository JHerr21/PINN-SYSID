# H1 analysis: sweep_seed0_20261128-171138

960 fits; mean relative error of A, B; converged = mean relative error < 10%. Intervals: bootstrap 95% CI on means (2000 resamples), Wilson on rates. Runtime: PINN on GPU, UKF on CPU (not the same hardware).

## PINN vs UKF: paired Wilcoxon signed-rank, Holm-corrected over all cell x regime tests

| Cell | Regime | n | PINN median | UKF median | Median diff (PINN - UKF) | p | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|---|
| Nominal (10 s, 10 dB, 1 rec, ±25%) | healthy | 10 | 13.9% | 1.2% | +11.95 pts | 0.002 | 0.043 | UKF lower error |
| Nominal (10 s, 10 dB, 1 rec, ±25%) | seizure | 30 | 4.8% | 1.9% | +2.86 pts | 0.04 | 0.19 | no difference |
| Duration 2 s | healthy | 10 | 13.2% | 2.7% | +11.55 pts | 0.002 | 0.043 | UKF lower error |
| Duration 2 s | seizure | 30 | 5.1% | 1.7% | +2.45 pts | 0.0032 | 0.045 | UKF lower error |
| Duration 5 s | healthy | 10 | 13.8% | 1.7% | +12.28 pts | 0.002 | 0.043 | UKF lower error |
| Duration 5 s | seizure | 30 | 5.0% | 1.5% | +1.59 pts | 0.0043 | 0.052 | no difference |
| Duration 20 s | healthy | 10 | 13.9% | 1.8% | +12.56 pts | 0.002 | 0.043 | UKF lower error |
| Duration 20 s | seizure | 30 | 5.2% | 1.6% | +2.68 pts | 0.029 | 0.19 | no difference |
| SNR 20 dB | healthy | 10 | 13.9% | 2.2% | +11.67 pts | 0.0039 | 0.051 | no difference |
| SNR 20 dB | seizure | 30 | 5.2% | 1.2% | +3.49 pts | 0.0093 | 0.1 | no difference |
| SNR 5 dB | healthy | 10 | 14.0% | 2.4% | +11.12 pts | 0.002 | 0.043 | UKF lower error |
| SNR 5 dB | seizure | 30 | 5.0% | 2.3% | +2.52 pts | 0.036 | 0.19 | no difference |
| SNR 0 dB | healthy | 10 | 15.6% | 4.9% | +11.41 pts | 0.0098 | 0.1 | no difference |
| SNR 0 dB | seizure | 30 | 7.2% | 2.7% | +3.74 pts | 0.00015 | 0.0035 | UKF lower error |
| Start ±10% | healthy | 10 | 2.3% | 1.1% | +1.18 pts | 0.11 | 0.21 | no difference |
| Start ±10% | seizure | 30 | 1.5% | 1.8% | -0.10 pts | 0.34 | 0.34 | no difference |
| Start ±50% | healthy | 10 | 44.0% | 1.2% | +41.99 pts | 0.002 | 0.043 | UKF lower error |
| Start ±50% | seizure | 30 | 44.6% | 1.9% | +42.24 pts | 6.1e-08 | 1.5e-06 | UKF lower error |
| 3 records | healthy | 10 | 13.9% | 1.7% | +10.94 pts | 0.002 | 0.043 | UKF lower error |
| 3 records | seizure | 30 | 5.3% | 1.3% | +2.85 pts | 0.011 | 0.1 | no difference |
| 5 records | healthy | 10 | 13.8% | 1.8% | +12.21 pts | 0.002 | 0.043 | UKF lower error |
| 5 records | seizure | 30 | 4.8% | 1.6% | +2.10 pts | 0.021 | 0.17 | no difference |
| Mean input p̄ only | healthy | 10 | 23.1% | 63.9% | -43.08 pts | 0.027 | 0.19 | no difference |
| Mean input p̄ only | seizure | 30 | 10.8% | 2.1% | +7.65 pts | 0.043 | 0.19 | no difference |

## Per cell (all four A values)

| Cell | Method | Mean rel. error (95% CI) | Median | Converged (95% CI) | Runtime median (IQR) |
|---|---|---|---|---|---|
| Nominal (10 s, 10 dB, 1 rec, ±25%) | PINN | 14.6% (8.9%-21.0%) | 4.8% | 25/40 = 62% (47%-76%) | 69 s (59-71) |
| Nominal (10 s, 10 dB, 1 rec, ±25%) | UKF | 5.8% (1.7%-11.7%) | 1.7% | 38/40 = 95% (83%-99%) | 12 s (12-12) |
| Duration 2 s | PINN | 13.7% (8.6%-20.3%) | 5.7% | 26/40 = 65% (50%-78%) | 70 s (62-85) |
| Duration 2 s | UKF | 8.1% (3.4%-14.0%) | 1.9% | 35/40 = 88% (74%-95%) | 2 s (2-3) |
| Duration 5 s | PINN | 13.4% (7.9%-19.7%) | 5.0% | 26/40 = 65% (50%-78%) | 71 s (55-85) |
| Duration 5 s | UKF | 5.4% (1.5%-11.0%) | 1.6% | 38/40 = 95% (83%-99%) | 6 s (5-6) |
| Duration 20 s | PINN | 14.7% (9.3%-21.2%) | 5.2% | 25/40 = 62% (47%-76%) | 65 s (58-69) |
| Duration 20 s | UKF | 5.7% (1.6%-11.8%) | 1.6% | 38/40 = 95% (83%-99%) | 18 s (18-18) |
| SNR 20 dB | PINN | 14.7% (9.3%-21.2%) | 5.2% | 25/40 = 62% (47%-76%) | 65 s (60-67) |
| SNR 20 dB | UKF | 5.9% (1.4%-12.5%) | 1.3% | 38/40 = 95% (83%-99%) | 9 s (9-9) |
| SNR 5 dB | PINN | 14.9% (9.3%-21.2%) | 5.2% | 24/40 = 60% (45%-74%) | 63 s (56-66) |
| SNR 5 dB | UKF | 5.9% (2.0%-11.5%) | 2.3% | 38/40 = 95% (83%-99%) | 9 s (9-9) |
| SNR 0 dB | PINN | 16.1% (10.9%-22.5%) | 7.5% | 24/40 = 60% (45%-74%) | 64 s (62-74) |
| SNR 0 dB | UKF | 6.7% (3.0%-11.7%) | 3.1% | 36/40 = 90% (77%-96%) | 9 s (9-9) |
| Start ±10% | PINN | 6.7% (4.3%-9.5%) | 1.5% | 30/40 = 75% (60%-86%) | 58 s (57-67) |
| Start ±10% | UKF | 1.8% (1.5%-2.1%) | 1.7% | 40/40 = 100% (91%-100%) | 9 s (9-9) |
| Start ±50% | PINN | 46.0% (38.9%-53.1%) | 44.3% | 3/40 = 8% (3%-20%) | 63 s (61-65) |
| Start ±50% | UKF | 3.7% (1.6%-7.7%) | 1.7% | 39/40 = 98% (87%-100%) | 9 s (9-9) |
| 3 records | PINN | 14.7% (9.1%-20.9%) | 5.3% | 25/40 = 62% (47%-76%) | 61 s (53-62) |
| 3 records | UKF | 5.4% (1.3%-11.5%) | 1.3% | 38/40 = 95% (83%-99%) | 27 s (27-27) |
| 5 records | PINN | 14.7% (9.3%-21.2%) | 4.8% | 25/40 = 62% (47%-76%) | 61 s (53-62) |
| 5 records | UKF | 5.7% (1.5%-11.9%) | 1.7% | 38/40 = 95% (83%-99%) | 45 s (45-45) |
| Mean input p̄ only | PINN | 17.6% (11.4%-24.0%) | 10.9% | 16/40 = 40% (26%-55%) | 60 s (52-62) |
| Mean input p̄ only | UKF | 21.3% (12.7%-30.7%) | 2.7% | 28/40 = 70% (55%-82%) | 9 s (9-9) |
