# Résultats - valve

| Modèle | AUC source | AUC target | pAUC | Moyenne harmonique |
|---|---|---|---|---|
| Autoencodeur | 0.541 | 0.616 | 0.535 | 0.561 |
| AST + kNN | 0.743 | 0.891 | 0.692 | 0.766 |

## Calibration (validation croisée 5 plis sur le test)

| Modèle | Calibration | ECE | Brier |
|---|---|---|---|
| Autoencodeur | brut | 0.154 | 0.273 |
| Autoencodeur | Platt | 0.010 | 0.247 |
| Autoencodeur | isotonic | 0.095 | 0.252 |
| AST + kNN | brut | 0.161 | 0.203 |
| AST + kNN | Platt | 0.040 | 0.174 |
| AST + kNN | isotonic | 0.091 | 0.180 |
