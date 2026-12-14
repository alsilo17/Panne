# Résultats - fan

| Modèle | AUC source | AUC target | pAUC | Moyenne harmonique |
|---|---|---|---|---|
| Autoencodeur | 0.706 | 0.358 | 0.488 | 0.480 |
| AST + kNN | 0.544 | 0.469 | 0.498 | 0.502 |

## Calibration (validation croisée 5 plis sur le test)

| Modèle | Calibration | ECE | Brier |
|---|---|---|---|
| Autoencodeur | brut | 0.217 | 0.306 |
| Autoencodeur | Platt | 0.040 | 0.253 |
| Autoencodeur | isotonic | 0.064 | 0.253 |
| AST + kNN | brut | 0.214 | 0.316 |
| AST + kNN | Platt | 0.059 | 0.252 |
| AST + kNN | isotonic | 0.042 | 0.252 |
