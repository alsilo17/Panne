"""Métriques : AUC / pAUC au format DCASE, calibration (ECE), journal de résultats CSV.

Définition DCASE (2023-2025), pour chaque section :
  - AUC_source : normaux du domaine source vs TOUS les anomalies de la section
  - AUC_target : normaux du domaine target vs TOUS les anomalies de la section
  - pAUC (FPR <= 0.1) : tous les clips de la section
Score officiel = moyenne harmonique de ces valeurs.
"""
import csv
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

import config

MAX_FPR = 0.1  # pAUC : seulement la zone à moins de 10 % de fausses alarmes (usage réel)


def dcase_metrics(meta: pd.DataFrame, scores: np.ndarray) -> list[dict]:
    """meta : colonnes section, domain, label (1 = anomalie). Une ligne par section."""
    df = meta.assign(score=scores)
    rows = []
    for section, d in df.groupby("section"):
        anom = d[d.label == 1]  # les anomalies des deux domaines servent pour les 2 AUC
        row = {"section": section}
        for dom in ("source", "target"):
            norm = d[(d.label == 0) & (d.domain == dom)]
            sub = pd.concat([norm, anom])
            row[f"auc_{dom}"] = roc_auc_score(sub.label, sub.score) if len(norm) else np.nan
        row["pauc"] = roc_auc_score(d.label, d.score, max_fpr=MAX_FPR)
        vals = [row["auc_source"], row["auc_target"], row["pauc"]]
        row["hmean"] = hmean([v for v in vals if not np.isnan(v)])
        rows.append(row)
    return rows


def ece(y_true, prob, n_bins: int = 10) -> float:
    """Expected Calibration Error pour une probabilité de panne binaire."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            err += m.mean() * abs(y_true[m].mean() - prob[m].mean())
    return float(err)


def log_results(method: str, machine: str, rows: list[dict], extra: dict | None = None):
    """Ajoute une ligne par section dans results/results.csv (pour comparer les approches)."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["timestamp", "method", "machine", "section",
              "auc_source", "auc_target", "pauc", "hmean", "notes"]
    new = not config.RESULTS_CSV.exists()
    with open(config.RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"),
                        "method": method, "machine": machine,
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                        "notes": "" if extra is None else str(extra)})


SCORE_PREFIX = {"ae_mse": "ae"}  # train_ae.py écrit ae_<machine>.csv


def load_scores(method: str, machine: str) -> pd.DataFrame:
    """Scores par clip écrits par train_ae.py / embed_knn.py (results/scores/)."""
    name = f"{SCORE_PREFIX.get(method, method)}_{machine}.csv"
    return pd.read_csv(config.RESULTS_DIR / "scores" / name)
