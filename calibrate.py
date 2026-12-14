"""Calibration : score d'anomalie -> probabilité de panne fiable.

Problème : le modèle n'a vu que des sons normaux, son score n'est pas une probabilité.
On compare, sur les clips de test (validation croisée 5 plis, pour ne jamais
calibrer et évaluer sur les mêmes clips) :
  - brut     : score ramené à [0, 1] par min-max (ce qu'on ferait naïvement)
  - Platt    : régression logistique sur le score
  - isotonic : fonction croissante en escalier
Hypothèse réaliste : on dispose de quelques pannes étiquetées pour calibrer.

Métriques : ECE (écart moyen entre probabilité annoncée et fréquence réelle de panne)
et score de Brier. Sorties : results/calibration.csv + diagramme de fiabilité.

Usage : python calibrate.py --machine fan --methods ae_mse ast_knn
"""
import argparse
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

import config
from eval import ece, load_scores

N_BINS = 10
COLORS = {"brut": "#257de0", "Platt": "#f47230", "isotonic": "#00b894"}
LABELS = {"ae_mse": "Autoencodeur", "ast_knn": "AST + kNN"}


def calibrated_probs(score, y, seed=config.SEED) -> dict[str, np.ndarray]:
    """Probabilités hors-pli (chaque clip est prédit par un calibrateur qui ne l'a pas vu)."""
    s = (score - score.mean()) / score.std()  # centrage : aide la régression logistique
    out = {"brut": (score - score.min()) / (score.max() - score.min()),
           "Platt": np.zeros_like(s), "isotonic": np.zeros_like(s)}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(s, y):
        lr = LogisticRegression().fit(s[tr, None], y[tr])
        out["Platt"][te] = lr.predict_proba(s[te, None])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[tr], y[tr])
        out["isotonic"][te] = iso.predict(s[te])
    return out


def reliability_curve(y, p, n_bins=N_BINS):
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            xs.append(p[m].mean())
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="fan")
    ap.add_argument("--methods", nargs="+", default=["ae_mse", "ast_knn"])
    args = ap.parse_args()

    fig_dir = config.RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(args.methods), figsize=(5.2 * len(args.methods), 5),
                             squeeze=False)
    rows = []
    for ax, method in zip(axes[0], args.methods):
        df = load_scores(method, args.machine)
        y, score = df["label"].to_numpy(), df["score"].to_numpy(dtype=float)
        probs = calibrated_probs(score, y)
        ax.plot([0, 1], [0, 1], color="#9c9c9c", lw=1, ls="--", label="calibration parfaite")
        for name, p in probs.items():
            e, b = ece(y, p, N_BINS), brier_score_loss(y, p)
            rows.append({"timestamp": datetime.now().isoformat(timespec="seconds"),
                         "machine": args.machine, "method": method, "calibration": name,
                         "ece": round(e, 4), "brier": round(b, 4)})
            xs, ys = reliability_curve(y, p)
            ax.plot(xs, ys, color=COLORS[name], lw=2, marker="o", ms=6,
                    label=f"{name} (ECE {e:.2f})")
        ax.set_title(f"{LABELS.get(method, method)} - {args.machine}")
        ax.set_xlabel("Probabilité de panne annoncée")
        ax.set_ylabel("Fréquence réelle de panne")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / f"reliability_{args.machine}.png", dpi=150)

    res = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "calibration.csv"
    res.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(res.drop(columns="timestamp").to_string(index=False))


if __name__ == "__main__":
    main()
