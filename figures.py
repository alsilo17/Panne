"""Figures pour les slides + tableau récapitulatif (results/figures/, results/summary_<machine>.md).

- spectrogram_<machine>.png : un son normal vs un son en panne (log-mel)
- scores_<machine>.png      : distribution des scores, normaux vs pannes, par modèle
- summary_<machine>.md      : dernières métriques DCASE par modèle + calibration

Usage : python figures.py --machine fan
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data import load_split
from eval import load_scores

NORMAL, ANOM = "#257de0", "#f47230"
LABELS = {"ae_mse": "Autoencodeur", "ast_knn": "AST + kNN"}


def spectrograms(machine, fig_dir):
    test = load_split(machine, "test")
    meta = test.meta.reset_index(drop=True)
    picks = {"Son normal": meta[(meta.label == 0) & (meta.domain == "source")].index[0],
             "Son en panne": meta[(meta.label == 1) & (meta.domain == "source")].index[0]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, i) in zip(axes, picks.items()):
        mel = test.mels[i].T
        dur = mel.shape[1] * config.HOP / config.SR
        im = ax.imshow(mel, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, dur, 0, config.N_MELS])
        ax.set_title(f"{title} ({machine})")
        ax.set_xlabel("Temps (s)")
    axes[0].set_ylabel("Bande mel")
    fig.colorbar(im, ax=axes, label="dB")
    fig.savefig(fig_dir / f"spectrogram_{machine}.png", dpi=150, bbox_inches="tight")


def score_histograms(machine, methods, fig_dir):
    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4), squeeze=False)
    for ax, m in zip(axes[0], methods):
        df = load_scores(m, machine)
        bins = np.histogram_bin_edges(df.score, 25)
        ax.hist(df.score[df.label == 0], bins, color=NORMAL, alpha=0.6, label="normal",
                edgecolor="white", lw=1)
        ax.hist(df.score[df.label == 1], bins, color=ANOM, alpha=0.6, label="panne",
                edgecolor="white", lw=1)
        ax.set_title(f"{LABELS.get(m, m)} - {machine}")
        ax.set_xlabel("Score d'anomalie")
        ax.set_ylabel("Nombre de clips")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / f"scores_{machine}.png", dpi=150)


def summary(machine, methods):
    res = pd.read_csv(config.RESULTS_CSV, dtype={"section": str})
    res = res[(res.machine == machine) & res.method.isin(methods)]
    last = res.groupby("method").tail(1).set_index("method").loc[methods]
    lines = [f"# Résultats - {machine}", "",
             "| Modèle | AUC source | AUC target | pAUC | Moyenne harmonique |",
             "|---|---|---|---|---|"]
    for m, r in last.iterrows():
        lines.append(f"| {LABELS.get(m, m)} | {r.auc_source:.3f} | {r.auc_target:.3f} | "
                     f"{r.pauc:.3f} | {r.hmean:.3f} |")
    cal_path = config.RESULTS_DIR / "calibration.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        cal = cal[(cal.machine == machine) & cal.method.isin(methods)]
        cal = cal.groupby(["method", "calibration"]).tail(1)
        lines += ["", "## Calibration (validation croisée 5 plis sur le test)", "",
                  "| Modèle | Calibration | ECE | Brier |", "|---|---|---|---|"]
        for _, r in cal.iterrows():
            lines.append(f"| {LABELS.get(r.method, r.method)} | {r.calibration} | "
                         f"{r.ece:.3f} | {r.brier:.3f} |")
    (config.RESULTS_DIR / f"summary_{machine}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="fan")
    ap.add_argument("--methods", nargs="+", default=["ae_mse", "ast_knn"])
    args = ap.parse_args()
    fig_dir = config.RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    spectrograms(args.machine, fig_dir)
    score_histograms(args.machine, args.methods, fig_dir)
    summary(args.machine, args.methods)


if __name__ == "__main__":
    main()
