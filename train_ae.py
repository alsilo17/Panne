"""Baseline : autoencodeur entraîné sur les sons normaux, score = erreur de reconstruction.

    python train_ae.py --machine fan
    python train_ae.py --machine fan --epochs 20      # test rapide

Sorties :
  results/results.csv                    AUC / pAUC par section (ajout d'une ligne)
  results/scores/ae_<machine>.csv        score par clip de test (pour la calibration)
  <DATA_DIR>/checkpoints/ae_<machine>.pt poids du modèle
"""
import argparse
import random
import time

import numpy as np
import torch
from torch import nn

import config
import data
import eval as ev
from models.autoencoder import DenseAE


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FrameSampler:
    """Construit les vecteurs de 5 trames à la volée (évite ~800 Mo de RAM pour 1000 clips)."""

    def __init__(self, mels: list, n_frames: int = config.N_FRAMES, device: str = "cpu"):
        self.M = torch.from_numpy(np.concatenate(mels)).to(device)  # ~160 Mo, tient sur le GPU
        starts, offset = [], 0
        for m in mels:
            starts.append(np.arange(offset, offset + len(m) - n_frames + 1))
            offset += len(m)
        self.starts = torch.from_numpy(np.concatenate(starts)).to(device)
        self.win = torch.arange(n_frames, device=device)

    def __len__(self):
        return len(self.starts)

    def batch(self, idx):
        rows = self.starts[idx][:, None] + self.win          # (B, n_frames)
        return self.M[rows].reshape(len(idx), -1)            # (B, n_frames * n_mels)


def train(model, sampler, epochs, batch_size, lr, device):
    """Apprend à reconstruire les fenêtres de sons NORMAUX (aucune panne vue)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for ep in range(1, epochs + 1):
        t0, total = time.time(), 0.0
        perm = torch.randperm(len(sampler), device=sampler.M.device)
        for i in range(0, len(perm), batch_size):
            x = sampler.batch(perm[i:i + batch_size]).to(device)
            loss = loss_fn(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"epoch {ep:3d}  loss {total / len(sampler):.3f}  ({time.time() - t0:.1f}s)")


@torch.no_grad()
def anomaly_scores(model, mels, device) -> np.ndarray:
    """Score d'un clip = erreur de reconstruction moyenne sur toutes ses fenêtres de 5 trames."""
    model.eval()  # BatchNorm en mode inférence (statistiques apprises sur les normaux)
    out = []
    for m in mels:
        x = torch.from_numpy(data.frame_vectors(m)).to(device)
        out.append(((model(x) - x) ** 2).mean().item())
    return np.array(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--machine", default="fan", choices=config.MACHINES)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    set_seed(args.seed)  # reproductibilité (le GPU garde un léger non-déterminisme)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    print(f"device={device}{gpu}  data={config.DATA_DIR}")

    tr = data.load_split(args.machine, "train")
    te = data.load_split(args.machine, "test")
    print(f"train : {len(tr.meta)} clips normaux | test : {len(te.meta)} clips "
          f"({te.meta.label.sum()} anomalies)")

    sampler = FrameSampler(tr.mels, device=device)
    model = DenseAE(input_dim=config.N_FRAMES * config.N_MELS).to(device)
    train(model, sampler, args.epochs, args.batch_size, args.lr, device)

    ckpt = config.DATA_DIR / "checkpoints" / f"ae_{args.machine}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)

    scores = anomaly_scores(model, te.mels, device)
    score_dir = config.RESULTS_DIR / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    te.meta.drop(columns="path").assign(score=scores).to_csv(
        score_dir / f"ae_{args.machine}.csv", index=False)

    rows = ev.dcase_metrics(te.meta, scores)
    for r in rows:
        print(f"[{args.machine} sec {r['section']}] AUC source {r['auc_source']:.3f} | "
              f"AUC target {r['auc_target']:.3f} | pAUC {r['pauc']:.3f} | hmean {r['hmean']:.3f}")
    ev.log_results("ae_mse", args.machine, rows,
                   extra={"epochs": args.epochs, "seed": args.seed})


if __name__ == "__main__":
    main()
