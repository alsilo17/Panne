"""Modèle 2 : embeddings AST pré-entraîné (AudioSet) + score kNN. Aucun entraînement.

1. Chaque clip passe dans AST (Hugging Face) -> un vecteur de 768 dims par couche
   (moyenne des tokens), 13 couches gardées en cache.
2. Score d'anomalie = distance cosinus au plus proche voisin parmi les sons NORMAUX
   d'entraînement, calculée séparément vs source et vs target, on garde le minimum.

Réglage par défaut (dernière couche, k=1) fixé AVANT de regarder les résultats ;
la comparaison des 13 couches / k / normalisation par domaine sur valve et fan
n'a rien montré de mieux qui tienne sur les deux machines.

Usage : python embed_knn.py --machine fan
"""
import argparse
import zipfile

try:  # certificats Windows (antivirus / proxy) pour le téléchargement du modèle
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import config
from data import list_clips, load_wav, zip_path
from eval import dcase_metrics, log_results

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_LAYER = "12"
DEFAULT_K = 1


@torch.no_grad()
def embed_split(machine: str, split: str, batch_size: int = 8) -> tuple[pd.DataFrame, np.ndarray]:
    """Embeddings (N, 13 couches, 768) d'un split, mis en cache dans FEAT_DIR."""
    meta = list_clips(machine, split)
    cache = config.FEAT_DIR / f"{machine}_{split}_ast_layers.npz"
    if cache.exists():
        z = np.load(cache)
        if list(z["files"]) == list(meta["file"]):
            return meta, z["emb"].astype(np.float32)

    from transformers import ASTFeatureExtractor, ASTModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fe = ASTFeatureExtractor.from_pretrained(MODEL_ID)
    model = ASTModel.from_pretrained(MODEL_ID).to(device).eval()

    embs = []
    with zipfile.ZipFile(zip_path(machine)) as zf:
        paths = list(meta["path"])
        for i in tqdm(range(0, len(paths), batch_size), desc=f"AST {machine}/{split}"):
            wavs = [load_wav(zf, p) for p in paths[i:i + batch_size]]
            x = fe(wavs, sampling_rate=config.SR, return_tensors="pt")["input_values"].to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                hs = model(input_values=x, output_hidden_states=True).hidden_states
            # moyenne des tokens (sans les 2 CLS) pour chaque couche -> (B, 13, 768)
            embs.append(torch.stack([h[:, 2:].float().mean(dim=1) for h in hs], 1).cpu().numpy())
    emb = np.concatenate(embs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, emb=emb.astype(np.float16), files=meta["file"].to_numpy().astype(str))
    return meta, emb


def knn_scores(train_emb, train_meta, test_emb, k: int = DEFAULT_K, domain_norm: bool = False,
               *, domains=("source", "target")) -> np.ndarray:
    """Distance cosinus au k-ième voisin normal, min sur les domaines choisis.

    domain_norm : chaque distance est divisée par la distance typique entre normaux
    d'entraînement du même domaine (k-ième voisin, médiane). Sans ça, le domaine
    target (10 clips seulement) a des distances naturellement plus grandes et ses
    sons normaux passent pour des pannes.
    """
    def norm(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)
    tr, te = norm(train_emb), norm(test_emb)
    per_domain = []
    for dom in domains:
        ref = tr[(train_meta.domain == dom).to_numpy()]
        kk = min(k, len(ref) - 1)
        d = np.sort(1.0 - te @ ref.T, axis=1)[:, kk - 1]          # (n_test,)
        if domain_norm:
            dd = 1.0 - ref @ ref.T
            np.fill_diagonal(dd, np.inf)                          # pas soi-même
            d = d / np.median(np.sort(dd, axis=1)[:, kk - 1])
        per_domain.append(d)
    return np.min(per_domain, axis=0)


def select_layer(emb: np.ndarray, layer: str) -> np.ndarray:
    """(N, 13, 768) -> (N, 768) : une couche (0..12) ou 'mean' (moyenne des couches)."""
    return emb.mean(axis=1) if layer == "mean" else emb[:, int(layer)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="fan", choices=config.MACHINES)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--layer", default=DEFAULT_LAYER, help="couche AST 0..12 (12 = dernière) ou 'mean'")
    ap.add_argument("--domain-norm", action="store_true",
                    help="normaliser les distances par domaine (testé : pas de gain net)")
    args = ap.parse_args()

    tr_meta, tr_emb = embed_split(args.machine, "train")
    te_meta, te_emb = embed_split(args.machine, "test")
    scores = knn_scores(select_layer(tr_emb, args.layer), tr_meta,
                        select_layer(te_emb, args.layer), k=args.k,
                        domain_norm=args.domain_norm)

    out = config.RESULTS_DIR / "scores" / f"ast_knn_{args.machine}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    te_meta.drop(columns="path").assign(score=scores).to_csv(out, index=False)

    rows = dcase_metrics(te_meta, scores)
    log_results("ast_knn", args.machine, rows, {"model": MODEL_ID, "k": args.k, "layer": args.layer,
                                                 "domain_norm": args.domain_norm})
    for r in rows:
        print(f"section {r['section']} | AUC source {r['auc_source']:.3f} | "
              f"AUC target {r['auc_target']:.3f} | pAUC {r['pauc']:.3f} | hmean {r['hmean']:.3f}")


if __name__ == "__main__":
    main()
