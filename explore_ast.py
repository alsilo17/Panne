"""Exploration des réglages AST + kNN (couche, k, normalisation par domaine).

But : vérifier si un autre réglage que celui choisi a priori (dernière couche, k=1,
sans normalisation) marche mieux, et surtout s'il marche sur LES DEUX machines.
Un réglage qui ne gagne que sur une machine a été choisi en regardant le test :
c'est du sur-apprentissage du protocole, on ne le retient pas.

Prérequis : `python embed_knn.py --machine <m>` déjà lancé (embeddings en cache).
Sortie : results/ast_grid.csv (une ligne par réglage et par machine).

Usage : python explore_ast.py --machines fan valve
"""
import argparse

import pandas as pd

import config
from embed_knn import embed_split, knn_scores, select_layer
from eval import dcase_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="+", default=["fan", "valve"])
    args = ap.parse_args()

    # embeddings (N, 13 couches, 768) lus depuis le cache, aucun recalcul
    data = {m: (embed_split(m, "train"), embed_split(m, "test")) for m in args.machines}

    rows = []
    for layer in ["mean"] + [str(i) for i in range(13)]:
        for k in (1, 3):
            for domain_norm in (False, True):
                for m, ((tr_meta, tr), (te_meta, te)) in data.items():
                    s = knn_scores(select_layer(tr, layer), tr_meta, select_layer(te, layer),
                                   k=k, domain_norm=domain_norm)
                    r = dcase_metrics(te_meta, s)[0]
                    rows.append({"machine": m, "layer": layer, "k": k, "domain_norm": domain_norm,
                                 **{c: round(float(r[c]), 4)
                                    for c in ("auc_source", "auc_target", "pauc", "hmean")}})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "ast_grid.csv", index=False)

    # vue compacte : moyenne harmonique par réglage, une colonne par machine
    wide = df.pivot_table(index=["layer", "k", "domain_norm"], columns="machine", values="hmean")
    print(wide.sort_values(args.machines[0], ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
