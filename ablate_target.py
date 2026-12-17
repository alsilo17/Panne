"""Mesure l'apport des 10 clips normaux du domaine cible pour AST + kNN.

On garde le réglage de référence et le même test dans les deux cas.
Usage : python ablate_target.py --machines fan valve
"""
import argparse

import pandas as pd

import config
from embed_knn import DEFAULT_K, DEFAULT_LAYER, embed_split, knn_scores, select_layer
from eval import dcase_metrics


def compare_machine(machine):
    train_meta, train = embed_split(machine, "train")
    test_meta, test = embed_split(machine, "test")
    train = select_layer(train, DEFAULT_LAYER)
    test = select_layer(test, DEFAULT_LAYER)

    source_scores = knn_scores(train, train_meta, test, k=DEFAULT_K, domains=("source",))
    both_scores = knn_scores(train, train_meta, test, k=DEFAULT_K)
    for with_target, scores in ((False, source_scores), (True, both_scores)):
        for metrics in dcase_metrics(test_meta, scores):
            section = metrics["section"]
            refs = train_meta[train_meta.section == section]
            yield {
                "machine": machine,
                "section": section,
                "source_refs": int((refs.domain == "source").sum()),
                "target_refs": int((refs.domain == "target").sum()) if with_target else 0,
                "lower_scores": int(((scores < source_scores) & (test_meta.section == section)).sum()),
                **{name: round(value, 4) for name, value in metrics.items() if name != "section"},
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="+", choices=config.MACHINES, default=["fan", "valve"])
    args = ap.parse_args()

    rows = [row for machine in args.machines for row in compare_machine(machine)]
    df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / "target_ablation.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
