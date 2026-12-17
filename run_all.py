"""Reproduit tous les résultats du rapport en une commande.

    python run_all.py                      # fan + valve (≈ 30 min avec GPU, ~1,1 Go de disque)
    python run_all.py --machines valve     # une seule machine

Chaque étape est un script indépendant (on peut aussi les lancer à la main, voir README).
"""
import argparse
import subprocess
import sys


def run(*args):
    print(f"\n=== python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True)  # s'arrête à la première erreur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", nargs="+", default=["fan", "valve"])
    args = ap.parse_args()

    for m in args.machines:
        run("download.py", "--machine", m)   # zip DCASE (260-450 Mo), vérifié par MD5
        run("train_ae.py", "--machine", m)   # modèle 1 : autoencodeur
        run("embed_knn.py", "--machine", m)  # modèle 2 : AST + kNN
        run("calibrate.py", "--machine", m)  # score -> probabilité
        run("figures.py", "--machine", m)    # figures + tableau récapitulatif
    run("ablate_target.py", "--machines", *args.machines)  # apport des 10 références cibles
    if len(args.machines) > 1:
        run("explore_ast.py", "--machines", *args.machines)  # robustesse des réglages AST


if __name__ == "__main__":
    main()
