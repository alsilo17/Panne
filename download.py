"""Télécharge UNE machine du dataset de développement DCASE 2025 Task 2 (~260-450 Mo).

Le zip n'est pas extrait : data.py lit les .wav directement dedans, donc l'espace disque
utilisé reste égal à la taille du zip.

    python download.py --machine fan
    python download.py --list        # tailles de chaque machine
"""
import argparse
import hashlib

import requests
from tqdm import tqdm

import config

try:  # utilise les certificats du système (utile derrière un antivirus / proxy qui inspecte HTTPS)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def zenodo_files() -> dict:
    url = f"https://zenodo.org/api/records/{config.ZENODO_RECORD}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return {f["key"]: f for f in r.json()["files"]}


def md5sum(path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_machine(machine: str) -> "config.Path":
    files = zenodo_files()
    key = f"dev_{machine}.zip"
    if key not in files:
        raise ValueError(f"{key} introuvable. Disponibles : {sorted(files)}")
    meta = files[key]
    expected_md5 = meta["checksum"].split(":", 1)[1]
    dest = config.RAW_DIR / key
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size == meta["size"] and md5sum(dest) == expected_md5:
        print(f"Déjà présent et vérifié : {dest}")
        return dest

    # Reprise d'un téléchargement interrompu
    tmp = dest.with_suffix(".zip.part")
    start = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(meta["links"]["self"], headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        if start and r.status_code != 206:  # le serveur ignore le Range -> on repart de zéro
            start = 0
        mode = "ab" if start else "wb"
        with open(tmp, mode) as f, tqdm(total=meta["size"], initial=start, unit="B",
                                        unit_scale=True, desc=key) as bar:
            for block in r.iter_content(1 << 20):
                f.write(block)
                bar.update(len(block))

    if md5sum(tmp) != expected_md5:
        tmp.unlink()
        raise RuntimeError("MD5 incorrect, fichier supprimé : relancer le script.")
    tmp.replace(dest)
    print(f"OK : {dest}")
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--machine", default="fan", choices=config.MACHINES)
    p.add_argument("--list", action="store_true", help="afficher les tailles et quitter")
    args = p.parse_args()
    if args.list:
        for k, f in sorted(zenodo_files().items()):
            print(f"{k:20s} {f['size'] / 1e6:6.0f} Mo")
    else:
        print(f"Dossier de données : {config.DATA_DIR}")
        download_machine(args.machine)
