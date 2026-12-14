"""Chargement audio + log-mel spectrogrammes, avec cache disque compact.

- Les .wav sont lus directement dans le zip (pas d'extraction : pas de doublon sur le disque).
- Les log-mel sont mis en cache en float16 (un .npz par machine et par split, ~4x plus
  petit que l'audio). Le deuxième lancement ne relit plus l'audio.
- La forme d'onde reste accessible via `load_wav` pour les encodeurs pré-entraînés
  (BEATs, AST, CLAP), qui en ont besoin.

Noms de fichiers DCASE : section_00_source_test_anomaly_0012_<attributs>.wav
"""
import io
import re
import zipfile
from dataclasses import dataclass

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

import config

_NAME_RE = re.compile(r"section_(\d+)_(source|target)_(train|test)_(normal|anomaly)")


def zip_path(machine: str):
    p = config.RAW_DIR / f"dev_{machine}.zip"
    if not p.exists():
        raise FileNotFoundError(f"{p} absent : lancer `python download.py --machine {machine}`")
    return p


def list_clips(machine: str, split: str) -> pd.DataFrame:
    """Métadonnées des clips d'un split ('train' ou 'test'), lues depuis le zip."""
    with zipfile.ZipFile(zip_path(machine)) as zf:
        names = [n for n in zf.namelist()
                 if n.endswith(".wav") and f"/{split}/" in n]
    rows = []
    for n in sorted(names):
        m = _NAME_RE.search(n.rsplit("/", 1)[-1])
        if m is None:
            continue
        rows.append({"path": n, "file": n.rsplit("/", 1)[-1], "section": m.group(1),
                     "domain": m.group(2), "label": int(m.group(4) == "anomaly")})
    if not rows:
        raise RuntimeError(f"Aucun clip '{split}' trouvé dans {zip_path(machine)}")
    return pd.DataFrame(rows)


def load_wav(zf: zipfile.ZipFile, path: str, sr: int = config.SR) -> np.ndarray:
    y, file_sr = sf.read(io.BytesIO(zf.read(path)), dtype="float32", always_2d=True)
    y = y[:, 0]  # mono (premier canal)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y


def log_mel(y: np.ndarray) -> np.ndarray:
    """(T, n_mels) en dB, comme le baseline DCASE."""
    mel = librosa.feature.melspectrogram(y=y, sr=config.SR, n_fft=config.N_FFT,
                                         hop_length=config.HOP, n_mels=config.N_MELS,
                                         power=config.POWER)
    return (20.0 / config.POWER * np.log10(mel + np.finfo(np.float32).eps)).T


@dataclass
class Split:
    meta: pd.DataFrame        # une ligne par clip
    mels: list                # liste de (T_i, n_mels) float32


def load_split(machine: str, split: str, use_cache: bool = True) -> Split:
    meta = list_clips(machine, split)
    cache = config.FEAT_DIR / f"{machine}_{split}_logmel.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        if list(z["files"]) == list(meta["file"]):
            bounds = np.cumsum(np.r_[0, z["lengths"]])
            M = z["mels"].astype(np.float32)  # une seule décompression
            mels = [M[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
            return Split(meta, mels)

    mels = []
    with zipfile.ZipFile(zip_path(machine)) as zf:
        for p in tqdm(meta["path"], desc=f"log-mel {machine}/{split}"):
            mels.append(log_mel(load_wav(zf, p)).astype(np.float32))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, mels=np.concatenate(mels).astype(np.float16),
                        lengths=np.array([len(m) for m in mels]),
                        files=meta["file"].to_numpy().astype(str))
    return Split(meta, mels)


def frame_vectors(mel: np.ndarray, n_frames: int = config.N_FRAMES) -> np.ndarray:
    """(T, n_mels) -> (T - n_frames + 1, n_frames * n_mels) : fenêtres glissantes concaténées."""
    n = mel.shape[0] - n_frames + 1
    return np.concatenate([mel[t:t + n] for t in range(n_frames)], axis=1)
