"""Chemins et hyperparamètres partagés.

Stockage : les données ne vont PAS dans OneDrive (sinon tout est synchronisé dans le cloud).
Ordre de priorité pour le dossier de données :
  1. variable d'environnement DATA_DIR
  2. si le projet est dans OneDrive : ~/advanced_ai_data (hors synchro)
  3. sinon : ./data (ignoré par git) -> cas Colab / Kaggle
"""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def _default_data_dir() -> Path:
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    if "onedrive" in str(PROJECT_DIR).lower():
        return Path.home() / "advanced_ai_data"
    return PROJECT_DIR / "data"


DATA_DIR = _default_data_dir()
RAW_DIR = DATA_DIR / "raw"          # zips téléchargés (jamais extraits)
FEAT_DIR = DATA_DIR / "features"    # log-mel en cache (float16)
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_CSV = RESULTS_DIR / "results.csv"

# DCASE 2025 Task 2, dataset de développement
ZENODO_RECORD = "15097779"
MACHINES = ["bearing", "fan", "gearbox", "slider", "ToyCar", "ToyTrain", "valve"]

# Features (identiques au baseline officiel DCASE)
SR = 16000
N_FFT = 1024
HOP = 512
N_MELS = 128
POWER = 2.0
N_FRAMES = 5  # nb de trames concaténées -> vecteur de 5*128 = 640 dims

SEED = 42
