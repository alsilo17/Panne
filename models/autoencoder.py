"""Autoencodeur dense du baseline DCASE Task 2.

Entrée : 5 trames log-mel concaténées (640 dims). Goulot de 8 dims.
Score d'anomalie d'un clip = erreur quadratique moyenne de reconstruction sur toutes ses fenêtres.
"""
import torch
from torch import nn


def _block(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU())


class DenseAE(nn.Module):
    """640 -> 128 x4 -> 8 -> 128 x4 -> 640.

    Idée : entraîné uniquement sur des sons normaux, le réseau apprend à les compresser
    dans 8 nombres puis à les reconstruire. Un son de panne, jamais vu, passe mal par
    ce goulot -> erreur de reconstruction plus grande -> score d'anomalie plus haut.
    """
    def __init__(self, input_dim: int = 640, hidden: int = 128, bottleneck: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(_block(input_dim, hidden), _block(hidden, hidden),
                                     _block(hidden, hidden), _block(hidden, hidden),
                                     _block(hidden, bottleneck))
        self.decoder = nn.Sequential(_block(bottleneck, hidden), _block(hidden, hidden),
                                     _block(hidden, hidden), _block(hidden, hidden),
                                     nn.Linear(hidden, input_dim))

    def forward(self, x):
        return self.decoder(self.encoder(x))  # sortie linéaire : log-mel en dB, non bornés
