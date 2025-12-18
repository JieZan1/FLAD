"""
Public API for the `model` package.
This file re-exports baseline models and DeepOD models so users can do:

    from model import VAE, FlowModel, DAGMM, DeepSVDD_baseline, DeepSVDD

"""

# -------------------------
# Baseline models
# -------------------------
from .baselines.vae import Vae as VAE
from .baselines.SM_dsm import ScoreMatching_dsm

# If you want the same name exported:
# from .baselines.DeepSVDD import DSVDD as DeepSVDD

# -------------------------
# DeepOD models
# -------------------------
from .deepod.models.tabular import (
    DeepSVDD,      
    RCA,
    DeepSAD,
    DevNet,
    PReNet,
    FeaWAD,
    REPEN,
    GOAD,
    RDP,
    ICL,
    SLAD,
    NeuTraL,
    DeepIsolationForest,
    RoSAS,
)

from .deepod.core import BaseDeepAD

__all__ = [
    # Baselines
    "VAE",
    "ScoreMatching_dsm",

    # DeepOD
    "BaseDeepAD",
    "DeepSVDD",
    "RCA",
    "DeepSAD",
    "DevNet",
    "PReNet",
    "FeaWAD",
    "REPEN",
    "GOAD",
    "RDP",
    "ICL",
    "SLAD",
    "NeuTraL",
    "DeepIsolationForest",
    "RoSAS",
]
