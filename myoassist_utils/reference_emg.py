"""Reference EMG of normal walking, shared by the RL and CO reports and the CO EMG-tracking cost.

Source: `ctrl_optim/optim/ref_data/ref_EMG.csv`, 100 rows over one gait cycle by 11 muscle groups,
adapted from Perry and Burnfield (2010), Gait Analysis: Normal and Pathological Function, 2nd ed.
Song and Geyer (2015), J Physiol 593(16):3493-3511, Fig. 5A, plot the same curves for the same 11
groups. The two properties below are read off that figure, because the CSV has no header or notes.

Start of the cycle. Row 1 is heel strike of the leg the muscle belongs to. The figure starts its gait
cycle at 0% with the first double support (0 to about 12%), and the CSV has the same timing: tibialis
anterior is active across the ends of the file, soleus and gastrocnemius peak at 42% and 39%, and the
hamstrings peak in late swing at 87%.

Normalization. The values are activations as a fraction (the figure's percent axis divided by 100),
estimated from low-pass-filtered surface EMG. They are not scaled to each muscle's own peak: the
peaks run from 0.19 (rectus femoris) to 0.86 (soleus). A floor of 0.01 replaces zero. Which maximum
effort the percent refers to is not stated in the paper or the repository.

Phase of the rows. Row i is taken at i% and 100% is row 1 again, since the next heel strike starts the
next cycle. The step from the last row back to the first is no larger than the steps within the file,
so the rows do not contain 100% as a separate sample.
"""

from __future__ import annotations

import pathlib

import numpy as np

REFERENCE_EMG_PATH = pathlib.Path(__file__).resolve().parents[1] / "ctrl_optim/optim/ref_data/ref_EMG.csv"
REFERENCE_EMG_LABEL = "reference EMG (normalized; Perry and Burnfield)"

# Column order of the CSV: hip abductors, hip adductors, hip flexors, glutei, hamstrings, rectus
# femoris, vasti, biceps femoris short head, gastrocnemius, soleus, tibialis anterior.
EMG_GROUPS = ("HAB", "HAD", "HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA")

# Muscles of myolegs22, plus the hip abductor and adductor that only myolegs26 has.
MUSCLE_TO_EMG_GROUP = {
    "iliopsoas": "HFL",
    "glutmax": "GLU",
    "hamstrings": "HAM",
    "rectfem": "RF",
    "vasti": "VAS",
    "bifemsh": "BFSH",
    "gastroc": "GAS",
    "soleus": "SOL",
    "tibant": "TA",
    "abd": "HAB",
    "add": "HAD",
}
# Muscles of the same models that Perry and Burnfield's groups do not cover.
MUSCLES_WITHOUT_EMG = ("edl", "fdl")


def load_reference_emg() -> np.ndarray:
    """Reference EMG, [100 samples of the gait cycle, 11 groups in the order of EMG_GROUPS]."""
    emg = np.genfromtxt(REFERENCE_EMG_PATH, delimiter=",")
    assert emg.shape == (100, len(EMG_GROUPS)), f"unexpected shape {emg.shape} in {REFERENCE_EMG_PATH}"
    return emg


def reference_emg_curve(muscle: str, length: int = 101) -> np.ndarray:
    """Reference EMG of `muscle` (name without the side suffix) at `length` points from 0 to 100%."""
    column = load_reference_emg()[:, EMG_GROUPS.index(MUSCLE_TO_EMG_GROUP[muscle])]
    return np.interp(np.linspace(0, 100, length), np.arange(100), column, period=100)
