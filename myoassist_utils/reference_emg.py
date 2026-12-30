"""Reference EMG of normal walking, shared by the CO EMG-tracking cost and the evaluation reports.

Data
    ``ctrl_optim/optim/ref_data/ref_EMG.csv``: 100 rows by 11 columns, no header. Row k is k% of
    one gait cycle. The columns are the muscle groups of ``EMG_GROUPS``, in that order. Source:
    J. Perry and J. M. Burnfield, Gait Analysis: Normal and Pathological Function, 2010
    (Supplement Table S15).

Gait event of row 0
    The heel strike (initial contact) of the leg whose muscles the curve describes. The
    repository did not record this. Two observations establish it:

    - The CO cost that introduced the file (NeuMove_MyoReflex, 2024) compared only the left-leg
      muscles with the unshifted curves, over strides from left heel strike.
    - The timing of the curves is that of normal walking from heel strike: GLU and VAS peak at 6%,
      GAS at 39%, SOL at 42%, HFL at 51%, RF at 58%, BFSH at 73%, HAM at 87%, and TA at 99% to 0%.

    Over strides that start at the other leg's heel strike, a leg's curve is shifted by half a
    cycle (``phase_shift``).

Normalization
    Dimensionless, 0.01 to 0.86. 0.01 is the floor of the inactive periods. The repository does not
    record how the published curves were scaled (for example, to the peak of each muscle or to a
    maximal voluntary contraction), and this could not be established. Compare shapes and timing
    with the activations, not magnitudes.

Muscle mapping
    ``MUSCLE_GROUPS`` maps the muscles of the 22- and 26-muscle models (one muscle per group) and
    of the 80-muscle model to the groups of the reflex controller. EDL and FDL (toe extensors and
    flexors) have no reference EMG. HAB and HAD exist only in the 3D models.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

EMG_CSV = Path(__file__).resolve().parents[1] / "ctrl_optim" / "optim" / "ref_data" / "ref_EMG.csv"
EMG_GROUPS = ("HAB", "HAD", "HFL", "GLU", "HAM", "RF", "VAS", "BFSH", "GAS", "SOL", "TA")
N_SAMPLES = 100
LEGEND_LABEL = "reference EMG (normalized; Perry and Burnfield)"

_LUMPED = {
    "abd": "HAB",
    "add": "HAD",
    "iliopsoas": "HFL",
    "glutmax": "GLU",
    "hamstrings": "HAM",
    "rectfem": "RF",
    "vasti": "VAS",
    "bifemsh": "BFSH",
    "gastroc": "GAS",
    "soleus": "SOL",
    "tibant": "TA",
    "edl": None,
    "fdl": None,
}
_MYOLEG = {
    **{m: "HAB" for m in ("glmed1", "glmed2", "glmed3", "glmin1", "glmin2", "glmin3")},
    **{m: "HAD" for m in ("addbrev", "addlong", "addmagDist", "addmagIsch", "addmagMid", "addmagProx", "grac")},
    **{m: "HFL" for m in ("psoas", "iliacus")},
    **{m: "GLU" for m in ("glmax1", "glmax2", "glmax3")},
    **{m: "HAM" for m in ("bflh", "semimem", "semiten")},
    "recfem": "RF",
    **{m: "VAS" for m in ("vasint", "vaslat", "vasmed")},
    "bfsh": "BFSH",
    **{m: "GAS" for m in ("gasmed", "gaslat")},
    **{m: None for m in ("fdl", "fhl", "edl", "ehl")},
}
# Muscle name without its side suffix -> EMG group, or None for a muscle with no reference EMG.
MUSCLE_GROUPS = {**_MYOLEG, **_LUMPED}


@lru_cache(maxsize=None)
def _read(path: str) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",")
    if data.shape != (N_SAMPLES, len(EMG_GROUPS)):
        raise ValueError(f"{path}: expected {N_SAMPLES} x {len(EMG_GROUPS)} values, got {data.shape}")
    return data


def load_reference_emg(path: Optional[Path] = None) -> np.ndarray:
    """The reference EMG, [100, 11]: row k is k% of the gait cycle from the leg's heel strike."""
    return _read(str(path or EMG_CSV)).copy()


def muscle_group(muscle: str) -> Optional[str]:
    """EMG group of a muscle (side suffix ``_r``/``_l`` optional), or None if it has no reference EMG.

    Raises KeyError for a name that is not a muscle of the provided models.
    """
    base = muscle[:-2] if muscle[-2:] in ("_r", "_l") else muscle
    return MUSCLE_GROUPS[base]


def _side(leg: str) -> str:
    side = leg[0].lower()
    if side not in "lr":
        raise ValueError(f"leg must be left or right ('l', 'r', 'l_leg', 'r_leg'), got {leg!r}")
    return side


def phase_shift(leg: str, stride_start: str) -> int:
    """Samples to roll a leg's curve (``np.roll``) so that it runs over strides that start at the
    heel strike of ``stride_start``: 0 for the same leg, half a cycle for the other leg."""
    return 0 if _side(leg) == _side(stride_start) else N_SAMPLES // 2


def reference_curve(
    group: str,
    leg: str = "r",
    stride_start: str = "r",
    n_points: int = N_SAMPLES,
    emg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reference EMG of one group for one leg, over strides from the heel strike of ``stride_start``.

    With n_points = 100 the samples are the rows of the file (0 to 99% of the cycle). Any other
    n_points resamples the periodic curve on 0 to 100% inclusive (101 points: the reports' grid).
    """
    data = load_reference_emg() if emg is None else emg
    curve = np.roll(data[:, EMG_GROUPS.index(group)], phase_shift(leg, stride_start))
    if n_points == N_SAMPLES:
        return curve
    periodic = np.append(curve, curve[0])  # the cycle closes at 100%
    return np.interp(np.linspace(0, N_SAMPLES, n_points), np.arange(N_SAMPLES + 1), periodic)
