"""CO run provenance (ctrl_optim/optim/optim_utils/run_info.py) and the CMA-ES seed it records."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import cma
import numpy as np
import pytest

from ctrl_optim.optim.optim_utils.run_info import (
    RUN_INFO,
    check_cma_seed,
    collect_run_info,
    finish_run_info,
    write_run_info,
)

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("bad", [None, 0, -3])
def test_seed_must_be_positive(bad):
    with pytest.raises(ValueError):
        check_cma_seed(bad)


def test_run_info_records_seed_commit_and_wall_clock(tmp_path):
    info = collect_run_info(7, str(REPO), threads=4)
    assert info["cma_seed"] == 7 and info["threads"] == 4
    assert info["git_commit"] is None or len(info["git_commit"]) == 40  # None without git
    assert info["packages"]["cma"] == cma.__version__
    write_run_info(str(tmp_path), info)
    finish_run_info(str(tmp_path), info, generations=3, cost_best=1.5)
    saved = json.loads((tmp_path / RUN_INFO).read_text(encoding="utf-8"))
    assert saved["cma_seed"] == 7 and saved["generations"] == 3 and saved["wall_clock_s"] >= 0


def _first_ask(seed):
    es = cma.CMAEvolutionStrategy(np.zeros(5), 0.5, inopts={"seed": seed, "popsize": 6, "verbose": -9})
    return np.array(es.ask())


def test_cma_seed_fixes_the_samples():
    np.testing.assert_array_equal(_first_ask(3), _first_ask(3))
    assert not np.allclose(_first_ask(3), _first_ask(4))


def test_reseeding_fixes_a_continued_run():
    # train.py reseeds numpy after loading a pickle, because the pickle does not keep the generator.
    es = cma.CMAEvolutionStrategy(np.zeros(5), 0.5, inopts={"seed": 3, "popsize": 6, "verbose": -9})
    es.tell(es.ask(), list(range(6)))
    dump = pickle.dumps(es)

    def continued():
        resumed = pickle.loads(dump)
        np.random.seed(3)
        return np.array(resumed.ask())

    np.testing.assert_array_equal(continued(), continued())
