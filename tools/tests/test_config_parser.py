"""parse_bat_config reads the training configs the way the shell passes them to train.py."""

import pytest

from ctrl_optim.optim.optim_utils.config_parser import parse_bat_config


@pytest.mark.parametrize(
    ("suffix", "argument"),
    [
        ("sh", """'{"terrain":"slope","deg":8}'"""),
        ("sh", """'{"terrain": "slope", "deg": 8}'"""),
        ("bat", r'''"{\"terrain\":\"slope\",\"deg\":8}"'''),
    ],
)
def test_quoted_inline_terrain(tmp_path, suffix, argument):
    path = tmp_path / f"config.{suffix}"
    path.write_text(f"python train.py --msk myolegs22 --terrain {argument} --sim_time 20\n")

    config = parse_bat_config(str(path))

    assert config["slope_deg"] == 8
    assert config["sim_time"] == 20
