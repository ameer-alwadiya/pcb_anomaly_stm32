import json

import pytest

from pcb_ae.cli import build_parser
from pcb_ae.config import Config, config_from_args


def parse(*argv):
    return config_from_args(build_parser().parse_args(["all", *argv]))


def test_defaults_valid():
    assert Config().img_size % 16 == 0


@pytest.mark.parametrize("kwargs", [{"img_size": 100}, {"score_method": "nope"}, {"data_source": "local"}])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_cli_overrides():
    cfg = parse("--pcb-name", "pcb3", "--img-size", "96", "--show-plots", "--thresh-percentile", "99.5")
    assert (cfg.pcb_name, cfg.img_size, cfg.show_plots, cfg.thresh_percentile) == ("pcb3", 96, True, 99.5)
    assert cfg.epochs == Config().epochs


def test_json_file_then_cli_override(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"pcb_name": "pcb2", "img_size": 128, "latent_ch": 8}))
    cfg = parse("--config", str(f), "--latent-ch", "4")
    assert (cfg.pcb_name, cfg.img_size, cfg.latent_ch) == ("pcb2", 128, 4)


def test_unknown_key_in_file_rejected(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"not_a_field": 1}))
    with pytest.raises(ValueError):
        parse("--config", str(f))


def test_shipped_presets_are_valid():
    from pathlib import Path
    for p in Path("configs").glob("*.json"):
        assert parse("--config", str(p)).pcb_name.startswith("pcb")
