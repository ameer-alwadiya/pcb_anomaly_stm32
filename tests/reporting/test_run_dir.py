import os
import time

import pytest

from pcb_ae.config import Config
from pcb_ae.reporting import RunDir
from pcb_ae.reporting.run_dir import resolve_output_base


def test_create_makes_subfolders(tmp_path):
    run = RunDir.create(Config(output_dir=str(tmp_path), run_name="r1"))
    assert run.root == tmp_path / "pcb1" / "r1"
    assert all((run.root / d).is_dir() for d in ("plots", "tables", "images", "models"))


def test_default_name_is_timestamped(tmp_path):
    run = RunDir.create(Config(output_dir=str(tmp_path), img_size=96, latent_ch=8))
    assert run.root.name.endswith("_96px_lat8")


def test_open_picks_latest_trained_run(tmp_path):
    cfg = Config(output_dir=str(tmp_path))
    old, new = (RunDir.create(Config(output_dir=str(tmp_path), run_name=n)) for n in ("a", "b"))
    for i, r in enumerate((old, new)):
        (r.models / "model.keras").write_text("x")
        os.utime(r.models / "model.keras", (time.time() + i, time.time() + i))
    assert RunDir.open(cfg).root == new.root


def test_open_without_model_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunDir.open(Config(output_dir=str(tmp_path)))


def test_output_base_default_is_local_outside_colab():
    assert str(resolve_output_base(Config())) == "outputs"
