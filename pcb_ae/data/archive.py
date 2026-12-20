"""Locate and extract the VisA archive (Drive, URL or local)."""
from __future__ import annotations

import tarfile
import urllib.request
import zipfile
from pathlib import Path

from ..config import Config


def _mount_drive() -> None:
    try:
        from google.colab import drive
    except ImportError as exc:
        raise RuntimeError("data_source='drive' only works in Colab. "
                           "Use --data-source local or url elsewhere.") from exc
    drive.mount("/content/drive")


def _wanted(name: str, pcb: str) -> bool:
    parts = name.replace("\\", "/").split("/")
    return pcb in parts or "split_csv" in parts


def _extract(archive: Path, dest: Path, pcb: str) -> None:
    print("Extracting", pcb, "from", archive.name, "...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest, [m for m in z.namelist() if _wanted(m, pcb)])
    else:
        with tarfile.open(archive, "r:*") as t:
            members = [m for m in t if _wanted(m.name, pcb)]
            try:
                t.extractall(dest, members=members, filter="data")
            except TypeError:  # Python < 3.12 has no extraction filters
                t.extractall(dest, members=members)


def _find_pcb_dir(search_dir: Path, pcb: str) -> list[Path]:
    return [p for p in search_dir.rglob(pcb) if p.is_dir()]


def locate_dataset(cfg: Config) -> tuple[Path, Path | None]:
    """Return (root folder that contains the PCB folder, split CSV or None)."""
    work = Path(cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    search_dir, archive = work, None

    if cfg.data_source == "local":
        p = Path(cfg.local_path)
        if p.is_dir():
            search_dir = p
        else:
            archive = p
    elif cfg.data_source == "drive":
        _mount_drive()
        archive = Path(cfg.drive_archive)
    else:  # url
        archive = work.parent / "VisA_20220922.tar"
        if not archive.exists():
            print("Downloading VisA (about 2 GB) ...")
            urllib.request.urlretrieve(cfg.visa_url, archive)

    if archive is not None:
        if not archive.exists():
            raise FileNotFoundError(f"Archive not found: {archive}")
        if not _find_pcb_dir(search_dir, cfg.pcb_name):
            _extract(archive, search_dir, cfg.pcb_name)

    dirs = _find_pcb_dir(search_dir, cfg.pcb_name)
    if not dirs:
        raise FileNotFoundError(f"Could not find a '{cfg.pcb_name}' folder under {search_dir}")
    root = dirs[0].parent
    csvs = list(search_dir.rglob("1cls.csv"))
    return root, (csvs[0] if csvs else None)
