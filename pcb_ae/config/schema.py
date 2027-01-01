"""The Config dataclass: single source of truth for every setting."""
from __future__ import annotations

from dataclasses import asdict, dataclass


TEST_SUBSETS = ("all", "dev", "final")


SCORE_METHODS = ("mean", "patchmax", "topk")


DATA_SOURCES = ("drive", "url", "local")


@dataclass
class Config:
    # ---- model / training ----
    pcb_name: str = "pcb1"          # pcb1 | pcb2 | pcb3 | pcb4 (train one model per PCB type)
    img_size: int = 192             # multiple of 16. 96 = small and fast, larger sees smaller defects
    latent_ch: int = 16             # bottleneck channels. Fewer = stronger compression
    epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 1e-3
    val_fraction: float = 0.15      # share of good training images held out for validation / threshold
    seed: int = 42

    synthetic_defects: float = 0.0  # share of training images damaged on the input side only, so the model learns to repair
    pin_defects: float = 0.0        # share of training images that also get a missing, short or bent pin (needs align_boards)

    # ---- evaluation ----
    test_subset: str = "all"        # dev = half of the test boards, for comparing ideas | final = the other half | all

    # ---- input alignment ----
    align_boards: bool = False      # find the (blue) board, turn it pins-down and crop to it. Train and export must match
    pin_check: bool = False         # also check the four pins by brightness, next to the model (pcb1, needs align_boards)

    # ---- scoring ----
    # mean     : mean squared error over all pixels (cheapest on the MCU, dilutes small defects)
    # patchmax : max of the patch-averaged error map (the notebook's original "topk"; default)
    # topk     : mean of the worst `topk_fraction` pixels
    score_method: str = "patchmax"
    patch_size: int = 5             # used by "patchmax"
    topk_fraction: float = 0.01     # used by "topk"
    normalise_errors: bool = False  # weight each pixel's error by its typical error on good training images
    norm_floor: float = 0.5         # caps the weights at 1 / norm_floor; higher = gentler normalisation
    thresh_percentile: float = 99.0  # threshold = this percentile of validation-normal scores

    # ---- quantisation ----
    n_calib: int = 300              # images used to calibrate INT8 quantisation

    # ---- data ----
    data_source: str = "drive"      # drive: zip in Google Drive | url: download | local: archive or extracted folder
    drive_archive: str = ("/content/drive/MyDrive/Hardware & Software/Embedded Systems/"
                          "Edge AI & TinyML/VisA_20220922.zip")
    visa_url: str = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
    local_path: str = ""            # used when data_source == "local" (archive file or extracted directory)
    work_dir: str = "data/visa"     # where the chosen PCB is extracted

    # ---- outputs ----
    # Every run gets its own folder: <output_dir>/<pcb_name>/<run_name>/
    output_dir: str = ""            # "" = auto: Google Drive (pcb_anomaly_runs) when in Colab with Drive mounted, else ./outputs
    run_name: str = ""              # "" = new timestamped folder for train/all, latest run for export
    save_images: bool = True        # save an input | reconstruction | error | overlay image for every test image
    max_saved_images: int = 0       # 0 = all; N = at most N per outcome folder (hardest cases first)
    show_plots: bool = False        # also display plots/report in a notebook; files are always saved
    download_zip: bool = False      # Colab only: browser download of the whole run folder as a zip

    def __post_init__(self):
        if self.img_size % 16 != 0:
            raise ValueError("img_size must be a multiple of 16")
        if self.score_method not in SCORE_METHODS:
            raise ValueError(f"score_method must be one of {SCORE_METHODS}")
        if self.test_subset not in TEST_SUBSETS:
            raise ValueError(f"test_subset must be one of {TEST_SUBSETS}")
        if not 0 <= self.synthetic_defects <= 1:
            raise ValueError("synthetic_defects must be between 0 and 1")
        if not 0 <= self.pin_defects <= 1:
            raise ValueError("pin_defects must be between 0 and 1")
        if (self.pin_defects > 0 or self.pin_check) and not self.align_boards:
            raise ValueError("pin_defects and pin_check need align_boards, because they use fixed pin positions")
        if self.pin_check and self.img_size < 192:
            raise ValueError("pin_check needs img_size >= 192: pins are too thin in smaller images")
        if self.norm_floor <= 0:
            raise ValueError("norm_floor must be > 0")
        if self.data_source not in DATA_SOURCES:
            raise ValueError(f"data_source must be one of {DATA_SOURCES}")
        if self.data_source == "local" and not self.local_path:
            raise ValueError("data_source='local' needs local_path")

    def to_dict(self) -> dict:
        return asdict(self)
