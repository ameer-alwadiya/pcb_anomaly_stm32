from pcb_ae.reporting.insights import generate


def base(**over):
    r = {"method": "patchmax", "img_size": 192, "thresh_percentile": 99.0,
         "auc_f": {"mean": .8, "patchmax": .96, "topk": .9}, "auc_q": {"mean": .8, "patchmax": .95, "topk": .9},
         "threshold": 0.01, "op": {"tp": 90, "fn": 10, "fp": 1, "tn": 99, "recall": .9, "false_positive_rate": .01,
                                   "precision": .99, "f1": .94},
         "float_kb": 380, "int8_kb": 110, "arena_est": 100 * 1024, "params": 10000, "macs": 5e6,
         "median_good": 0.002, "median_bad": 0.02, "worst_fn": [("a.JPG", 0.003)], "worst_fp": [],
         "n_train": 800, "n_val": 140, "n_test": 200, "n_defective": 100,
         "train_info": {"epochs_run": 50, "max_epochs": 200, "best_epoch": 38, "best_val_loss": 1e-3,
                        "train_loss_at_best": 9e-4, "train_seconds": 600}}
    r.update(over)
    return r


def levels(r):
    return {i.title: i.level for i in generate(r)}


def test_good_run():
    lv = levels(base())
    assert lv["Detection quality"] == "good" and lv["Quantisation"] == "good"


def test_weak_auroc_and_quant_drop_flagged():
    lv = levels(base(auc_q={"mean": .5, "patchmax": .6, "topk": .5}))
    assert lv["Detection quality"] == "bad" and lv["Quantisation"] == "warn"


def test_noisy_threshold_and_max_epochs_flagged():
    r = base(n_val=50)
    r["train_info"]["epochs_run"] = 200
    lv = levels(r)
    assert lv["Threshold stability"] == "warn" and lv["Training"] == "warn"


def test_better_method_suggested():
    r = base(auc_q={"mean": .8, "patchmax": .85, "topk": .93})
    assert any("topk" in i.text and i.title == "Score method" for i in generate(r))
