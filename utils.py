# -*- coding: utf-8 -*-
""" 
    utils.py -> General Utility tools for "Denoising to Drifting"
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    
    Under review at MIDL 2027
"""
from pathlib import Path
import json
import csv
from termcolor import colored as co


class MetricsLogger:
    def __init__(self, output_dir: Path, mode: str = "train"):
        self.filename = Path(output_dir) / "training_logs.csv"
        # Only open (and truncate) during training; test/inference must not wipe logs.
        self.active = mode in ("train", "train_test_multiple", "both")
        self.writer = (
            open(self.filename, "w", newline="", encoding="utf-8") if self.active else None
        )
        print(f"\n\tLogger Check: {mode}\t {self.active}")

    def log(self, metrics):
        if not self.active:
            return
        writer = csv.DictWriter(self.writer, fieldnames=list(metrics.keys()))
        if not self.writer.tell():
            writer.writeheader()
        writer.writerow(metrics)
        pretty_print_metrics(metrics)
        self.writer.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            

def pretty_print_metrics(metrics):
    out_str = ""
    for k, v in metrics.items():
        if k != "epoch":
            out_str+=f" {k}: {v:.4f}\t "
    print(co(f"\t {out_str[:-2].replace('_', ' ')}", 'yellow', attrs=['bold']))

    
def pretty_print(obj, file_path, mode="train"):
    path = Path(file_path)

    def _default(o):
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False, default=_default)


def ensure_dir(path, debug=False, mode="train"):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "checkpoints").mkdir(exist_ok=True)
    (path / "viz").mkdir(exist_ok=True)
    (path / "determinism").mkdir(exist_ok=True)
    (path / "inference").mkdir(exist_ok=True)
    if debug:
        (path / "debug").mkdir(exist_ok=True)
    return path
