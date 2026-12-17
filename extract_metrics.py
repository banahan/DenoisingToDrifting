# -*- coding: utf-8 -*-
""" 
    extract_metrics.py -> Calculating computational metrics for a set of experiments
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    Under review at MIDL 2027
"""
import os
import cv2
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import pyiqa
import torch
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as MS_SSIM
from torchmetrics.image import PeakSignalNoiseRatio as PSNR
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as LPIPS
# from direct.functionals.hfen import HFENL2Loss

## Averaged samples or a single shot sample
MODE = 'average'  # 'average'| 'single-shot'   
SOURCE_DIR = "./Datasets/LSpine/"
OUTPUT_DIR = "./outputs/Denoising2Drifting"
MANIFEST = "manifest.json"

MODEL_COMPS = {
        ### Experiments to Compare:
        "Conditional Flow Matching" : "cfm_mse",
        "Diffusion": "diffusion_mse",
        "Generative Drifting 8x8": "drift_8x8",
        "Generative Drifting 32x32": "drift_32x32",
        "Generative Drifting ResNet18": "drift_resnet18",
        "Generative Drifting DenseNet": "drift_densenet121",
    }

METRICS_TO_COMPUTE = [
            "ssim",
            "ms_ssim",
            "psnr",
            "lpips",
            "cw_ssim",
            "fsim",
            "dists",
            "mae",
            "mse",
            "gmsd",
            #"hfen",
        ]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ssim = SSIM(data_range=1.0).to(DEVICE)
ms_ssim = MS_SSIM(data_range=1.0).to(DEVICE)
psnr = PSNR(data_range=1.0).to(DEVICE)
lpips = LPIPS(net_type="alex", normalize=True).to(DEVICE)
cw_ssim = pyiqa.create_metric("cw_ssim").to(DEVICE)
fsim = pyiqa.create_metric("fsim").to(DEVICE)
dists = pyiqa.create_metric("dists").to(DEVICE)
gmsd = pyiqa.create_metric("gmsd").to(DEVICE)
# hfen = HFENL2Loss(reduction="mean", kernel_size=15, sigma=2.5, norm=True).to(DEVICE)


def normalize_and_tensorize(img, dims: tuple = (512,512)):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.shape[:2] != dims:
        img = cv2.resize(img, dims)
    img_normalized = (img / 255.0).astype(np.float32)
    tensor = torch.from_numpy(img_normalized).to(DEVICE)
    return tensor.permute(2, 0, 1).unsqueeze(0)
    
def load_image(source_dir, output_dir, img_name):
    source_path = os.path.join(source_dir, img_name)
    output_path = os.path.join(output_dir, img_name)
    source_img = cv2.imread(source_path, cv2.IMREAD_UNCHANGED)
    output_img = cv2.imread(output_path, cv2.IMREAD_UNCHANGED)
    if source_img is None:
        raise ValueError
    if output_img is None:
        raise ValueError
    return normalize_and_tensorize(source_img), normalize_and_tensorize(output_img)

def main():
    with open(f"{SOURCE_DIR}{MANIFEST}", "r") as f:
        manifest = json.load(f)
    test_files = manifest["files"]["test"]
    results = {key: {} for key in MODEL_COMPS.keys()}
    pbar = tqdm(MODEL_COMPS.keys(), total=len(MODEL_COMPS.keys()))
    for model_comp in pbar:
        pbar.set_description(f"\tProcessing : {model_comp:50}")
        with torch.inference_mode():
            for file in test_files:
                source_img, output_img = load_image(
                        f"{SOURCE_DIR}/T2",
                        f"{OUTPUT_DIR}/{MODEL_COMPS[model_comp]}/inference/{MODE}",
                        file,
                    )
                ssim_score = ssim(source_img, output_img)
                ms_ssim_score = ms_ssim(source_img, output_img)
                psnr_score = psnr(source_img, output_img)
                lpips_score = lpips(source_img, output_img)
                cw_ssim_score = cw_ssim(source_img, output_img)
                fsim_score = fsim(source_img, output_img)
                dists_score = dists(source_img, output_img)
                gmsd_score = gmsd(source_img, output_img)
                # HFENL2Loss expects 1-channel; target is GT for stable normalization
                # src_gray = source_img.mean(dim=1, keepdim=True)
                # out_gray = output_img.mean(dim=1, keepdim=True)
                # hfen_score = hfen(out_gray, src_gray)
                mae_score = F.l1_loss(source_img, output_img)
                mse_score = F.mse_loss(source_img, output_img)
                results[model_comp][file] = {
                            "ssim": ssim_score.item(),
                            "ms_ssim": ms_ssim_score.item(),
                            "psnr": psnr_score.item(),
                            "lpips": lpips_score.item(),
                            "cw_ssim": cw_ssim_score.item(),
                            "fsim": fsim_score.item(),
                            "dists": dists_score.item(),
                            "mae": mae_score.item(),
                            "mse": mse_score.item(),
                            "gmsd": gmsd_score.item(),
                            # "hfen": hfen_score.item(),
                        }
            df = pd.DataFrame.from_dict(
                                    results[model_comp],
                                    orient="index",
                                )
            df.index.name = "file"
            df.to_csv(
                        os.path.join(
                            OUTPUT_DIR,
                            f"Calculated Metrics/{MODE}/{model_comp}.csv"
                        ),
                        float_format="%.6f",
                    )
            # Clear TorchMetrics accumulated state
            ssim.reset()
            ms_ssim.reset()
            psnr.reset()
            lpips.reset()

if __name__ == "__main__":
    main()
    