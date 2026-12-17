# -*- coding: utf-8 -*-
""" 
    viz.py -> Visualization and Inferencing Functions
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    
    Under review at MIDL 2027
"""
import os
from pathlib import Path
from datetime import datetime as dt
import numpy as np
import cv2
import torch
import torchvision
from tqdm import tqdm

@torch.no_grad()
def do_viz(callback_fn, model, condition, target, gen_steps, dirname, epoch, scale_fn=None):
    model.eval()
    generated = callback_fn(model, condition, gen_steps, generator=None)
    if scale_fn is not None:
        generated = scale_fn(generated)
        condition = scale_fn(condition)
        target = scale_fn(target)
    extras = condition[:, 1:]
    condition = condition[:, :1]

    panels = []
    for i in range(condition.shape[0]):
        masks_panels = [extras[i, j:j+1].cpu() for j in range(extras.shape[1])]
        panels.extend([condition[i].cpu(), *masks_panels, target[i].cpu(), generated[i].cpu()])
    grid = torchvision.utils.make_grid(torch.stack(panels, dim=0), nrow=3 + extras.shape[1], padding=1)
    torchvision.utils.save_image(grid, str(Path(dirname) / f"epoch_{epoch}.png"))

@torch.no_grad()
def do_determinism(callback_fn, model, condition, target, gen_steps, n_samples, dirname, epoch, scale_fn=None, base_seed=42):
    dets = []
    for i in range(n_samples):
        g = torch.Generator(device=condition.device)
        g.manual_seed(base_seed+i)
        dets.append(callback_fn(model, condition, gen_steps, g)[0])

    if scale_fn is not None:
        condition = scale_fn(condition)
        target = scale_fn(target)
        dets = [scale_fn(d) for d in dets]

    extras = condition[:, 1:]
    condition = condition[:, :1]

    stacked = torch.stack(dets, dim=0)
    mean_img = stacked.mean(dim=0)
    var = stacked.var(dim=0, unbiased=False)
    var_show = var / (var.max() + 1e-8)

    var_rgb = torch.cat([
            torch.ones_like(var_show),
            1 - var_show,
            1 - var_show,
        ], dim=0)

    # RGB for grid saving; extras shown as separate top-row panels
    cond_rgb = condition[0].repeat(3, 1, 1)
    extras_rgb = [extras[0, j : j + 1].repeat(3, 1, 1).cpu() for j in range(extras.shape[1])]
    target_rgb = target[0].repeat(3, 1, 1)
    mean_rgb = mean_img.repeat(3, 1, 1)
    samples = [s.repeat(3, 1, 1) for s in dets]

    top = [cond_rgb.cpu(), *extras_rgb, target_rgb.cpu(), mean_rgb.cpu(), var_rgb.cpu()]
    bottom = [s.cpu() for s in samples]

    n_top, n_bottom = len(top), len(bottom)
    n_cols = max(n_top, n_bottom)
    blank_space = torch.ones_like(cond_rgb.cpu())

    top += [blank_space] * (n_cols - n_top)
    bottom += [blank_space] * (n_cols - n_bottom)

    grid = torchvision.utils.make_grid(torch.stack(top + bottom, dim=0), nrow=n_cols, padding=1)
    torchvision.utils.save_image(grid, str(Path(dirname) / f"epoch_{epoch}.png"))

    
@torch.no_grad()
def run_inference(callback_fn, model, loader, device, out_dir, gen_steps, image_size, extra_conditions=[], mode="inference"):
    infer_dir = Path(out_dir) / mode
    infer_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    model.eval()

    for batch in tqdm(loader, desc="Inference"):
        condition = batch["input"].to(device)
        if extra_conditions:
            extras = [batch[k].to(device) for k in extra_conditions]
            condition = torch.cat([condition, *extras], dim=1)
        filename = batch["filename"]

        pred = callback_fn(model, condition, gen_steps=gen_steps)
        for i, name in enumerate(filename):
            stem = Path(name).stem
            path = infer_dir / f"{stem}.png"
            arr = pred[i].detach().float().cpu().numpy().reshape(image_size, image_size)
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            ok = cv2.imwrite(str(path), np.dstack([arr, arr, arr]))
            if not ok:
                raise OSError(f"Failed to write {path}")
    print("Inference completed")

@torch.no_grad()
def run_inference_multiple(callback_fn, model, loader, device, out_dir, gen_steps, image_size,
                           extra_conditions=[], infer_samples=5, base_seed=5000, break_point=1_000_000):
    infer_dir = Path(out_dir) / "inference"
    model.to(device)
    model.eval()
    infer_sample_folder_names = ['a','b','c','d','e','f','g','h','i','j','k','l','m',
                                 'n','o','p','q','r','s','t','u','v','w','x','y','z']
    if infer_samples > len(infer_sample_folder_names):
        raise ValueError(f"infer_samples must be <= {len(infer_sample_folder_names)}")
 
    sample_names = infer_sample_folder_names[:infer_samples]
    for name in sample_names:
        os.makedirs(infer_dir / name, exist_ok=True)
    os.makedirs(infer_dir / "avg", exist_ok=True)
    os.makedirs(infer_dir / "var", exist_ok=True)
    
    print(f"\n\t\t Running Inferencing for {infer_samples}\n")
    # ------------------------------------------------------------------ #
    # 1) Inference: one full pass over the loader per seed / sample set
    # ------------------------------------------------------------------ #
    with torch.no_grad():
        timer = []
        for idx, infer_no in enumerate(sample_names):
            tstart = dt.now()
            g = torch.Generator(device=device)
            g.manual_seed(base_seed + idx)
            for idx2, batch in enumerate(tqdm(loader, desc=f"Inference \t Seed: {base_seed+idx:4d}")):
                if idx2 == break_point:
                    break
                condition = batch["input"].to(device)
                if extra_conditions:
                    extras = [batch[k].to(device) for k in extra_conditions]
                    condition = torch.cat([condition, *extras], dim=1)
                filename = batch["filename"]
                pred = callback_fn(model=model, condition=condition, gen_steps=gen_steps, generator=g)
                for i, name in enumerate(filename):
                    stem = Path(name).stem
                    path = infer_dir / infer_no / f"{stem}.png"
                    arr = pred[i].detach().float().cpu().numpy().reshape(image_size, image_size)
                    arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
                    ok = cv2.imwrite(str(path), np.dstack([arr, arr, arr]))
                    if not ok:
                        raise OSError(f"Failed to write {path}")
            tstop=dt.now()-tstart
            timer.append(tstop.seconds)
    print("\n\t Inference completed \n")
 
    # ------------------------------------------------------------------ #
    # 2) Averaging: read the saved images back from disk, take a single
    #    channel (all three are identical) and average across sample sets
    # ------------------------------------------------------------------ #
    stems = sorted(p.stem for p in (infer_dir / sample_names[0]).glob("*.png"))
    avg_dir = infer_dir / "avg"
 
    for stem in tqdm(stems, desc="Averaging"):
        acc = None
        count = 0
        for infer_no in sample_names:
            path = infer_dir / infer_no / f"{stem}.png"
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise OSError(f"Failed to read {path}")
            ch = img[..., 0] if img.ndim == 3 else img   # single channel
            ch = ch.astype(np.float64)
            acc = ch if acc is None else acc + ch
            count += 1
 
        avg = np.clip(np.round(acc / count), 0, 255).astype(np.uint8)
        out_path = avg_dir / f"{stem}.png"
        ok = cv2.imwrite(str(out_path), np.dstack([avg, avg, avg]))
        if not ok:
            raise OSError(f"Failed to write {out_path}")
 
    print(f"\n\t Averaging completed ({len(stems)} images over {infer_samples} samples) \n")
    
    print("\n\n Timer Results:")
    for infertime in timer:
        print(f"{infertime:0.02f},")
    print("\n")

