# -*- coding: utf-8 -*-
""" 
    train_drift_encoder.py -> Generative Drfiting Modelling with Encoder Features Training and Inferencing
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    Under review at MIDL 2027
"""
from pathlib import Path
from datetime import datetime as dt
from termcolor import colored as co
import random
import torch
import torch.nn.functional as F
from tqdm import tqdm
from generative.networks.nets import DiffusionModelUNet

from datasets import get_loaders
from utils import ensure_dir, pretty_print, MetricsLogger
from losses import loss_fn
from viz import do_viz, do_determinism, run_inference, run_inference_multiple
from similarity_kernels import DriftFeatureEncoder

# ========================= Model & Training configurations ===========================
# Drifting Model (Deng et al., "Generative Modeling via Drifting", arXiv:2602.04770)
# One-step generator f(noise, NCCT) -> T2, trained with the drifting-field loss:
#   L = || phi(x) - sg( phi(x) + V_{p,q}(phi(x)) ) ||^2 ,  x = f(eps | c)
# p = data T2 for condition c (paired GT), q = generated T2 samples for the same condition.

EXPERIMENT_NAME = "Denoising2Drifting/drift_resnet18"
MODE = "train" #"train" # "test" | "both" | "train_multiple" 

# DATA
DATA_CLASS = "manifest"
DATA_ROOT = "../Datasets/LSpine"
SOURCE_FOLDER = "NCCT"#  # set to the NCCT folder name in your manifest
TARGET_FOLDER = "T2"
# EXTRA_CONDITIONS = {"tmax": "TMX"} # {condition_name: folder_name} # {} when no condition wanted
EXTRA_CONDITIONS = {}
SELECT_CHANNEL = 2
IMAGE_SIZE = 512
INFER_SAMPLES = 25

# MODEL
## Model dimension
MODEL_DIM = "2D" 

CLIP_RANGE = [0.0, 1.0] # output range, applied to generated samples at inference only
GEN_STEPS = 1           # drifting models are one-step (1-NFE) generators
SPATIAL_DIMS = 2
BASE_CHANNELS = 32
NUM_CHANNELS = (1, 1, 2, 2, 4, 4)  # (32, 64, 64, 64) | (64, 64,  128, 128, 256, 256)
NUM_CHANNELS = [x*BASE_CHANNELS for x in NUM_CHANNELS]
NUM_RES_BLOCKS = 2
ATTENTION_LEVELS = [False, False, False, False, True, True]
NUM_HEAD_CHANNELS = 8 # 128 for open-ai unet | 8 default
RES_BLOCK_UPDOWN = False # True to copy open-ai unet
FLASH_ATTENTION = False #any(ATTENTION_LEVELS)  # set to True if any attention level is True, improves memory usage
WITH_CONDITION = False

# DRIFTING
NUM_GEN_PER_COND = 4                 # generated samples per condition (negatives); must be >= 2. Effective batch = BATCH_SIZE * NUM_GEN_PER_COND
DRIFT_TEMPS = (0.02, 0.05, 0.2)      # kernel temperatures (paper default); normalised drifts are summed
DRIFT_SCALES = (1, 2, 4, 8)          # image downsampling factors at which drift features are built
DRIFT_PATCH = 4                      # patch size (per scale) -> one feature vector per patch location
GEN_TIMESTEP = 0                     # UNet is reused as a one-step generator; timestep embedding held constant
RECON_WEIGHT = 0.0                   # optional paired L(LOSS) anchor on generated samples (0 = pure drifting)

# Run details
OUT_DIR = f"./outputs/{EXPERIMENT_NAME}"
DEBUG_INTERMEDIATE = False     # visualizing the prediction for visualisation purposes
ensure_dir(OUT_DIR, debug=DEBUG_INTERMEDIATE, mode=MODE)
LOGGER = MetricsLogger(OUT_DIR, mode=MODE)
EPOCHS = 250
BATCH_SIZE = 2   # conditions per batch (each produces NUM_GEN_PER_COND samples)
LR = 1e-4
LOSS = "mse" # "mse" | "ssim" | "l1"   -> used for validation metric / best ckpt (and RECON_WEIGHT anchor)
SIMILARITY_KERNEL = "resnet18" # "pixel" | "resnet18" | "densenet121"
REDUCTION = "sum" if SIMILARITY_KERNEL =='pixel' else "mean"

assert SIMILARITY_KERNEL!="pixel",\
    "\n\nPlease use the drifting_pixel.py program instead - Use the alternative one instead\n\n"

LOSS_KWARGS = {}

SEED = 5000

# Vis settings
VIZ_FREQ = 1
VIZ_SAMPLES = min(4, BATCH_SIZE)
VIZ_INDX = 8
DET_FREQ = 1
DET_SAMPLES = 5

#======================== SPEEDUPS & MEMORY optims ==================================
USE_AMP = True
AMP_DTYPE = torch.bfloat16

# ------------------- Drifting field ------------------------------------------------------
@torch.no_grad()
def compute_V(x, y_pos, y_neg, T):
    """Algorithm 2 of the paper, batched over a leading dim M.
    x: [M, N, D] generated, y_pos: [M, Np, D] data, y_neg: [M, N, D] generated (y_neg is x)."""
    N, Np = x.shape[1], y_pos.shape[1]
    dist_pos = torch.cdist(x, y_pos)                                    # [M, N, Np]
    dist_neg = torch.cdist(x, y_neg)                                    # [M, N, N]
    dist_neg = dist_neg + torch.eye(N, device=x.device, dtype=x.dtype) * 1e6  # ignore self as negative
    logit = torch.cat([-dist_pos, -dist_neg], dim=-1) / T               # [M, N, Np+N]
    A = torch.sqrt(logit.softmax(dim=-1) * logit.softmax(dim=-2))       # normalise along both dimensions
    A_pos, A_neg = A[..., :Np], A[..., Np:]
    W_pos = A_pos * A_neg.sum(dim=-1, keepdim=True)
    W_neg = A_neg * A_pos.sum(dim=-1, keepdim=True)
    return W_pos @ y_pos - W_neg @ y_neg                                # [M, N, D]

def drift_loss(gen, target, n_gen, drift_features):
    """gen: [B*G, 1, H, W] (with grad, grouped per condition), target: [B, 1, H, W].
    Runs the drifting loss independently per condition (paper's class-conditional recipe) and per location."""
    B = target.shape[0]
    # positives need no grad; compute first so peak VRAM is only one DenseNet graph at a time
    with torch.no_grad():
        f_pos = drift_features(target.float())
    f_gen = drift_features(gen.float())
    total, drift_norm = 0.0, 0.0
    for name in f_gen:
        fx, fp = f_gen[name], f_pos[name]
        L, D = fx.shape[1], fx.shape[2]
        fx = fx.view(B, n_gen, L, D).permute(0, 2, 1, 3).reshape(B * L, n_gen, D)  # [B*L, G, D]
        fp = fp.view(B, 1, L, D).permute(0, 2, 1, 3).reshape(B * L, 1, D)          # [B*L, 1, D]
        with torch.no_grad():
            x, yp = fx.detach(), fp.detach()
            # feature normalisation (A.6): mean pairwise distance ~ sqrt(D), shared over locations
            d_pos = torch.cdist(x, yp)
            d_neg = torch.cdist(x, x)
            off = 1.0 - torch.eye(n_gen, device=x.device)
            mean_dist = (d_pos.sum() + (d_neg * off).sum()) / (d_pos.numel() + off.sum() * d_neg.shape[0])
            S = (mean_dist / D ** 0.5).clamp_min(1e-6)
            xn, ypn = x / S, yp / S
            V_sum = torch.zeros_like(xn)
            for tau in DRIFT_TEMPS:
                V = compute_V(xn, ypn, xn, tau * D ** 0.5)
                lam = V.pow(2).mean().sqrt().clamp_min(1e-8)   # drift normalisation: E[||V||^2 / D] = 1
                V_sum = V_sum + V / lam
                drift_norm += V.pow(2).mean().item()
            x_drifted = xn + V_sum
        # sum / (#generated pixels): per-element weighting, so tiny features (global/patch stats) don't dominate the gradient
        drift = F.mse_loss(fx / S, x_drifted, reduction=REDUCTION)
        if REDUCTION == "sum":
            total = total + drift/gen.numel()
        else:
            total = total + drift
    return total, drift_norm / (len(f_gen) * len(DRIFT_TEMPS))


# ------------------- Model training ------------------------------------------------------
def generator_forward(model, condition, noise):
    t = torch.full((noise.shape[0],), GEN_TIMESTEP, device=noise.device).long()
    return model(torch.cat([noise, condition], dim=1), timesteps=t)


def make_generate_fn():
    @torch.no_grad()
    def generate_wrapped(model, condition,generator=None): 
        B, _, H, W = condition.shape
        noise = torch.randn((B, 1, H, W), device=condition.device, dtype=condition.dtype, generator=generator)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            sample = generator_forward(model, condition, noise)
        return sample.float().clamp(CLIP_RANGE[0], CLIP_RANGE[1])
    return generate_wrapped


def train_drifting(model, train_loader, val_loader, out_dir, drift_features, device="cuda:0"):
    assert NUM_GEN_PER_COND >= 2, "Drifting needs >= 2 generated samples per condition (negatives)"
    ckpt_dir = out_dir / "checkpoints"
    viz_dir = out_dir / "viz"
    det_dir = out_dir / "determinism"

    model = model.to(device)
    if hasattr(drift_features, "to"):
        drift_features = drift_features.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = loss_fn(LOSS, **LOSS_KWARGS, device=device)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                                    optimizer,
                                    T_max=EPOCHS,
                                    eta_min=1e-6
                                )

    for idx, batch in enumerate(val_loader):
        if idx==VIZ_INDX:
            val_data = batch
            break

    viz_samples = min(VIZ_SAMPLES, val_data["input"].shape[0])
    val_in = val_data["input"][:viz_samples].to(device)
    val_op = val_data["target"][:viz_samples].to(device)

    if EXTRA_CONDITIONS:
        val_cond = torch.cat([val_in, *[val_data[cond][:viz_samples].to(device) for cond in EXTRA_CONDITIONS.keys()]], dim=1)
    else:
        val_cond = val_in

    best_val_loss = float("inf")
    generate = make_generate_fn()

    for e in range(1, EPOCHS+1):
        model.train()
        train_losses = []
        drift_norms = []
        for batch in tqdm(train_loader, desc=f"Training epoch {e}"):
            t2_targets = batch["target"].to(device)  # [B, 1, H, W]
            ncct_cond = batch["input"].to(device)  # [B, 1, H, W]
            conditions = [batch[cond].to(device) for cond in EXTRA_CONDITIONS.keys()]
            if len(conditions) > 0:
                train_cond = torch.cat([ncct_cond, *conditions], dim=1)
            else:
                train_cond = ncct_cond

            # G samples per condition, grouped contiguously: [c0 g0..gG-1, c1 g0.., ...]
            gen_cond = train_cond.repeat_interleave(NUM_GEN_PER_COND, dim=0)
            noise = torch.randn((gen_cond.shape[0], 1, *t2_targets.shape[2:]), device=device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                gen = generator_forward(model, gen_cond, noise)
            loss, drift_norm = drift_loss(gen.float(), t2_targets, NUM_GEN_PER_COND, drift_features)
            if RECON_WEIGHT > 0:
                loss = loss + RECON_WEIGHT * criterion(gen.float(), t2_targets.repeat_interleave(NUM_GEN_PER_COND, dim=0))
            train_losses.append(loss.item())
            drift_norms.append(drift_norm)

            loss.backward()
            optimizer.step()
        # Validation: one-step generation vs paired GT (the normalised drift loss is ~constant by construction)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                t2_targets = batch["target"].to(device)
                ncct_cond = batch["input"].to(device)
                conditions = [batch[cond].to(device) for cond in EXTRA_CONDITIONS.keys()]
                if len(conditions) > 0:
                    v_cond = torch.cat([ncct_cond, *conditions], dim=1)
                else:
                    v_cond = ncct_cond
                pred = generate(model, v_cond)
                val_losses.append(criterion(pred, t2_targets.float()).item())
        batch_val_loss = sum(val_losses) / len(val_losses)

        train_loss = sum(train_losses) / len(train_losses)

        log_dict = {
                "epoch": e,
                "train_loss": train_loss,
                "drift_norm": sum(drift_norms) / len(drift_norms),  # raw (un-normalised) drift; -> 0 at equilibrium
                "val_loss": batch_val_loss,
            }
        LOGGER.log(log_dict)

        lr_scheduler.step()

        ckpt = {
                "epoch": e,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }

        torch.save(ckpt, ckpt_dir / "last.pt")
        if batch_val_loss < best_val_loss:
            best_val_loss = batch_val_loss
            torch.save(ckpt, ckpt_dir / "best.pt")
            print(co(f"\t\t Best model saved at epoch {e} \t (valid={best_val_loss:.6f})",
                     'cyan', attrs=['bold']))

        # Checkpoint
        if e % VIZ_FREQ == 0:
            with torch.no_grad():
                do_viz(callback_fn = generate,
                       model=model,
                       condition=val_cond,
                       target=val_op,
                       dirname=viz_dir,
                       epoch=e,
                       gen_steps=GEN_STEPS)

        if e % DET_FREQ == 0:
            with torch.no_grad():
                do_determinism(callback_fn = generate,
                               model=model,
                               condition=val_cond[:1],
                               target=val_op[:1],
                               dirname=det_dir,
                               epoch=e,
                               gen_steps=GEN_STEPS,
                               n_samples=DET_SAMPLES,
                               base_seed=SEED)

        # viz/det + DenseNet training sit near the VRAM ceiling; free cached blocks before next epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    LOGGER.close()
    print("Training completed")



def main():
    start_ = dt.now()
    print(co(f"Start Time:\t  {start_}", 'cyan', attrs=['bold']))
    training_configurations = {
                "model_name": "Drift",
                "experiment_name": EXPERIMENT_NAME,
                "epochs": EPOCHS,
                "clip_range": CLIP_RANGE,
                "mode": MODE,
                "similarity_kernel": SIMILARITY_KERNEL,
                "select_channel": SELECT_CHANNEL,
                "extra_conditions": EXTRA_CONDITIONS,
                "image_size": IMAGE_SIZE,
                "model_dim": MODEL_DIM,
                "spatial_dims": SPATIAL_DIMS,
                "base_channels": BASE_CHANNELS,
                "num_channels": NUM_CHANNELS,
                "num_res_blocks": NUM_RES_BLOCKS,
                "attention_levels": ATTENTION_LEVELS,
                "num_head_channels": NUM_HEAD_CHANNELS,
                "resblock_updown": RES_BLOCK_UPDOWN,
                "use_flash_attention": FLASH_ATTENTION,
                "inference_steps": GEN_STEPS,
                "with_condition": WITH_CONDITION,
                "num_gen_per_cond": NUM_GEN_PER_COND,
                "drift_temps": DRIFT_TEMPS,
                "drift_scales": DRIFT_SCALES,
                "drift_patch": DRIFT_PATCH,
                "gen_timestep": GEN_TIMESTEP,
                "recon_weight": RECON_WEIGHT,
                "out_dir": OUT_DIR,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "loss": LOSS,
                "loss_kwargs": LOSS_KWARGS if LOSS == "patchwise" else None,
                "seed": SEED,
                "viz_indx": VIZ_INDX,
            }

    out_dir = Path(OUT_DIR)
    random.seed(SEED)
    torch.manual_seed(SEED)
    pretty_print(training_configurations, out_dir / f"{MODE}_config.json")

    if MODEL_DIM == "2D":
        n_slices = 1
    else:
        raise ValueError(f"Invalid model dimension: {MODEL_DIM}")

    # One-step generator: input = [noise, NCCT(, extra conds)], output = T2
    model = DiffusionModelUNet(
                    spatial_dims=SPATIAL_DIMS,
                    num_channels=NUM_CHANNELS,
                    attention_levels=ATTENTION_LEVELS,
                    num_res_blocks=NUM_RES_BLOCKS,
                    num_head_channels=NUM_HEAD_CHANNELS,
                    resblock_updown=RES_BLOCK_UPDOWN,
                    with_conditioning=WITH_CONDITION,
                    use_flash_attention=FLASH_ATTENTION,
                    in_channels=n_slices + len(EXTRA_CONDITIONS) + 1,
                    out_channels=1
                )

    print("Model Summary:")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\tTotal Parameters: {total_params:,}")
    print("\n\n")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_loaders(
                    data_class=DATA_CLASS,
                    root=DATA_ROOT,
                    source_folder=SOURCE_FOLDER,
                    target_folder=TARGET_FOLDER,
                    select_channel=SELECT_CHANNEL,
                    image_size=IMAGE_SIZE,
                    batch_size=BATCH_SIZE,
                    num_workers=4,
                    pin_memory=True,
                    persistent_workers=True,
                    conditions=EXTRA_CONDITIONS,
                )

    drift_kwargs = {}
    if SIMILARITY_KERNEL == "pixel":
        drift_kwargs = {
                    "drift_scales": DRIFT_SCALES,
                    "drift_patch": DRIFT_PATCH
                }
    if SIMILARITY_KERNEL == "densenet121":
        drift_kwargs = {
                    "ckpt_path": "./encoder_models/DenseNet121.pt"
                }
    
    drift_features = DriftFeatureEncoder(kernel_name=SIMILARITY_KERNEL, **drift_kwargs)
    
    if MODE == "train":
        train_drifting(model,
                       train_loader,
                       val_loader,
                       out_dir,
                       drift_features,
                       device=device
                   )
    elif MODE == "test":
        last_ckpt = out_dir / "checkpoints" / "last.pt"
        model.load_state_dict(torch.load(last_ckpt, map_location=device)["model_state_dict"])
        model = model.to(device).eval()
        generate = make_generate_fn()
        run_inference(generate, model, test_loader, device, out_dir, GEN_STEPS, IMAGE_SIZE, list(EXTRA_CONDITIONS.keys()))
    elif MODE == "both":
        print("\nTraining mode\n")
        train_drifting(model,
                       train_loader,
                       val_loader,
                       out_dir,
                       drift_features,
                       device=device
                     )
        print("\nTesting mode\n")
        model.eval()
        generate = make_generate_fn()
        run_inference(generate,
                      model,
                      test_loader,
                      device,
                      out_dir,
                      GEN_STEPS,
                      IMAGE_SIZE,
                      list(EXTRA_CONDITIONS.keys())
                 )
    elif MODE == "test_multiple":
        print("\nTesting Multiple Mode\n")
        last_ckpt = out_dir / "checkpoints" / "last.pt"
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        generate = make_generate_fn()
        run_inference_multiple(
                                generate,
                                model,
                                test_loader,
                                device,
                                out_dir,
                                GEN_STEPS,
                                image_size=IMAGE_SIZE,
                                extra_conditions=list(EXTRA_CONDITIONS.keys()),
                                infer_samples=INFER_SAMPLES,
                                base_seed=SEED,
                            )
    elif MODE == "train_test_multiple":
        print("Mode: Model Training and Multiple Test running after")
        print("\nTraining mode\n")
        train_drifting(model,
                       train_loader,
                       val_loader,
                       out_dir,
                       drift_features,
                       device=device
                     )
        print("\nTesting mode\n")
        generate = make_generate_fn()
        run_inference_multiple(
                                generate,
                                model,
                                test_loader,
                                device,
                                out_dir,
                                GEN_STEPS,
                                image_size=IMAGE_SIZE,
                                extra_conditions=list(EXTRA_CONDITIONS.keys()),
                                n_samples=DET_SAMPLES,
                                base_seed=SEED,
                            )
    else: 
        raise ValueError(f"Invalid mode: {MODE}")
        
    finish_=dt.now()
    print(co(f"Start Time:\t  {start_}", 'yellow', attrs=['bold']))
    print(co(f"Finish Time:\t  {finish_}", 'yellow', attrs=['bold']))
    print(co(f"Train Time: {finish_-start_}", 'magenta', attrs=['bold']))
    print(co(f"\t\t\t {(finish_-start_).seconds:,}", 'magenta', attrs=['bold']))

if __name__ == "__main__":
    main()

    