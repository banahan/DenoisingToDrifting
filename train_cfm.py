# -*- coding: utf-8 -*-
""" 
    train_cfm.py -> Conditional Flow-Matching Training and Inferencing 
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
import torch 
import random
from tqdm import tqdm
from generative.networks.nets import DiffusionModelUNet

from datasets import get_loaders
from utils import ensure_dir, pretty_print, MetricsLogger
from losses import loss_fn
from viz import do_viz, do_determinism, run_inference, run_inference_multiple 

# ========================= Model & Training configurations ===========================
EXPERIMENT_NAME = "Denoising2Drifting/cfm_mse"
MODE = "test_multiple" # "test" | "both" | "train"  

# DATA
DATA_CLASS = "manifest"
DATA_ROOT = "../Datasets/LSpine"
SOURCE_FOLDER = "NCCT"
TARGET_FOLDER = "T2"
EXTRA_CONDITIONS = {}
SELECT_CHANNEL = 2
IMAGE_SIZE = 512

INFER_SAMPLES = 25

# MODEL 
## Model dimension
MODEL_DIM = "2D"  

GEN_STEPS = 20
SPATIAL_DIMS = 2
BASE_CHANNELS = 32
NUM_CHANNELS = (1, 1, 2, 2, 4, 4)  # (32, 64, 64, 64) | (64, 64,  128, 128, 256, 256)
NUM_CHANNELS = [x*BASE_CHANNELS for x in NUM_CHANNELS]
NUM_RES_BLOCKS = 2
ATTENTION_LEVELS = [False, False, False, False, True, True]
NUM_HEAD_CHANNELS = 32 # 128 for open-ai unet | 8 default
RES_BLOCK_UPDOWN = False # True to copy open-ai unet
FLASH_ATTENTION =False  # set to True if any attention level is True, improves memory usage
WITH_CONDITION = False


# Run details
OUT_DIR = f"./outputs/{EXPERIMENT_NAME}"
DEBUG_INTERMEDIATE = False
ensure_dir(OUT_DIR, DEBUG_INTERMEDIATE, mode=MODE)
LOGGER = MetricsLogger(OUT_DIR, mode=MODE)
EPOCHS = 250
BATCH_SIZE = 12
LR = 1e-4
LOSS = "mse" # "mse" | "ssim" | "l1"
LOSS_KWARGS = {}
SEED = 5000 

# Vis settings
VIZ_FREQ = 1
VIZ_SAMPLES = min(4, BATCH_SIZE)
VIZ_INDX = 8
DET_FREQ = 1
DET_SAMPLES = 5

#========================= SPEEDUPS & MEMORY optims ==================================
USE_AMP = True
AMP_DTYPE = torch.bfloat16

#=============================== Training Functions =======================================

@torch.no_grad()
def euler_step(model, x_t, t_start, t_end):
    # delta_t shape (B, 1, 1, 1)
    delta_t = (t_end - t_start).view(-1, 1, 1, 1)

    # model si aspetta t come tensor (B,)
    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
        v_hat = model(x_t, t_start)

    x_t_noise = x_t[:, 0:1, :, :]  # [B, 1, H, W]
    x_t_cond = x_t[:, 1:, :, :]  # [B, 1+(cond channels), H, W],

    x_next_noise = x_t_noise + delta_t * v_hat

    x_next = torch.cat([x_next_noise, x_t_cond], dim=1)  # [B, 1+C, H, W]
    return x_next

@torch.no_grad()
def generate(model, condition, gen_steps: int = 20, generator=None):
    model.eval()
    device = condition.device
    B, _, H, W = condition.shape
    time_steps = torch.linspace(0.0, 1.0, gen_steps + 1, device=device)
    noise = torch.randn(
                (B, 1, H, W),
                device=device,
                dtype=condition.dtype,
                generator=generator
            )
    x = torch.cat([noise, condition], dim=1)
    for i in range(gen_steps):
        t_start = time_steps[i].expand(B)
        t_end = time_steps[i + 1].expand(B)
        x = euler_step(model, x, t_start, t_end)
    return x[:, 0:1]

def train_flow(model,  train_loader, val_loader, out_dir, device="cuda:0"):
    ckpt_dir = out_dir / "checkpoints"
    viz_dir = out_dir / "viz"
    det_dir = out_dir / "determinism"

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = loss_fn(LOSS, **LOSS_KWARGS, device=device)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    recon_loss_flag = False #True # ToDo: Automate this check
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

    best_val_loss = float('inf')

    print("Starting training...")
    for e in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        loss_dict = {}
        recon_losses = []  # not used if not using BT
        cr_losses = []  # not used if not using BT
        for batch in tqdm(train_loader, desc=f"Training epoch {e:3d}/{EPOCHS}"):   
            x_1 = batch["target"].to(device)  # [B, 1, H, W]
            x_0_cond = batch["input"].to(device)  # [B, 1, H, W]  # torch.randn_like(x_1).to(device)  # [B, 1, H, W]
            conditions = [batch[cond].to(device) for cond in EXTRA_CONDITIONS.keys()]

            x_0_noise = torch.randn_like(x_1).to(device)  # [B, 1, H, W] # changed here because x_0 is mutating now
            if len(conditions) > 0:
                x_0_cond = torch.cat([x_0_cond, *conditions], dim=1)

            # add the corresponding t1 to the second channel of x_0
            B = x_1.shape[0]
            t = torch.rand(B, device=device)  # B
            t_img = t.view(B, 1, 1, 1)  # [B, 1, 1, 1] for broadcasting

            x_t_img = (1 - t_img) * x_0_noise + t_img * x_1  # [B, 1, H, W]
            x_t = torch.cat([x_t_img, x_0_cond], dim=1)  # [B, 1+C, H, W]

            dx_t = x_1 - x_0_noise  # [B, 1, H, W]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                pred = model(x_t, t)  # [B, 1, H, W]
                    
                if not recon_loss_flag:
                    loss, recon_loss, cr_loss = criterion(pred, dx_t,)
                    recon_losses.append(recon_loss.item())
                    cr_losses.append(cr_loss.item())
                elif recon_loss_flag:
                    x1_hat = x_t_img + (1-t_img)*pred
                    loss, recon_loss, cr_loss = criterion(pred, dx_t,  x1_hat=x1_hat, recon_target=x_1)
                    recon_losses.append(recon_loss.item())
                    cr_losses.append(cr_loss.item())
                else:
                    loss = criterion(pred, dx_t)
                train_losses.append(loss.item())
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        val_losses = []
        val_recon_losses = []
        val_cr_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x_1 = batch["target"].to(device)
                x_0_cond = batch["input"].to(device)
                conditions = [batch[cond].to(device) for cond in EXTRA_CONDITIONS.keys()]

                if len(conditions) > 0:
                    x_0_cond = torch.cat([x_0_cond, *conditions], dim=1)

                x_0_noise = torch.randn_like(x_1).to(device)  # [B, 1, H, W]
                B = x_1.shape[0]
                t = torch.rand(B, device=device)
                t_img = t.view(B, 1, 1, 1)
                x_t_img = (1 - t_img) * x_0_noise + t_img * x_1
                x_t = torch.cat([x_t_img, x_0_cond], dim=1)  # [B, 1+C, H, W]
                dx_t = x_1 - x_0_noise
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    pred = model(x_t, t)
                    
                    if not recon_loss_flag:
                        loss, val_recon_loss, val_cr_loss = criterion(pred, dx_t, )
                        val_recon_losses.append(val_recon_loss.item())
                        val_cr_losses.append(val_cr_loss.item())
                    elif recon_loss_flag:
                        x1_hat = x_t_img + (1-t_img)*pred
                        loss, val_recon_loss, val_cr_loss = criterion(pred, dx_t,  x1_hat=x1_hat, recon_target=x_1)
                        val_recon_losses.append(val_recon_loss.item())
                        val_cr_losses.append(val_cr_loss.item())
                    else:
                        loss = criterion(pred, dx_t)
                    val_losses.append(loss.item())
        batch_val_loss = sum(val_losses) / len(val_losses)
        train_loss = sum(train_losses) / len(train_losses)
        scheduler.step()

        log_dict = {
                "epoch": e,
                "train_loss": train_loss,
                "val_loss": batch_val_loss,
            }

        LOGGER.log(log_dict)
        ckpt = {
                "epoch": e,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }

        torch.save(ckpt, ckpt_dir / "last.pt")
        if batch_val_loss < best_val_loss:
            best_val_loss = batch_val_loss
            torch.save(ckpt, ckpt_dir / "best.pt")
            print(co(f"\t\t Best model saved at epoch {e} \t (valid={best_val_loss:.6f})", 'cyan', attrs=['bold']))

        if e % VIZ_FREQ == 0:
            with torch.no_grad():
                do_viz(callback_fn = generate,
                               model=model,
                               condition=val_cond,
                               target=val_op,
                               dirname=viz_dir,
                               epoch=e,
                               gen_steps=GEN_STEPS
                           )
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
                               base_seed=SEED
                           )
    LOGGER.close()
    print("Training complete!!!\n\n")


def main():
    start_ = dt.now()
    print(co(f"Start Time:\t  {start_}", 'cyan', attrs=['bold']))
    
    training_configurations = {
                    "model_name": "CFM",
                    "experiment_name": EXPERIMENT_NAME,
                    "epochs": EPOCHS,
                    "mode": MODE,
                    "select_channel": SELECT_CHANNEL,
                    "image_size": IMAGE_SIZE,
                    "model_dim": MODEL_DIM,
                    "spatial_dims": SPATIAL_DIMS,
                    "base_channels": BASE_CHANNELS,
                    "num_channels": NUM_CHANNELS,
                    "num_head_channels": NUM_HEAD_CHANNELS,
                    "resblock_updown": RES_BLOCK_UPDOWN,
                    "num_res_blocks": NUM_RES_BLOCKS,
                    "attention_levels": ATTENTION_LEVELS,
                    "use_flash_attention": FLASH_ATTENTION,
                    "gen_steps": GEN_STEPS,
                    "with_condition": WITH_CONDITION,
                    "out_dir": OUT_DIR,
                    "batch_size": BATCH_SIZE,
                    "lr": LR,
                    "loss": LOSS,
                    "loss_kwargs": LOSS_KWARGS,
                    "seed": SEED,
                    "viz_indx": VIZ_INDX,
                }
    out_dir = Path(OUT_DIR)
    random.seed(SEED)
    torch.manual_seed(SEED)

    print(co(f"\n\t Experiment Output Direcory: \n\t\t{out_dir}", 'magenta', attrs=['bold']))

    pretty_print(training_configurations, out_dir / f"{MODE}_config.json")

    if MODEL_DIM == "2D":
        n_slices = 1
    else:
        raise ValueError(f"Invalid model dimension: {MODEL_DIM}")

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

    model = DiffusionModelUNet(
                spatial_dims=SPATIAL_DIMS,
                num_channels=NUM_CHANNELS,
                num_res_blocks=NUM_RES_BLOCKS,
                attention_levels=ATTENTION_LEVELS,
                num_head_channels=NUM_HEAD_CHANNELS,
                resblock_updown=RES_BLOCK_UPDOWN,
                with_conditioning=WITH_CONDITION,
                use_flash_attention=FLASH_ATTENTION,
                out_channels=1,
                in_channels=n_slices + 1 + len(EXTRA_CONDITIONS or {}),  # +1 for noise + len(EXTRA_CONDITIONS) for conditions
            )
    print("Model Summary:")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\tTotal Parameters: {total_params:,}")
    print("\n\n")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if MODE == "train":
        train_flow(model,
                   train_loader,
                   val_loader,
                   out_dir,
                   device)
    elif MODE == "test":
        last_ckpt = out_dir / "checkpoints" / "last.pt"
        model.load_state_dict(torch.load(last_ckpt, map_location=device)["model_state_dict"])
        run_inference(generate,
                      model,
                      test_loader,
                      device,
                      out_dir,
                      GEN_STEPS,
                      image_size=IMAGE_SIZE,
                      extra_conditions=list(EXTRA_CONDITIONS.keys())
                  )
    elif MODE == "both":
        print("\nTraining mode\n")
        train_flow(model,
                   train_loader,
                   val_loader,
                   out_dir,
                   device
               )
        print("\nTesting mode\n")
        run_inference(generate,
                      model,
                      test_loader,
                      device,
                      out_dir,
                      GEN_STEPS,
                      image_size=IMAGE_SIZE,
                      extra_conditions=list(EXTRA_CONDITIONS.keys())
                  )
    elif MODE == "test_multiple":
        print("\nTesting Multiple Mode\n")
        last_ckpt = out_dir / "checkpoints" / "last.pt"
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        
        run_inference_multiple(generate,
                               model,
                               test_loader,
                               device,
                               out_dir,
                               GEN_STEPS, 
                               infer_samples=INFER_SAMPLES,
                               image_size=IMAGE_SIZE,
                               extra_conditions=list(EXTRA_CONDITIONS.keys())
                           )
        
    elif  MODE == "train_test_multiple":
        print("Mode: Model Training and Multiple Test running after")
        print("\nTraining mode\n")
        train_flow(model,
                   train_loader,
                   val_loader,
                   out_dir,
                   device)
        print("\nTesting mode\n")
        run_inference_multiple(generate,
                               model,
                               test_loader,
                               device,
                               out_dir,
                               GEN_STEPS,
                               image_size=IMAGE_SIZE,
                               extra_conditions=list(EXTRA_CONDITIONS.keys())
                           )
    else: 
        raise ValueError(f"Invalid mode: {MODE}")
    
    print("Finité\n\n")
    
    finish_=dt.now()
    print(co(f"Start Time:\t\t  {start_}", 'yellow', attrs=['bold']))
    print(co(f"Finish Time:\t  {finish_}", 'yellow', attrs=['bold']))
    print(co(f"\n\tTrain Time: {finish_-start_}", 'magenta', attrs=['bold']))
    print(co(f"\t\t\t {(finish_-start_).seconds:,}", 'magenta', attrs=['bold']))

if __name__ == "__main__":
    main()

