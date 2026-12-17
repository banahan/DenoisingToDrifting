# -*- coding: utf-8 -*-
""" 
    train_diffusion.py -> Diffusion modelling Training and Inferencing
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
from generative.networks.nets import DiffusionModelUNet
from generative.inferers import DiffusionInferer
from monai.networks.schedulers import DDIMScheduler
from tqdm import tqdm

from datasets import get_loaders
from utils import ensure_dir, pretty_print, MetricsLogger
from losses import loss_fn
from viz import do_viz, do_determinism, run_inference, run_inference_multiple

# ========================= Model & Training configurations ===========================

EXPERIMENT_NAME = "Denoising2Drifting/diffusion_mse"
MODE = "train" # "test" | "both" | "train"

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

SOLVER = DiffusionInferer
SCHEDULER = DDIMScheduler # DDIMScheduler | DDPMScheduler
OBJECTIVE = "sample" #  "sample" | "epsilon"
CLIP_RANGE = [0.0, 1.0] # [0.0, 1.0] | [-1.0, 1.0] # default in generative.networks.schedulers is [-1, 1] 
NUM_TRAIN_TIMESTEPS = 1000
GEN_STEPS = 50
SPATIAL_DIMS = 2
BASE_CHANNELS = 32
NUM_CHANNELS = (1, 1, 2, 2, 4, 4)  # (32, 64, 64, 64) | (64, 64,  128, 128, 256, 256)
NUM_CHANNELS = [x*BASE_CHANNELS for x in NUM_CHANNELS]
NUM_RES_BLOCKS = 2
ATTENTION_LEVELS = [False, False, False, False, True, True]
NUM_HEAD_CHANNELS = 32 # 128 for open-ai unet | 8 default
RES_BLOCK_UPDOWN = False # True to copy open-ai unet
FLASH_ATTENTION = False #any(ATTENTION_LEVELS)  # set to True if any attention level is True, improves memory usage
WITH_CONDITION = False


# Run details
OUT_DIR = f"./outputs/{EXPERIMENT_NAME}"
DEBUG_INTERMEDIATE = False     # visualizing the prediction for visualisation purposes
ensure_dir(OUT_DIR, debug=DEBUG_INTERMEDIATE, mode=MODE)
LOGGER = MetricsLogger(OUT_DIR, mode=MODE)
EPOCHS = 250
BATCH_SIZE = 12
LR = 1e-4
LOSS = "mse" # "mse" | "ssim" | "l1" | "patchwise"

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

# ------------------- Model training ------------------------------------------------------
def make_generate_fn(inferer):
    @torch.no_grad()
    def generate_wrapped(model, condition, gen_steps=0, generator=None): # gen steps are put at scheduler lvel.
        B, _, H, W = condition.shape
        noise = torch.randn((B, 1, H, W), device=condition.device, dtype=condition.dtype, generator=generator)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
            sample = inferer.sample(input_noise=noise,
            diffusion_model=model,
            scheduler=inferer.scheduler,
            mode='concat',
            conditioning=condition,
            verbose=False)
        return sample
    return generate_wrapped

def train_diffusion(model, inferer, train_loader, val_loader, out_dir, device="cuda:0"):
    ckpt_dir = out_dir / "checkpoints"
    viz_dir = out_dir / "viz"
    det_dir = out_dir / "determinism"

    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = loss_fn(LOSS, **LOSS_KWARGS, device=device)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=1e-6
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
    generate = make_generate_fn(inferer)

    for e in range(1, EPOCHS+1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"Training epoch {e:3d}/{EPOCHS}"):
            t2_targets = batch["target"].to(device)  # [B, 1, H, W]
            t1_cond = batch["input"].to(device)  # [B, 1, H, W]  # torch.randn_like(x_1).to(device)  # [B, 1, H, W]
            conditions = [batch[cond].to(device) for cond in EXTRA_CONDITIONS.keys()]
            if len(conditions) > 0:
                train_cond = torch.cat([t1_cond, *conditions], dim=1)
            else:
                train_cond = t1_cond
            
            noise = torch.randn_like(t2_targets).to(device)

            B = t2_targets.shape[0]
            # Create timesteps
            timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (B,), device=t2_targets.device).long()
            optimizer.zero_grad()
            # Get model prediction
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                pred = inferer(inputs=t2_targets, diffusion_model=model, noise=noise, timesteps=timesteps, condition=train_cond, mode='concat')
                if OBJECTIVE == "epsilon":
                    loss = criterion(pred.float(), noise.float())
                elif OBJECTIVE == "sample":
                    loss = criterion(pred.float(), t2_targets)
                else:
                    raise NotImplementedError(f"Objective {OBJECTIVE} not implemented")
                train_losses.append(loss.item())

            loss.backward()
            optimizer.step()
        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                t2_targets = batch["target"].to(device)
                t1_cond = batch["input"].to(device)
                conditions = [batch[cond].to(device) for cond in EXTRA_CONDITIONS.keys()]
                if len(conditions) > 0:
                    train_cond = torch.cat([t1_cond, *conditions], dim=1)
                else:
                    train_cond = t1_cond
                noise = torch.randn_like(t2_targets).to(device)
                B = t2_targets.shape[0]
                timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (B,), device=t2_targets.device).long()
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=USE_AMP):
                    pred = inferer(inputs=t2_targets, diffusion_model=model, noise=noise, timesteps=timesteps, condition=train_cond, mode='concat')
                    if OBJECTIVE == "epsilon":
                        val_loss = criterion(pred.float(), noise.float())
                    elif OBJECTIVE == "sample":
                        val_loss = criterion(pred.float(), t2_targets)
                    else:
                        raise NotImplementedError(f"Objective {OBJECTIVE} not implemented")
                    val_losses.append(val_loss.item())
        batch_val_loss = sum(val_losses) / len(val_losses)
        train_loss = sum(train_losses) / len(train_losses)

        log_dict = {
                "epoch": e,
                "train_loss": train_loss,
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
            print(co(f"\t\t Best model saved at epoch {e} \t (valid={best_val_loss:.6f})", 'cyan', attrs=['bold']))
        
        # Checkpoint
        if e % VIZ_FREQ == 0:
            with torch.no_grad():
                do_viz( callback_fn=generate,
                        model=model,
                        condition=val_cond,
                        target=val_op,
                        dirname=viz_dir,
                        epoch=e,
                        gen_steps=GEN_STEPS,
                    )
            
        if e % DET_FREQ == 0:
            with torch.no_grad():
                do_determinism(callback_fn=generate,
                               model=model,
                               condition=val_cond[:1],
                               target=val_op[:1],
                               dirname=det_dir,
                               epoch=e,
                               gen_steps=GEN_STEPS,
                               n_samples=DET_SAMPLES,
                               base_seed=SEED,
                           )
    LOGGER.close()
    print("Training completed")



def main():
    start_ = dt.now()
    print(co(f"Start Time:\t  {start_}", 'cyan', attrs=['bold']))
    
    training_configurations = {
            "model_name": "Diffusion",
            "scheduler": SCHEDULER.__name__,
            "objective": OBJECTIVE,
            "experiment_name": EXPERIMENT_NAME,
            "epochs": EPOCHS,
            "clip_range": CLIP_RANGE,
            "mode": MODE,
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
            "out_dir": OUT_DIR,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "loss": LOSS,
            "loss_kwargs": LOSS_KWARGS if LOSS == "patchwise" else None,
            "seed": SEED,
            "viz_indx": VIZ_INDX,
        }

    out_dir = Path(OUT_DIR)
    pretty_print(training_configurations, out_dir / f"{MODE}_config.json")
    
    print(co(f"\n\t Experiment Output Direcory: \n\t\t{out_dir}", 'magenta', attrs=['bold']))

    if MODEL_DIM == "2D":
        n_slices = 1
    else:
        raise ValueError(f"Invalid model dimension: {MODEL_DIM}")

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
                out_channels=1,
            )

    print("Model Summary:")
    # xformers flash attention needs CUDA; torchinfo defaults to CPU
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\tTotal Parameters: {total_params:,}")
    print("\n\n")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    scheduler = SCHEDULER(num_train_timesteps=NUM_TRAIN_TIMESTEPS, prediction_type=OBJECTIVE, clip_sample_min=CLIP_RANGE[0], clip_sample_max=CLIP_RANGE[1])
    scheduler.set_timesteps(GEN_STEPS, device=device)
    inferer = SOLVER(scheduler)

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

    if MODE == "train":
        train_diffusion(model, inferer, train_loader, val_loader, out_dir, device=device)
    elif MODE == "test":
        last_ckpt = out_dir / "checkpoints" / "last.pt"
        model.load_state_dict(torch.load(last_ckpt, map_location=device)["model_state_dict"])
        generate = make_generate_fn(inferer)
        run_inference(generate,
                      model,
                      test_loader,
                      device,
                      out_dir,
                      GEN_STEPS,
                      IMAGE_SIZE,
                      list(EXTRA_CONDITIONS.keys()),
                  )
    elif MODE == "both":
        print("\nTraining mode\n")
        train_diffusion(model,
                        inferer,
                        train_loader,
                        val_loader,
                        out_dir,
                        device=device,
                    )
        print("\nTesting mode\n")
        generate = make_generate_fn(inferer)
        run_inference(generate,
                      model,
                      test_loader,
                      device,
                      out_dir,
                      GEN_STEPS,
                      IMAGE_SIZE,
                      list(EXTRA_CONDITIONS.keys()))
    elif  MODE == "train_test_multiple":
        print("Mode: Model Training and Multiple Test running after")
        print("\nTraining mode\n")
        train_diffusion(model, inferer,
                        train_loader,
                        val_loader,
                        out_dir,
                        device=device,
                    )
        
        print("\nTesting mode\n")
        generate = make_generate_fn(inferer)
        run_inference_multiple(generate,
                               model,
                               test_loader,
                               device,
                               out_dir,
                               GEN_STEPS, 
                               infer_samples=INFER_SAMPLES,
                               image_size=IMAGE_SIZE,
                               extra_conditions=list(EXTRA_CONDITIONS.keys()),
                           )
    elif MODE == "test_multiple":
        last_ckpt = out_dir / "checkpoints" / "last.pt"
        model.load_state_dict(torch.load(last_ckpt, map_location=device)["model_state_dict"])
        generate = make_generate_fn(inferer)
        run_inference_multiple(generate,
                               model,
                               test_loader,
                               device,
                               out_dir,
                               GEN_STEPS,
                               IMAGE_SIZE,
                               list(EXTRA_CONDITIONS.keys()),
                           )
    else:
        raise ValueError(f"Invalid mode: {MODE}")

    print("Finite\n\n")
    
    finish_=dt.now()
    print(co(f"Start Time:\t\t  {start_}", 'yellow', attrs=['bold']))
    print(co(f"Finish Time:\t  {finish_}", 'yellow', attrs=['bold']))
    print(co(f"\n\tTrain Time: {finish_-start_}", 'magenta', attrs=['bold']))
    print(co(f"\t\t\t {(finish_-start_).seconds:,}", 'magenta', attrs=['bold']))

if __name__ == "__main__":
    main()
    
    