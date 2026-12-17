# -*- coding: utf-8 -*-
""" 
    losses.py -> Loss function definitions
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    Under review at MIDL 2027
"""
import torch.nn as nn
from kornia.losses import SSIMLoss, MS_SSIMLoss


class SSIMWithL1Loss(nn.Module):
    def __init__(self, window_size=11, ssim_weight=0.1):
        super().__init__()

        self.ssim = SSIMLoss(window_size=window_size, reduction="none")
        self.l1 = nn.L1Loss(reduction="none")
        self.ssim_weight = ssim_weight

    def forward(self, pred, target):
        ssim_loss = self.ssim(pred, target)
        l1_loss = self.l1(pred, target)
        return self.ssim_weight * ssim_loss + (1 - self.ssim_weight) * l1_loss



def loss_fn(loss_type, **kwargs):
    if loss_type == "mse":
        return nn.MSELoss()
    elif loss_type == "ssim":
        return SSIMLoss(window_size=7,)
    elif loss_type == "ms-ssim":
        # MS-SSIM expects data range value, set 2 for Tanh when using pix2pix
        return MS_SSIMLoss(data_range=1.0,)
    elif loss_type == "l1" or loss_type=='mse':
        return nn.L1Loss()
    elif loss_type == "none":
        return None
    else:
        raise ValueError(f"Invalid loss type: {loss_type}")
