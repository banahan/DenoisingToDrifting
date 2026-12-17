# -*- coding: utf-8 -*-
""" 
    Similarity_Kernels.py -> Feature Extraction for Generative Drifting Models
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    Under review at MIDL 2027
"""
import torch
from torch.nn import functional as F
from torchvision.models import resnet18, densenet121, ResNet18_Weights

def pixel_feats(img, drift_scales, drift_patch):
    """Multi-scale pixel-space features (no pretrained encoder for NCCT/T2).
    img: [B, C, H, W] -> dict name -> [B, L, D] (one drift problem per location L)."""
    feats = {"global_stats": torch.stack([img.mean(dim=(1, 2, 3)), img.std(dim=(1, 2, 3))], dim=-1)[:, None]}
    for s in drift_scales:
        x = F.avg_pool2d(img, s) if s > 1 else img
        patches = F.unfold(x, kernel_size=drift_patch, stride=drift_patch).transpose(1, 2)  # [B, L, C*p*p]
        feats[f"s{s}_patch"] = patches
        feats[f"s{s}_stats"] = torch.stack([patches.mean(-1), patches.std(-1)], dim=-1)    # [B, L, 2]
    return feats

def resnet18_feats(img, encoder):
    x = img.repeat(1, 3, 1, 1)
    # ImageNet normalization
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (x - mean) / std
    # ResNet stem
    x = encoder.conv1(x)
    x = encoder.bn1(x)
    x = encoder.relu(x)
    x = encoder.maxpool(x)
    # Intermediate feature maps
    feats = {}
    for name in ("layer1", "layer2", "layer3", "layer4"):
        x = getattr(encoder, name)(x)
        feats[name] = x.flatten(2).transpose(1, 2)

    return feats

def densenet121_feats(img, encoder, radImageNet=True, max_side=16):
    """DenseNet stage tokens. max_side pools spatial maps before flatten (cdist / VRAM)."""
    x = img.repeat(1, 3, 1, 1)
    # RadImageNet preprocessing: [0, 1] -> [-1, 1]
    if radImageNet:
        x = x * 2.0 - 1.0
    feats = {}
    for name, layer in encoder.features.named_children():
        x = layer(x)
        # deep stages only (block1/2 are too large for cdist at 256²)
        if name in ("denseblock3", "denseblock4"):
            feat = x
            if max_side is not None and max(feat.shape[-2:]) > max_side:
                feat = F.adaptive_avg_pool2d(feat, max_side)
            feats[name] = feat.flatten(2).transpose(1, 2)  # [B, L, C]
    return feats


class DriftFeatureEncoder(torch.nn.Module):
    def __init__(self, kernel_name="pixel", **kwargs):
        super().__init__()
        self.kernel_name = kernel_name
        self.args = kwargs # store args for use
        if kernel_name == "pixel":
            assert kwargs.get("drift_scales", None) is not None
            assert kwargs.get("drift_patch", None) is not None
        elif kernel_name == "resnet18":
            self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        elif kernel_name == "densenet121":
            self.encoder = densenet121(weights=None)
            ckpt_path = kwargs.get("ckpt_path", None)
            if ckpt_path is not None:
                print(f"Loading weights from {ckpt_path}")
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                for key in ("state_dict", "model_state_dict"):
                    if isinstance(ckpt, dict) and key in ckpt:
                        ckpt = ckpt[key]
                        break
                expected = self.encoder.features.state_dict()
                weights = {}
                for key, value in ckpt.items():
                    # RadImageNet HF / Lab-Rasool: backbone.0.<features...>
                    # Other dumps: features.<...> or bare feature keys
                    if key.startswith("backbone.0."):
                        key = key[len("backbone.0."):]
                    elif key.startswith("backbone."):
                        key = key[len("backbone."):]
                    elif key.startswith("features."):
                        key = key[len("features."):]
                    elif key.startswith("module.features."):
                        key = key[len("module.features."):]
                    elif key.startswith("module."):
                        key = key[len("module."):]
                    if key in expected:
                        weights[key] = value
                missing = set(expected) - set(weights)
                if missing:
                    raise RuntimeError(
                            f"DenseNet121 ckpt mapped {len(weights)}/{len(expected)} feature "
                            f"keys; e.g. missing {sorted(missing)[:5]}"
                        )
                self.encoder.features.load_state_dict(weights, strict=True)
                self.radImageNet = True
            else:
                print("Using randomly initialized DenseNet121 (pass ckpt_path for RadImageNet)")
                self.radImageNet = False
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        else:
            raise ValueError(f"Invalid kernel name: {kernel_name}")
    
    def forward(self, img):
        if self.kernel_name == "pixel":
            return pixel_feats(img, self.args["drift_scales"], self.args["drift_patch"])
        elif self.kernel_name == "resnet18":
            return resnet18_feats(img, self.encoder)
        elif self.kernel_name == "densenet121":
            return densenet121_feats(img, self.encoder, self.radImageNet)
        else:
            raise ValueError(f"Invalid kernel name: {self.kernel_name}")