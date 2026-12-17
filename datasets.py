# -*- coding: utf-8 -*-
""" 
    datasets.py -> Dataset Generator Functions
        Denoising to Drifting: A Feasibility Study of CT-to-MRI Translation in Emergency Spine Imaging using Generative Drifting Models
            Banahan et al.
                University College Dublin
                Rinn AI
                Department of Radiology, Mater Hospital Dublin
    
    
    Under review at MIDL 2027
"""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

CONDITION_NORM_MAP = {"tmax": "continuous", 
                      "annotation": "binary", 
                      "annots": "continuous"}

class ManifestDataset(Dataset):

    def __init__(self, root, source_folder,
                target_folder, split, image_size=(256, 256),
                select_channel=0, conditions:dict={},):
      self.root = Path(root)
      self.source_folder = source_folder
      self.target_folder = target_folder
      self.split = split
      self.select_channel = select_channel
      self.image_size = image_size
      self.conditions = conditions
      manifest = self.root / "manifest.json"
      with open(manifest, 'r') as f:
        data = json.load(f)

      self.filenames = data["files"][split]

      if not self.filenames:
        raise ValueError(f"No files found for split: {split}")
    
    def __len__(self):
        return len(self.filenames)
    
    
    def _load(self, folder, filename, norm_type="continuous"):
        path = folder / filename
        img = cv2.imread(str(path))[:,:,self.select_channel] 
        img = np.array(img, dtype=np.float32) / 255.0
        if norm_type == "binary":
            img = (img > 0.5).astype(np.float32)
            img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        elif norm_type == "continuous":
            img = cv2.resize(img, (self.image_size, self.image_size))
        return torch.from_numpy(img).unsqueeze(0)

    
    def __getitem__(self, index):
        filename = self.filenames[index]
        out = {"input": self._load(self.root / self.source_folder, filename), 
               "target": self._load(self.root / self.target_folder, filename), 
               "filename": filename}
        try:
            if self.conditions:
                # Build condition key inputs but not pack them into one here
                for condition, folder in self.conditions.items():
                    out[condition] = self._load(self.root / folder, filename, CONDITION_NORM_MAP[condition])
        except KeyError:
            raise ValueError(f"Invalid condition: {condition} in {self.conditions}, please add it to CONDITION_NORM_MAP in datasets.py")
        
        return out

def get_loaders(data_class, root, source_folder, target_folder, select_channel, image_size, batch_size,
                num_workers=4, pin_memory=True, persistent_workers=True, conditions={}):

    if data_class == "manifest":
        dataset_class = ManifestDataset
    else:
        raise NotImplementedError(f"Invalid data class: {data_class}")
    
    train_dataset = dataset_class(root=root, source_folder=source_folder, target_folder=target_folder,
                                  select_channel=select_channel, image_size=image_size, split="train",
                                  conditions=conditions,)
    val_dataset = dataset_class(root=root, source_folder=source_folder, target_folder=target_folder,
                                select_channel=select_channel, image_size=image_size, split="validation",
                                conditions=conditions, )
    test_dataset = dataset_class(root=root, source_folder=source_folder, target_folder=target_folder,
                                select_channel=select_channel, image_size=image_size, split="test",
                                conditions=conditions, )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)

    print("\nData Summary: \n")
    print(f"\n\tLoaded {len(train_dataset)} train samples,\t {len(val_dataset)} validation samples,\n\t {len(test_dataset)} test samples")
    print("\n\n===============================================\n\n")

    return train_loader, val_loader, test_loader
