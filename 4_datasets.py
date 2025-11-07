'''
This script has the dataset Classes to read the information from the training
and validation datasets. There are two different datasets depending on the type
of model to use (custom PyTorch models or pretrained models from the
segmentation-models package). It also includes two classes necessary for the
data-augmentation step.
'''

#-----------------------------------------------------------------------------#

import os
import torch
import cv2
import numpy as np

from PIL import Image
    
#-----------------------------------------------------------------------------#

# Dataset for custom PyTorch models
class PollenDataset(torch.utils.data.Dataset):
    def __init__(self, dir: str, tra = None):
        super(PollenDataset, self).__init__()
        self.imgDir = os.path.join(dir, 'IMAGES')
        self.masDir = os.path.join(dir, 'MASKS')
        self.labDir = os.path.join(dir, 'LABELS')
        self.tra = tra
        self.imgLis = os.listdir(self.imgDir)
        self.masLis = os.listdir(self.masDir)
        self.labLis = os.listdir(self.labDir)

    def __getitem__(self, idx):
        img = cv2.imread(
            filename = os.path.join(self.imgDir, self.imgLis[idx]),
            flags = cv2.IMREAD_GRAYSCALE
        )
        img = Image.fromarray(img)
        mas = np.load(file = os.path.join(self.masDir, self.masLis[idx]))
        mas = torch.from_numpy(mas).to(dtype = torch.long)
        lab = np.load(file = os.path.join(self.labDir, self.labLis[idx]))
        lab = torch.from_numpy(lab).to(dtype = torch.long)
        if self.tra:
            img = self.tra(img)
        return img, mas, lab

    def __len__(self):
        return len(self.imgLis)
    
#-----------------------------------------------------------------------------#
    
# Dataset for pretrained segmentation-models models
class PollenDataset2(torch.utils.data.Dataset):
    def __init__(self, dir: str, tra = None):
        super(PollenDataset2, self).__init__()
        self.imgDir = os.path.join(dir, 'IMAGES')
        self.masDir = os.path.join(dir, 'MASKS')
        self.labDir = os.path.join(dir, 'LABELS')
        self.tra = tra
        self.imgLis = os.listdir(self.imgDir)
        self.masLis = os.listdir(self.masDir)
        self.labLis = os.listdir(self.labDir)

    def __getitem__(self, idx):
        img = cv2.imread(
            filename = os.path.join(self.imgDir, self.imgLis[idx]),
            flags = cv2.IMREAD_GRAYSCALE
        )
        mas = np.load(file = os.path.join(self.masDir, self.masLis[idx]))
        if self.tra:
            aug = self.tra(image = img, mask = mas)
            img = aug['image']
            mas = aug['mask'].long()
        lab = np.load(file = os.path.join(self.labDir, self.labLis[idx]))
        lab = torch.from_numpy(lab).to(dtype = torch.long)
        return img, mas, lab

    def __len__(self):
        return len(self.imgLis)
    
#-----------------------------------------------------------------------------#

# Class to transform the dataset with custom transformations
class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset: torch.utils.data.Subset, tra = None):
        self.subset = subset
        self.tra = tra
    
    def __getitem__(self, idx):
        img, mas, lab = self.subset[idx]
        if self.tra:
            img, mas = self.tra(img, mas)
        return img, mas, lab
    
    def __len__(self):
        return len(self.subset)