from utils import transforms
from torchvision import tv_tensors

import os
import torch
import numpy as np

#-----------------------------------------------------------------------------#

# Pollen dataset
class PollenDataset(torch.utils.data.Dataset):

    def __init__(
            self,
            folder: str,
            model_type: str,
            augment: bool
        ):
        super().__init__()
        self.folder_images = os.path.join(folder, 'images')
        self.folder_masks = os.path.join(folder, 'masks')
        self.list_images = sorted(os.listdir(self.folder_images))
        self.list_masks = sorted(os.listdir(self.folder_masks))
        self.model_type = model_type
        self.augment = augment

    def __getitem__(self, i: int):

        # Read image and mask
        image = np.load(os.path.join(self.folder_images, self.list_images[i]))
        mask = np.load(os.path.join(self.folder_masks, self.list_masks[i]))

        # Base transformations
        image = transforms[f'base_{self.model_type}'](image)
        mask = tv_tensors.Mask(torch.from_numpy(mask).long())
            
        # Apply augmentations
        if self.augment:
            image, mask = transforms['aug_geom'](image, mask)
            image = transforms['aug_bright'](image)

        # Normalization
        if self.model_type != 'custom':
            image = transforms[f'norm_{self.model_type}'](image)

        return image, mask
    
    def __len__(self):
        return len(self.list_images)