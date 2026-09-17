'''
This script loops over the annotated images, preprocesses them, and generates
a ready-to-use dataset of patches with the selected patch size.

A folder named 'datasets' is created inside the CucurPollen folder to store
the generated dataset. It contains the 'train', 'val', and 'test' directories
with the images ('images') and masks ('masks') patches for each split.
'''

#-----------------------------------------------------------------------------#

from functions import patchify
from matplotlib.colors import ListedColormap

import os
import pandas as pd
import cv2
import numpy as np
import json

#-----------------------------------------------------------------------------#

# Create color map to visualize model segmentation
color_map = ListedColormap(['black', 'red', 'yellow', 'blue'])

# Patch size
patch_size = 512

# Folders
dataset_folder = f'CucurPollen/datasets/dataset_{patch_size}'
test_folder = f'CucurPollen/datasets/test'
images_folder = 'CucurPollen/images'
masks_folder = 'CucurPollen/masks'
files_folder = 'files'
if not os.path.exists(dataset_folder):
    for split in ['train', 'val']:
        os.makedirs(os.path.join(dataset_folder, split, 'images'))
        print(f'Folder "{dataset_folder}/{split}/images" created')
        os.makedirs(os.path.join(dataset_folder, split, 'masks'))
        print(f'Folder "{dataset_folder}/{split}/masks" created')
if not os.path.exists(os.path.join('CucurPollen', 'dataset', 'test')):
    os.makedirs(os.path.join('CucurPollen', 'dataset', 'test', 'images'))
    print('Folder "CucurPollen/dataset/test/images" created')
    os.makedirs(os.path.join('CucurPollen', 'dataset', 'test', 'masks'))
    print('Folder "CucurPollen/dataset/test/masks" created')

# Read master_image table
master_image = pd.read_csv('CucurPollen/metadata/master_image.csv', sep = ';')
master_image = master_image[master_image['annotated']]

# Read KL-based splits
with open('files/split_lists_kld.json', 'r') as src:
    split_lists = json.load(src)

#-----------------------------------------------------------------------------#

# Initialize patch counters
counters = {
    'train': 1,
    'val': 1
}

# Loop over annotated images and generate patches
for image_name, image_path in zip(master_image['name'], master_image['path']):

    print(f'Processing: {image_name}')

    # Read image and mask
    image = cv2.imread(image_path, flags = cv2.IMREAD_UNCHANGED)
    mask = np.load(f'{masks_folder}/{image_name}.npy')

    # Convert to grayscale
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Invert Leica images to ensure pollen objects appear darker than bg
    if '_LEI_' in image_name:
        image = cv2.bitwise_not(image)

    # Min-max normalize
    image = cv2.normalize(
        image,
        None,
        alpha = 0,
        beta = 255, 
        norm_type = cv2.NORM_MINMAX,
        dtype = cv2.CV_8U
    )

    #-------------------------------------------------------------------------#

    # Select split and update counter
    if image_name in split_lists['train']:
        split = 'train'
    elif image_name in split_lists['val']:
        split = 'val'
    else:
        split = 'test'

        # Save full images
        np.save(
            os.path.join(
                test_folder,
                'images',
                f'{image_name}.npy'
            ),
            image
        )
        np.save(
            os.path.join(
                test_folder,
                'masks',
                f'{image_name}.npy'
            ),
            mask
        )

        # Ignore the patching process
        continue

    #-------------------------------------------------------------------------#

    # Patch image
    patch_image_list, position_image_list, shape_resized = patchify(
        array = image,
        patch_size = patch_size,
        interpolation = 'linear'
    )

    # Patch mask
    patch_mask_list, position_mask_list, shape_resized = patchify(
        array = mask,
        patch_size = patch_size,
        interpolation = 'nearest'
    )

    # Loop over patches
    for patch_image, patch_mask in zip(patch_image_list, patch_mask_list):

        # Save patches
        np.save(
            os.path.join(
                dataset_folder,
                split,
                'images',
                f'patch_{counters[split]}.npy'
            ),
            patch_image
        )
        np.save(
            os.path.join(
                dataset_folder,
                split,
                'masks',
                f'patch_{counters[split]}.npy'
            ),
            patch_mask
        )

        # Increase patch counter
        counters[split] += 1