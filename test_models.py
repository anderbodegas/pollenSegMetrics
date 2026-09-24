'''
This script tests the models trained with train_models.py on the cucurbit test
subset, as well as in the full peony dataset.

A folder named 'test/{model_name}' is created in the root folder to store the
images overlayed with model predicionts. An excel named 'test_metrics.xlsx' is
generated inside the 'test' folder containing the test metrics.
'''

#-----------------------------------------------------------------------------#

from torchmetrics.classification import MulticlassConfusionMatrix
from matplotlib.colors import ListedColormap
from utils import test_metrics, transforms, model_requirements
from models import initialize_models
from functions import (
    patchify,
    unpatchify,
    compute_metrics,
    compute_impact_matrices
)

import torch
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import cv2
    
#-----------------------------------------------------------------------------#

# Create color map to visualize model segmentation
color_map = ListedColormap(['black', 'red', 'yellow', 'blue'])

# Options
model_name = 'unet_75_25'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Folders
cucurpollen_folder = 'CucurPollen/datasets/test'
peonypollen_folder = 'PeonyPollen'

# Compute impacts for each dataset
for dataset_folder in [cucurpollen_folder, peonypollen_folder]:

    if 'CucurPollen' in dataset_folder:
        name = 'CucurPollen'
    else:
        name = 'PeonyPollen'

    n_pixels = [0., 0., 0., 0.]
    for image_name in os.listdir(f'{dataset_folder}/images'):

        # Read image and mask
        if name == 'CucurPollen':
            mask = np.load(f'{dataset_folder}/masks/{image_name}')
        else:
            mask = np.load(f'{dataset_folder}/masks/{image_name[:-4]}.npy')
            
        for i in range(4):
            n_pixels[i] += (mask == i).sum()
    
    # Compute impact matrices
    (
        impact_matrix_pollen_number,
        impact_matrix_germination,
        impact_matrix_tube_length
    ) = compute_impact_matrices(n_pixels)

#-----------------------------------------------------------------------------#

# Get model requirements
input_size = model_requirements[model_name.split('_')[0]]['input_size']
model_type = model_requirements[model_name.split('_')[0]]['model_type']

# Folders
folder_plots = f'test/{model_name}'
if not os.path.exists(folder_plots):
    os.makedirs(folder_plots)
    print('Folder created')

# Get checkpoint folder
folder_checkpoint = f'checkpoints/{model_name}'

# Initialize model
model = initialize_models(model_name.split('_')[0])

# Load weights
state_dict = torch.load(
    f'{folder_checkpoint}/best_loss.pth',
    weights_only = True
)
model.load_state_dict(state_dict)

# Move model to device
model = model.to(device)

# Model in eval mode
model.eval()

for dataset_folder in [cucurpollen_folder, peonypollen_folder]:

    if 'CucurPollen' in dataset_folder:
        name = 'CucurPollen'
    else:
        name = 'PeonyPollen'

    # Create confusion matrix
    confusion_matrix = MulticlassConfusionMatrix(num_classes = 4)

    for image_name in os.listdir(f'{dataset_folder}/images'):

        # Read image and mask
        if name == 'CucurPollen':
            image = np.load(f'{dataset_folder}/images/{image_name}')
            mask = np.load(f'{dataset_folder}/masks/{image_name}')
        else:
            image = cv2.imread(
                f'{dataset_folder}/images/{image_name}',
                flags = cv2.IMREAD_GRAYSCALE
            )
            mask = np.load(f'{dataset_folder}/masks/{image_name[:-4]}.npy')

            # Min-max normalize image
            image = cv2.normalize(
                image,
                None,
                alpha = 0,
                beta = 255, 
                norm_type = cv2.NORM_MINMAX,
                dtype = cv2.CV_8U
            )

        # Patch image
        patch_list, position_list, shape_resized = patchify(
            array = image,
            patch_size = input_size,
            interpolation = 'linear'
        )

        # Initialize list for pred patches
        preds_list = []

        # Loop over patches and predict them
        for patch in patch_list:
                
            # Prepare for model inference
            patch = transforms[f'base_{model_type}'](patch)
            if model_type != 'custom':
                patch = transforms[f'norm_{model_type}'](patch)
            patch = patch.unsqueeze(0).to(device)

            # Inference
            with torch.no_grad():
                with torch.autocast(
                    device_type = device,
                    dtype = torch.float32
                ):
                    preds = model(patch)

            # Prepare prediction
            preds = torch.argmax(preds, dim = 1).squeeze().cpu().numpy()

            # Add to list
            preds_list.append(preds)

        # Merge predicted patches
        preds = unpatchify(
            patch_list = preds_list,
            position_list = position_list,
            shape_resized = shape_resized,
            shape_original = image.shape,
            interpolation = 'nearest'
        )

        # Normalize image
        image = image - image.min()
        image = image / image.max()

        # Plot image, GT, and preds
        fig, ax = plt.subplots(1, 3)
        ax[0].imshow(image, cmap = 'gray')
        ax[0].set_title('Input Image')
        ax[0].set_axis_off()
        ax[1].imshow(mask, cmap = color_map, interpolation = 'nearest')
        ax[1].set_title('Ground Truth')
        ax[1].set_axis_off()
        ax[2].imshow(preds, cmap = color_map, interpolation = 'nearest')
        ax[2].set_title('Predicted Mask')
        ax[2].set_axis_off()
        
        # Save figure
        plt.tight_layout()
        plt.axis('off')
        fig.savefig(f'{folder_plots}/{image_name[:-4]}.png')
        plt.close()

        # Update confusion matrix
        with torch.no_grad():
            confusion_matrix.update(
                torch.from_numpy(preds),
                torch.from_numpy(mask)
            )

    # Compute metrics and update logs
    with torch.no_grad():
        computed_matrix = confusion_matrix.compute()
        iou, dice, prec, recall = compute_metrics(
            computed_matrix = computed_matrix,
            per_class = True
        )
        computed_matrix = computed_matrix.cpu().numpy()
        np.save(
            f'files/confusion_matrix_{name}_{model_name}.npy',
            computed_matrix
        )
        computed_matrix = computed_matrix / computed_matrix.sum()
        ei_pollen_number = (
            computed_matrix * np.abs(impact_matrix_pollen_number)
        ).sum()
        ei_germination = (
            computed_matrix * np.abs(impact_matrix_germination)
        ).sum()
        ei_tube_length = (
            computed_matrix * np.abs(impact_matrix_tube_length)
        ).sum()

    # Update test metrics
    test_metrics['dataset_name'].append(dataset_folder.split('/')[0])
    test_metrics['model_name'].append(f'{model_name}')
    test_metrics['fiou'].append(iou[1:].mean().item())
    test_metrics['fdice'].append(dice[1:].mean().item())
    test_metrics['fprec'].append(prec[1:].mean().item())
    test_metrics['frecall'].append(recall[1:].mean().item())
    test_metrics['ei_pollen_number'].append(ei_pollen_number)
    test_metrics['ei_germination'].append(ei_germination)
    test_metrics['ei_tube_length'].append(ei_tube_length)

# Convert into dataframe and save
test_metrics = pd.DataFrame(test_metrics)
test_metrics.to_excel('test/test_metrics.xlsx', index = False)