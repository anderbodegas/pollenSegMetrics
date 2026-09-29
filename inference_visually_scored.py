'''
This scripts processes the visually evaluated images, obtaining predicted masks
and calculating the segmentation-derived metrics, as well as their
corresponding expected impacts.

A folder named 'inference/plots' is created in the root folder to store the
images next to model predicionts and metrics. An excel named
'inference_metrics.xlsx' is generated inside the 'inference' folder containing
all the information, incluiding visual scores.
'''

#-----------------------------------------------------------------------------#

from matplotlib.colors import ListedColormap
from utils import inference_metrics, transforms, model_requirements
from models import initialize_models
from functions import patchify, unpatchify, compute_metrics_pollen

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
model_name = 'sam3ours'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

#-----------------------------------------------------------------------------#

# Get model requirements
input_size = model_requirements[model_name.split('_')[0]]['input_size']
model_type = model_requirements[model_name.split('_')[0]]['model_type']

# Folders
images_folder = 'CucurPollen/images'
folder_plots = f'inference/plots'
if not os.path.exists(folder_plots):
    os.makedirs(folder_plots)
    print('Folder created')

# Read master_image table and get visually scored images
master_image = pd.read_csv('CucurPollen/metadata/master_image.csv', sep = ';')
master_image = master_image[master_image['visually_scored']]
for score in ['score_pollen_number', 'score_germination', 'score_tube_length']:
    master_image[score] = master_image[score].astype('int')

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

# Read confusion matrix of the model and normalize it
confusion_matrix = np.load(
    f'files/confusion_matrix_CucurPollen_{model_name}.npy'
)
confusion_matrix = confusion_matrix / confusion_matrix.sum()

for (
    image_name,
    image_path,
    score_pollen_number,
    score_germination,
    score_tube_length
) in zip(
    master_image['name'],
    master_image['path'],
    master_image['score_pollen_number'],
    master_image['score_germination'],
    master_image['score_tube_length']
):

    print(f'Processing: {image_name}')

    # Read image and mask
    image = cv2.imread(image_path, flags = cv2.IMREAD_UNCHANGED)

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
            with torch.autocast(device_type = device, dtype = torch.float32):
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

    # Compute number of pixels in each class
    n_bg = (preds == 0).sum()
    n_ng = (preds == 1).sum()
    n_gg = (preds == 2).sum()
    n_pt = (preds == 3).sum()
    n_pixels = [n_bg, n_ng, n_gg, n_pt]

    # Compute pollen viability metrics
    (
        metric_pollen_number,
        metric_germination,
        metric_tube_length,
        ei_pollen_number,
        ei_germination,
        ei_tube_length
    ) = compute_metrics_pollen(n_pixels, confusion_matrix)

    # Update table
    inference_metrics['image_name'].append(image_name)
    inference_metrics['score_pollen_number'].append(score_pollen_number)
    inference_metrics['score_germination'].append(score_germination)
    inference_metrics['score_tube_length'].append(score_tube_length)
    inference_metrics['metric_pollen_number'].append(metric_pollen_number)
    inference_metrics['metric_germination'].append(metric_germination)
    inference_metrics['metric_tube_length'].append(metric_tube_length)
    inference_metrics['ei_pollen_number'].append(ei_pollen_number)
    inference_metrics['ei_germination'].append(ei_germination)
    inference_metrics['ei_tube_length'].append(ei_tube_length)

    # Normalize image
    image = image - image.min()
    image = image / image.max()

    # Plot image, GT, and preds
    fig, ax = plt.subplots(1, 2, figsize = (10, 5))
    ax[0].imshow(image, cmap = 'gray')
    ax[0].set_title('Input Image', fontsize = 14)
    ax[0].set_axis_off()
    ax[1].imshow(preds, cmap = color_map, interpolation = 'nearest')
    ax[1].set_title('Predicted Mask', fontsize = 14)
    ax[1].set_axis_off()

    # General title
    title = (
        f'Pollen quantity → Score: {score_pollen_number} | PQ:'
        f'{100 * metric_pollen_number:.2f}% | ' + r'$\widehat{EI}_{PQ}$ :' +
        f'{ei_pollen_number:.2e}\n'
        f'Germination ratio → Score: {score_germination} | GR:'
        f'{100 * metric_germination:.2f}% | ' + r'$\widehat{EI}_{GR}$ :' +
        f'{ei_germination:.2e}\n'
        f'Tube development → Score: {score_tube_length} | TD:'
        f'{metric_tube_length:.2f} | ' + r'$\widehat{EI}_{TD}$ :' +
        f'{ei_tube_length:.2e}\n'
    )
    fig.suptitle(title, fontsize = 14)

    # Save figure
    plt.tight_layout()
    plt.axis('off')
    fig.savefig(f'{folder_plots}/{image_name}.png', dpi = 300)
    plt.close()

# Convert into dataframe and save
inference_metrics = pd.DataFrame(inference_metrics)
inference_metrics.to_excel('inference/inference_metrics.xlsx', index = False)
