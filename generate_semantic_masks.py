'''
This script loops over the annotations and generates masks for every image.

A folder named 'masks' is created inside the CucurPollen or PeonyPollen folder
to store the generated masks

Pixel labels follow this priority in case of overlap:
non_germinated_pollen_grain > germinated_pollen_grain > pollen_tube, so
minority labels overwrite majority classes.
'''

#-----------------------------------------------------------------------------#

from pycocotools import mask as mask_utils
from scipy.ndimage import binary_dilation, generate_binary_structure

import os
import json
import numpy as np

#-----------------------------------------------------------------------------#

dataset_name = 'CucurPollen'

#-----------------------------------------------------------------------------#

# Mapping from category name to number
category_name_2_number = {
    'non_germinated_grain': 1,
    'germinated_grain': 2,
    'pollen_tube': 3,
    'grain': 1,
    'tube': 3,
    'tube_cross': 3
}

# Folders
annotations_folder = f'{dataset_name}/annotations'
masks_folder = f'{dataset_name}/masks'
if not os.path.exists(masks_folder):
    os.makedirs(masks_folder)
    print('Folder "masks" created')

# Loop over annotations
for annotation_name in os.listdir(annotations_folder):

    print(f'Processing: {annotation_name}')

    # Open the .json
    with open(os.path.join(annotations_folder, annotation_name), 'r') as f:
        data = json.load(f)

        # Mapping from category id to category name
        category_id_2_name = dict()
        for category in data['categories']:
            category_id_2_name[category['id']] = category['name']

        # Dictionary containing the information for every mask
        mask_dict = dict()
        for image in data['images']:
            mask_dict[image['id']] = dict()
            mask_dict[image['id']]['name'] = image['file_name'][:-4]
            mask_dict[image['id']]['shape'] = (image['height'], image['width'])
            mask_dict[image['id']]['mask'] = np.zeros(
                shape = mask_dict[image['id']]['shape'],
                dtype = 'uint8'
            )

        # Sort the annotations by category (PT > GG > NG)
        annotations_sorted = sorted(
            data['annotations'],
            key = lambda x: category_name_2_number[
                category_id_2_name[x['category_id']]
            ],
            reverse = True
        )

        # Loop over the sorted annotations
        for annotation in annotations_sorted:

            # Get annotation's image info
            image_id = annotation['image_id']
            label = category_name_2_number[
                category_id_2_name[annotation['category_id']]
            ]
            h, w = mask_dict[image_id]['shape']

            # Get the run-length encoding and fill the mask with final labels
            polygon = annotation['segmentation']
            rle = mask_utils.frPyObjects(polygon, h, w)
            rle = mask_utils.merge(rle)
            decoded = mask_utils.decode(rle)
            mask_dict[image_id]['mask'][decoded == 1] = label

        # Adapt Peony annotations
        if dataset_name == 'PeonyPollen':

            # Loop again over the sorted annotations
            for annotation in annotations_sorted:

                # Get label
                label = category_name_2_number[
                    category_id_2_name[annotation['category_id']]
                ]

                # Distinguish between germinated and non-germinated grains
                if label == 1:

                    # Get annotation's image info
                    image_id = annotation['image_id']
                    h, w = mask_dict[image_id]['shape']

                    # Get the run-length encoding
                    polygon = annotation['segmentation']
                    rle = mask_utils.frPyObjects(polygon, h, w)
                    rle = mask_utils.merge(rle)
                    decoded = mask_utils.decode(rle)
                    filter = (decoded == 1)

                    # Dilate by two pixels the grain region
                    structure = generate_binary_structure(2, 2)
                    region1 = binary_dilation(filter, structure, 2)
                    region2 = mask_dict[image_id]['mask'] == 3

                    # Check if the dilated grain touches any pollen tube
                    if np.any(region1 & region2):

                        # Change the final label to germinated grain
                        mask_dict[image_id]['mask'][filter] = 2

        # Loop over generated masks and save them as .npy
        for mask in mask_dict.values():

            # Get name and fix it
            name = mask['name']
            name = name.replace('-', '_')

            # Save mask
            np.save(os.path.join(masks_folder, f'{name}.npy'), mask['mask'])
