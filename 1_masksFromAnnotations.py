'''
This script loops over the annotations and generates masks for every image. For
annotations provided by Dr. Hoshino, annotations are slightly modified to match
our annotation schema. Particularly, the "grain" class is assigned to our
germinated or non-germinated grain class depending on whether they have a
pollen tube attached or not. "tube" and "tube_cross" classes are directly
assigned to our pollen tube class.
'''

#-----------------------------------------------------------------------------#

import json
import os
import numpy as np

from pycocotools import mask as mask_utils
from scipy.ndimage import binary_dilation, generate_binary_structure

#-----------------------------------------------------------------------------#

# Annotations and masks folders
annFol = 'ANNOTATIONS/ANNOTATIONS'
masFol = 'ANNOTATIONS/MASKS'

# Mapping from category name to final label
labDic = {
    'GRANO_AISLADO_MELON': 1,
    'GRANO_GERMINADO_MELON': 2,
    'TUBO_MELON': 3,
    'GRANO_AISLADO_SANDIA': 1,
    'GRANO_GERMINADO_SANDIA': 2,
    'TUBO_SANDIA': 3,
    'GRANO_AISLADO_CALABAZA': 1,
    'GRANO_GERMINADO_CALABAZA': 2,
    'TUBO_CALABAZA': 3,
    'GRANO_AISLADO_PEPINO': 1,
    'GRANO_GERMINADO_PEPINO': 2,
    'TUBO_PEPINO': 3,
    'grain': 1,
    'tube': 3,
    'tube_cross': 3
}

# Loop over the annotations folder
for annNam in os.listdir(annFol):

    # Annotations provided by Dr. Hoshino are treated differently
    hos = False
    if 'labels' in annNam:
        hos = True

    # Open the .json
    with open(os.path.join(annFol, annNam), 'r') as jso:
        jso = json.load(jso)

        # If annotations are empty move on to the next one
        if len(jso['annotations']) == 0:
            continue

        # Mapping from category id to category name
        catDic = dict()
        for cat in jso['categories']:
            catDic[cat['id']] = cat['name']

        # Dictionary containing the info for every mask
        masDic = dict()
        for img in jso['images']:
            masDic[img['id']] = dict()
            masDic[img['id']]['name'] = img['file_name'][:-4]
            masDic[img['id']]['shape'] = (img['height'], img['width'])
            masDic[img['id']]['mask'] = np.zeros(
                shape = masDic[img['id']]['shape'],
                dtype = 'uint8'
            )

        # Sort the annotations by final label
        annSor = sorted(
            jso['annotations'],
            key = lambda x: labDic[catDic[x['category_id']]],
            reverse = True
        )

        # Loop over the sorted annotations
        for ann in annSor:

            # Get annotation's image info
            imgId = ann['image_id']
            lab = labDic[catDic[ann['category_id']]]
            h, w = masDic[imgId]['shape']

            # Get the run-length encoding and fill the mask with final labels
            pol = ann['segmentation']
            rle = mask_utils.frPyObjects(pol, h, w)
            rle = mask_utils.merge(rle)
            fil = mask_utils.decode(rle) == 1
            masDic[imgId]['mask'][fil] = lab

        # If is an annotation provided by Dr. Hoshino slightly modify the mask
        if hos:
            for ann in annSor:

                # Check whether grains have a pollen tube attached or not
                lab = labDic[catDic[ann['category_id']]]
                if lab == 1:

                    # Get annotation's image info
                    imgId = ann['image_id']
                    h, w = masDic[imgId]['shape']

                    # Get the run-length encoding
                    pol = ann['segmentation']
                    rle = mask_utils.frPyObjects(pol, h, w)
                    rle = mask_utils.merge(rle)
                    fil = mask_utils.decode(rle) == 1

                    # Dilate by two pixels the grain region
                    str = generate_binary_structure(2, 2)
                    reg1 = binary_dilation(fil, str, 2)
                    reg2 = masDic[imgId]['mask'] == 3

                    # Check if the dilated grain touches any pollen tube
                    touch = np.any(reg1 & reg2)
                    if touch:

                        # Change the final label to germinated grain
                        masDic[imgId]['mask'][fil] = 2

        # Loop over generated masks and save them as .npy
        for mas in masDic.values():
            nam = mas['name']

            # Change "-" by "_" in non-synthetic images to distinguish them
            if hos & (annNam[:6] == 'labels'):
                nam = mas['name'].replace('-', '_')

            # Save mask
            np.save(os.path.join(masFol, f'{nam}.npy'), mas['mask'])