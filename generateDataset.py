'''
This script loops over the annotated images and masks and generates the patches
for the training and validation datasets. It also calculates the pixel
distribution by species and class, as well as counts the total number of
patches generated for each species.
'''

#-----------------------------------------------------------------------------#

import os
import cv2
import numpy as np
import functions as fun

#-----------------------------------------------------------------------------#

# Image and mask folders
masFol = 'ANNOTATIONS/MASKS'
imgFol = 'IMAGES/CLEAN'

# Set the patch width and heith
h, w = 512, 512

# Dataset folder
datFol = f'_POLLENDATASET{h}'

# Get names for images selected for validation
with open('FILES/aTraKL.txt', 'r') as f:
    aTra = [l.strip() for l in f]
with open('FILES/aValKL.txt', 'r') as f:
    aVal = [l.strip() for l in f]
with open('FILES/aTesKL.txt', 'r') as f:
    aTes = [l.strip() for l in f]
with open('FILES/uTra.txt', 'r') as f:
    uTra = [l.strip() for l in f]
with open('FILES/uVal.txt', 'r') as f:
    uVal = [l.strip() for l in f]
with open('FILES/uTes.txt', 'r') as f:
    uTes = [l.strip() for l in f]

inf = [
    {
        'ann': 'ANNOTATED',
        'sub': 'TRAIN',
        'lis': aTra,
        'n': 1
    },
    {
        'ann': 'ANNOTATED',
        'sub': 'VALIDATION',
        'lis': aVal,
        'n': 1
    },
    {
        'ann': 'ANNOTATED',
        'sub': 'TEST',
        'lis': aTes,
        'n': 1
    },
    {
        'ann': 'UNANNOTATED',
        'sub': 'TRAIN',
        'lis': uTra,
        'n': 1
    },
    {
        'ann': 'UNANNOTATED',
        'sub': 'VALIDATION',
        'lis': uVal,
        'n': 1
    },
    {
        'ann': 'UNANNOTATED',
        'sub': 'TEST',
        'lis': uTes,
        'n': 1
    }
]

# Loop over image lists to create datasets
for x in inf:
    for imgNam in x['lis']:

        # Get species and macroscopy
        aux = imgNam.split('_')
        spe = aux[1]
        mac = aux[2]

        # Get folder
        fol = os.path.join(datFol, x['ann'], x['sub'])

        # Get image patches
        ann = x['ann'] == 'ANNOTATED'
        if ann:
            imgPatLis, masPatLis = fun.patch(
                imgNam = imgNam,
                imgFol = imgFol,
                patShp = (h, w),
                ann = ann,
                masFol = masFol
            )
        else:
            imgPatLis = fun.patch(
                imgNam = imgNam,
                imgFol = imgFol,
                patShp = (h, w),
                ann = ann,
                masFol = masFol
            )
            
        # Save patches
        if ann:
            for imgPat, masPat in zip(imgPatLis, masPatLis):

                # Save image patch
                name = f'IMG_{x['n']}_{spe}_{mac}.png'
                cv2.imwrite(os.path.join(fol, 'IMAGES', name), imgPat)

                # Save mask
                name = f'MAS_{x['n']}_{spe}_{mac}.npy'
                np.save(os.path.join(fol, 'MASKS', name), masPat)

                # Increase index
                x['n'] += 1

        else:
            for imgPat in imgPatLis:

                # Save image patch
                name = f'IMG_{x['n']}_{spe}_{mac}.png'
                cv2.imwrite(os.path.join(fol, name), imgPat)

                # Increase index
                x['n'] += 1