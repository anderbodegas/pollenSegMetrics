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
import pandas as pd

#-----------------------------------------------------------------------------#

# Images and masks folders for annotated images
imgDir = 'ANNOTATIONS/IMAGES'
masDir = 'ANNOTATIONS/MASKS'

# Get names for images selected for validation
imgVal = pd.read_csv('FILES/imgVal.csv')
imgVal = list(imgVal['imgName'])

# Mapping from species name to species label
speDic = {
    'PEONY_O': 0,
    'PEONY_S': 0,
    'MELON': 1,
    'WATERMELON': 2,
    'CUCUMBER': 3,
    'PUMPKIN': 4
}

# Initialize pixel counting for each species and class
dis = {
    'PEONY_O': [0, 0, 0, 0],
    'PEONY_S': [0, 0, 0, 0],
    'MELON': [0, 0, 0, 0],
    'WATERMELON': [0, 0, 0, 0],
    'CUCUMBER': [0, 0, 0, 0],
    'PUMPKIN': [0, 0, 0, 0]
}

# Initialize image counting for each species
num = {
    'PEONY_O': 0,
    'PEONY_S': 0,
    'MELON': 0,
    'WATERMELON': 0,
    'CUCUMBER': 0,
    'PUMPKIN': 0
}

# Set the patch width and heith and initialize the counters for patch names
h, w = 512, 512
nT, nS, nV = 0, 0, 0

# Loop over each mask in the annotations folder
for masNam in os.listdir(masDir):

    # Read image and mask
    imgNam = f'{masNam[:-4]}.jpg'
    img = cv2.imread(os.path.join(imgDir, imgNam), cv2.IMREAD_UNCHANGED)
    mas = np.load(os.path.join(masDir, masNam))

    # Resize each image to nearest dimensions divisible by 512
    if img.shape == (1944, 2592):
        bar = True
        img = cv2.resize(img, (2560, 2048), interpolation = cv2.INTER_LINEAR)
        mas = cv2.resize(mas, (2560, 2048), interpolation = cv2.INTER_NEAREST)
        n, m = 4, 5
    elif img.shape == (1038, 1388):
        bar = False
        img = cv2.resize(img, (1536, 1024), interpolation = cv2.INTER_LINEAR)
        mas = cv2.resize(mas, (1536, 1024), interpolation = cv2.INTER_NEAREST)
        n, m = 2, 3
    elif img.shape == (520, 692):
        bar = False
        img = cv2.resize(img, (512, 512), interpolation = cv2.INTER_LINEAR)
        mas = cv2.resize(mas, (512, 512), interpolation = cv2.INTER_NEAREST)
        n, m = 1, 1

    # Patch each image
    for i in range(n):
        for j in range(m):

            # Ignore patch containing the non-removable scale bar
            if bar & (i == 3) & (j == 4):
                continue

            # Patch the image and mask
            imgRec = img[i * h : (i + 1) * h, j * w : (j + 1) * w]
            masRec = mas[i * h : (i + 1) * h, j * w : (j + 1) * w]

            # Get the species of the patch
            if 'SNAP_' in masNam:
                spe = 'PEONY_O'
            elif 'SNAP-' in masNam:
                spe = 'PEONY_S'
            elif masNam[0] == 'S':
                spe = 'WATERMELON'
            elif masNam[0] == 'C':
                spe = 'PUMPKIN'
            elif masNam[0] == 'M':
                spe = 'MELON'
            elif masNam[0] == 'P':
                spe = 'CUCUMBER'

            # Update species counting and pixel distribution
            num[spe] += 1
            for k in range(4):
                dis[spe][k] += (masRec == k).sum()

            # Save the patch, mask and label in the train or val folders
            if imgNam[:-4] in imgVal:
                cv2.imwrite(f'POLLENDATASETV/IMAGES/IMG_{nV}.png', imgRec)
                np.save(f'POLLENDATASETV/MASKS/MAS_{nV}.npy', masRec)
                np.save(f'POLLENDATASETV/LABELS/LAB_{nV}.npy', speDic[spe])
                nV += 1
            elif imgNam[:5] == 'SNAP-':
                cv2.imwrite(f'POLLENDATASETT/IMAGES/SYN_{nS}.png', imgRec)
                np.save(f'POLLENDATASETT/MASKS/SYN_{nS}.npy', masRec)
                np.save(f'POLLENDATASETT/LABELS/SYN_{nS}.npy', speDic[spe])
                nS += 1
            else:
                cv2.imwrite(f'POLLENDATASETT/IMAGES/IMG_{nT}.png', imgRec)
                np.save(f'POLLENDATASETT/MASKS/MAS_{nT}.npy', masRec)
                np.save(f'POLLENDATASETT/LABELS/LAB_{nT}.npy', speDic[spe])
                nT += 1

# Print the number of patches and save the pixel distribution for each species
print(num)
dis = pd.DataFrame(dis)
dis.to_excel('FILES/dis.xlsx')