'''
This script loops over raw images and preprocess them to ensure all images are
grayscale, min-max normalized and with pollen objects appearing always darker
than background. It also saves annotated cleaned images in the annotations
folder.
'''

#-----------------------------------------------------------------------------#

from utils import assMap, speMap, macMap

import os
import cv2
import pandas as pd
import json

#-----------------------------------------------------------------------------#

# Folder of raw and cleaned images
folR0 = 'IMAGES/RAW'
folC = 'IMAGES/CLEAN'

# Get names for annotated images and repeated images
masLis = [masNam[:-4] for masNam in os.listdir('ANNOTATIONS/MASKS')]
imgRep = pd.read_csv('FILES/imgRep.csv')
imgNoi = pd.read_csv('FILES/imgNoisy.csv')
imgRep = list(imgRep['imgName'])
imgNoi = list(imgNoi['imgName'])

# Name mappings

namMap = {}
cont = 1

# Loop over year folders
for ass in os.listdir(folR0):

    # Print assay
    print(ass)

    folR1 = os.path.join(folR0, ass)

    # Loop over species folders
    for spe in os.listdir(folR1):

        # Print species
        print(spe)

        folR = os.path.join(folR1, spe)

        # Loop over raw images within each species
        for imgNam in os.listdir(folR):

            # Ignore image if is repeated
            if imgNam[:-4] in imgRep:
                print(f'{imgNam} repeated')
                continue

            # Ignore image if its excesively noisy
            if imgNam[:-4] in imgNoi:
                print(f'{imgNam} noisy')
                continue

            # Read the image
            img = cv2.imread(
                filename = os.path.join(folR, imgNam),
                flags = cv2.IMREAD_UNCHANGED
            )
            
            # Get shape
            shp = img.shape

            # Get only the RGB channels in case it's a multi-channel image
            if len(shp) > 2:
                if shp[2] > 3:
                    img = img[..., :3]
                
                # Convert RGB images to grayscale
                img = cv2.cvtColor(src = img, code = cv2.COLOR_BGR2GRAY)

            # Get new shape
            shp = img.shape

            # Invert required images to ensure pollen objects appear darker
            if shp == (1944, 2592):
                img = cv2.bitwise_not(src = img)

            # Min-Max normalize the whole image
            img = img - img.min()
            img = ((img / img.max()) * 255).astype('uint8')

            # Create name
            if ass != 'HOSHINO':
                name = imgNam[:-4].replace(
                    '-', '_'
                ).replace(
                    '.', '_'
                ).replace(
                    'M0', 'M'
                ).replace(
                    'S0', 'S'
                ).replace(
                    'P0', 'P'
                ).replace(
                    '_ch00', ''
                )
                name = f'{assMap[ass]}_{speMap[spe]}_{macMap[shp]}_{name}'
            else:
                name = f'{assMap[ass]}_{speMap[spe]}_{macMap[shp]}_{cont}'
                cont += 1

            if name == 'A23_PUM_LEI_CM44_BQ6_2_BIS_1':
                name = 'A23_PUM_LEI_CM44_BQ6_2_4'
            elif name == 'A23_PUM_LEI_CM44_BQ6_2_BIS_2':
                name = 'A23_PUM_LEI_CM44_BQ6_2_5'

            if name in namMap.keys():
                raise Exception(f'Nombre ya existe ({name})')
            namMap.update({imgNam[:-4]: name})

            print(name)

            # Write the image in the cleaned folder
            cv2.imwrite(
                filename = os.path.join(folC, f'{name}.png'),
                img = img
            )

with open('FILES/namMap.json', 'w') as f:
    json.dump(namMap, f, indent = 4)