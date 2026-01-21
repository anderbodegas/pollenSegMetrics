'''
This script loops over raw images and preprocess them to ensure all images are
grayscale, min-max normalized and with pollen objects appearing always darker
than background. It also saves annotated cleaned images in the annotations
folder.
'''

#-----------------------------------------------------------------------------#

from utils import assayLong2Short, speciesLong2Short, shape2Macroscopy

import os
import cv2
import pandas as pd
import json

#-----------------------------------------------------------------------------#

# Folders for raw and clean images
folderRaw0 = 'IMAGES/RAW'
folderClean = 'IMAGES/CLEAN'

# Get names for annotated and repeated and noisy images
maskList = [maskName[:-4] for maskName in os.listdir('ANNOTATIONS/MASKS')]
imageListRepeated = pd.read_csv('FILES/imageListRepeated.csv')
imageListNoisy = pd.read_csv('FILES/imageListNoisy.csv')
imageListRepeated = list(imageListRepeated['imageName'])
imageListNoisy = list(imageListNoisy['imageName'])

# Initialize name mapping
imageNameOriginal2New = {}
countHoshino = 1

# Loop over assay folders
for assay in os.listdir(folderRaw0):

    # Print assay
    print(assay)

    # Get next level of raw folder
    folderRaw1 = os.path.join(folderRaw0, assay)

    # Loop over species folders
    for species in os.listdir(folderRaw1):

        # Print species
        print(species)

        # Get next level of raw folder
        folderRaw = os.path.join(folderRaw1, species)

        # Loop over raw images within each species
        for imageName in os.listdir(folderRaw):

            # Ignore image if is repeated
            if imageName[:-4] in imageListRepeated:
                print(f'{imageName} repeated')
                continue

            # Ignore image if its excesively noisy
            if imageName[:-4] in imageListNoisy:
                print(f'{imageName} noisy')
                continue

            # Read the image
            image = cv2.imread(
                filename = os.path.join(folderRaw, imageName),
                flags = cv2.IMREAD_UNCHANGED
            )
            
            # Get shape
            shape = image.shape

            # Get only the RGB channels in case it has more channels
            if len(shape) > 2:
                if shape[2] > 3:
                    image = image[..., :3]
                
                # Convert RGB images to grayscale
                image = cv2.cvtColor(src = image, code = cv2.COLOR_BGR2GRAY)

            # Get new shape
            shape = image.shape

            # Invert Leica images to ensure pollen objects appear dark
            if shape == (1944, 2592):
                image = cv2.bitwise_not(src = image)

            # Min-Max normalize the whole image
            image = image - image.min()
            image = ((image / image.max()) * 255).astype('uint8')

            # Create name
            if assay != 'HOSHINO':

                # Standardize notation
                name = imageName[:-4].replace(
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
                name = (
                    f'{assayLong2Short[assay]}_'
                    f'{speciesLong2Short[species]}_'
                    f'{shape2Macroscopy[shape]}_'
                    f'{name}'
                )
            else:
                name = (
                    f'{assayLong2Short[assay]}_'
                    f'{speciesLong2Short[species]}_'
                    f'{shape2Macroscopy[shape]}_'
                    f'{countHoshino}'
                )
                countHoshino += 1

            # Eliminate 'BIS' from names
            if name == 'A23_PUM_LEI_CM44_BQ6_2_BIS_1':
                name = 'A23_PUM_LEI_CM44_BQ6_2_4'
            elif name == 'A23_PUM_LEI_CM44_BQ6_2_BIS_2':
                name = 'A23_PUM_LEI_CM44_BQ6_2_5'

            # Check if name already exists
            if imageName[:-4] in imageNameOriginal2New.keys():
                print(f'Nombre original ya existe: {imageName[:-4]}')
                continue
            
            if name in imageNameOriginal2New.values():
                print(f'Nombre nuevo ya existe: {name}')
                continue

            # Update mapping
            imageNameOriginal2New.update({imageName[:-4]: name})

            # Print new name
            print(name)

            # Write the image in the cleaned folder
            cv2.imwrite(
                filename = os.path.join(folderClean, f'{name}.png'),
                img = image
            )

# Save the name mapping for next scripts
with open('FILES/imageNameOriginal2New.json', 'w') as f:
    json.dump(imageNameOriginal2New, f, indent = 4)