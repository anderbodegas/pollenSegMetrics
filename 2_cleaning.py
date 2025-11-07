'''
This script loops over raw images and preprocess them to ensure all images are
grayscale, min-max normalized and with pollen objects appearing always darker
than background. It also saves annotated cleaned images in the annotations
folder.
'''

#-----------------------------------------------------------------------------#

import os
import cv2
import pandas as pd

#-----------------------------------------------------------------------------#

# Folder of raw and cleaned images
folR0 = 'IMAGES/RAW/'
folC0 = 'IMAGES/CLEANED/'

# Get names for annotated images and repeated images
masLis = [masNam[:-4] for masNam in os.listdir('ANNOTATIONS/MASKS')]
imgRep = pd.read_csv('FILES/imgRep.csv')
imgRep = list(imgRep['imgName'])


flag = True

# Loop over year folders
for yea in ['2023', '2024', 'HOSHINO']:
    folR = os.path.join(folR0, yea)
    folC = os.path.join(folC0, yea)

    # Loop over species folders
    for spe in os.listdir(folR):
        folR = os.path.join(folR, spe)
        folC = os.path.join(folC, spe)

        # Loop over raw images within each species
        for imgNam in os.listdir(folR):

            # Ignore image if is repeated
            if imgNam in imgRep:
                continue

            # Read the image
            img = cv2.imread(
                filename = os.path.join(folR, imgNam),
                flags = cv2.IMREAD_UNCHANGED
            )

            # Get only the RGB channels in case it's a multi-channel image
            if len(img.shape) > 2:
                if img.shape[2] > 3:
                    img = img[..., :3]
                
                # Convert RGB images to grayscale
                img = cv2.cvtColor(src = img, code = cv2.COLOR_BGR2GRAY)

            # Invert required images to ensure pollen objects appear darker
            if img.shape == (1944, 2592):
                img = cv2.bitwise_not(src = img)

            # Min-Max normalize the whole image
            img = img - img.min()
            img = ((img / img.max()) * 255).astype('uint8')

            # Write the image in the cleaned folder
            cv2.imwrite(
                filename = os.path.join(folC, f'{imgNam[:-4]}.jpg'),
                img = img
            )

            # If it's an annotated image, save it in the annotations folder too
            if imgNam[:-4] in masLis:
                cv2.imwrite(
                    filename = f'ANNOTATIONS/IMAGES/{imgNam[:-4]}.jpg',
                    img = img
                )