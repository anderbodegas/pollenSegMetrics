'''
This script generates a dataframe with the number of pixels for each image and
class. It is necessary for the splitKL.py script.
'''

#-----------------------------------------------------------------------------#

import os
import numpy as np
import pandas as pd

#-----------------------------------------------------------------------------#

# Image and mask folders
masFol = 'ANNOTATIONS/MASKS'
imgFol = 'IMAGES/CLEAN'

# Initialize structure for the dataframe
str = {
    'IMG_NAME': [],
    'BG': [],
    'NG': [],
    'GG': [],
    'PT': [],
    'MEL': [],
    'WAT': [],
    'CUC': [],
    'PUM': [],
    'PEO': [],
    'AC1': [],
    'AC2': [],
    'LEI': []
}

# Get annotated and all cleaned image names
masLis = os.listdir(masFol)
imgLis = os.listdir(imgFol)

# Loop over annotated images list to get annotated split
for masNam in masLis:

    # Read mask
    mas = np.load(os.path.join(masFol, masNam))

    # Get species and macroscopy
    aux = masNam.split('_')
    spe, mac = aux[1], aux[2]

    # Update distribution
    str['IMG_NAME'].append(masNam[:-4])
    for key in str.keys():
        if key != 'IMG_NAME':
            str[key].append(0)
    str['BG'][-1] += (mas == 0).sum()
    str['NG'][-1] += (mas == 1).sum()
    str['GG'][-1] += (mas == 2).sum()
    str['PT'][-1] += (mas == 3).sum()
    str[spe][-1] += 1
    str[mac][-1] += 1

# Save dataframe
df = pd.DataFrame(str)
df.to_csv('FILES/pixelDistribution.csv', index = False)