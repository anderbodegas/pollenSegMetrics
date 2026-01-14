'''
This script generates a random train-val-test split for the annotated and
unannotated dataset.
'''

#-----------------------------------------------------------------------------#

from utils import aInfRand, uInfRand

import os
import numpy as np

#-----------------------------------------------------------------------------#

# Image and mask folders
masFol = 'ANNOTATIONS/MASKS'
imgFol = 'IMAGES/CLEAN'

# Annotated and unannotated image lists
aTra = []
aVal = []
aTes = []
uTra = []
uVal = []
uTes = []

# Distributions

# Get annotated and all cleaned image names
masLis = [x[:-4] for x in os.listdir(masFol)]
imgLis = [x[:-4] for x in os.listdir(imgFol)]

# Shuffle lists
np.random.seed(123)
np.random.shuffle(masLis)
np.random.shuffle(imgLis)

# Loop over annotated images list to get annotated split
for masNam in masLis:

    # Get species and macroscopy
    aux = masNam.split('_')
    key = f'{aux[1]}_{aux[2]}'

    # Update distribution
    if aInfRand[key]['N_VAL'] < aInfRand[key]['T_VAL']:
        aVal.append(masNam)
        aInfRand[key]['N_VAL'] += 1
    elif aInfRand[key]['N_TES'] < aInfRand[key]['T_TES']:
        aTes.append(masNam)
        aInfRand[key]['N_TES'] += 1
    else:
        aTra.append(masNam)
        aInfRand[key]['N_TRA'] += 1

# Loop over cleaned images list to get unannotated split
for imgNam in imgLis:

    # Ignore if it's in the annotated dataset
    if imgNam in masLis:
        continue

    # Get species and macroscopy
    aux = imgNam.split('_')
    key = f'{aux[1]}_{aux[2]}'

    # Update distribution
    if uInfRand[key]['N_TRA'] < uInfRand[key]['T_TRA']:
        uTra.append(imgNam)
        uInfRand[key]['N_TRA'] += 1
    elif uInfRand[key]['N_VAL'] < uInfRand[key]['T_VAL']:
        uVal.append(imgNam)
        uInfRand[key]['N_VAL'] += 1
    elif uInfRand[key]['N_TES'] < uInfRand[key]['T_TES']:
        uTes.append(imgNam)
        uInfRand[key]['N_TES'] += 1

# Save splits
np.savetxt('FILES/aTraRand.txt', sorted(aTra), fmt = '%s')
np.savetxt('FILES/aValRand.txt', sorted(aVal), fmt = '%s')
np.savetxt('FILES/aTesRand.txt', sorted(aTes), fmt = '%s')
np.savetxt('FILES/uTraRand.txt', sorted(uTra), fmt = '%s')
np.savetxt('FILES/uValRand.txt', sorted(uVal), fmt = '%s')
np.savetxt('FILES/uTesRand.txt', sorted(uTes), fmt = '%s')