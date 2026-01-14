'''
This script generates a Kullback-Leibler-based train-val-test split for the
annotated dataset.
'''

#-----------------------------------------------------------------------------#

from utils import aInfKL

import numpy as np
import pandas as pd
import functions as fun

#-----------------------------------------------------------------------------#

# Read dataframe
df = pd.read_csv('FILES/pixelDistribution.csv')

# Initialize annotated image lists
aTra = []
aVal = []
aTes = []

# Initialize dataframe for the final distribution
str = {
    'SPECIES': [],
    'SPLIT': [],
    'CLASS': [],
    'N': []
}

for spe in aInfKL.keys():

    # Show progress
    print(f'Processing {spe}...')

    # Filter by species
    dfSpe = df[df['SPECIES'] == spe]

    # Initialize KL Distance
    target = fun.normalize(dfSpe[['N_BG', 'N_NG', 'N_GG', 'N_PT']].to_numpy())
    klDistance = fun.KLDistance(target.astype(float))

    # Get number of iterations
    iters = aInfKL[spe]['ITERS']

    # Loop for each species
    for iter in range(iters):

        # If species is melon or watermelon, initialize with Leica images
        if spe in ['MEL', 'WAT']:
            arr = dfSpe[
                dfSpe['MAC'] == 'LEI'
            ][['IMG_NAME', 'N_BG', 'N_NG', 'N_GG', 'N_PT']].to_numpy()
            np.random.shuffle(arr)

        # Else, initialize with the first 3 images after random shuffle
        else:
            arr = dfSpe[
                ['IMG_NAME', 'N_BG', 'N_NG', 'N_GG', 'N_PT']
            ].to_numpy()
            np.random.shuffle(arr)

        # Get shuffled names and eliminate names from arr
        names = arr[:, 0]
        arr = arr[:, 1:]

        # Initialize split info for current iteration
        splInf = {
            'TRAIN': {
                'ARRAY': arr[0, :].reshape(1, 4),
                'NAMES': [names[0]]
            },
            'VAL': {
                'ARRAY': arr[1, :].reshape(1, 4),
                'NAMES': [names[1]]
            },
            'TEST': {
                'ARRAY': arr[2, :].reshape(1, 4),
                'NAMES': [names[2]]
            }
        }

        # If species is melon or watermelon, initialize again array of images
        if spe in ['MEL', 'WAT']:
            arr = dfSpe[
                dfSpe['MAC'] != 'LEI'
            ][['IMG_NAME', 'N_BG', 'N_NG', 'N_GG', 'N_PT']].to_numpy()
            np.random.shuffle(arr)

            # Get shuffled names and eliminate names from arr
            names = arr[:, 0]
            arr = arr[:, 1:]

            # Get counts and initialize visited images
            counts = aInfKL[spe]['COUNTS']
            visited = []
        else:
            # Get counts - 1 and initialize visited images
            counts = [x - 1 for x in aInfKL[spe]['COUNTS']]
            visited = [0, 1, 2]

        # Distribute splits randomly
        splits = np.repeat(list(splInf.keys()), counts)
        np.random.shuffle(splits)

        # Initialize best split
        if iter == 0:
            bestSplit = {
                'ITER': None,
                'KL_MEAN': np.inf,
                'SPLIT_INFO': splInf
            }

        # Loop over splits and add best image
        for i, split in enumerate(splits):

            # Initialize idx and best KL
            idx, klBest = None, np.inf

            # Loop over images and find the best add
            for j in range(arr.shape[0]):

                # Ignore if already visited
                if j in visited:
                    continue

                # Try adding image
                splitAux = np.vstack([splInf[split]['ARRAY'], arr[j]])
                kl = klDistance(fun.normalize(splitAux))

                # Update best idx and kl
                if kl < klBest:
                    idx, klBest = j, kl

            # Update split information
            splInf[split]['ARRAY'] = np.vstack([
                splInf[split]['ARRAY'],
                arr[idx]
            ])
            splInf[split]['NAMES'].append(names[idx])

            # Update visited indices
            visited.append(idx)

        # Get mean KL for current iteration
        klMean = np.mean([
            klDistance(fun.normalize(splInf['TRAIN']['ARRAY'])),
            klDistance(fun.normalize(splInf['VAL']['ARRAY'])),
            klDistance(fun.normalize(splInf['TEST']['ARRAY']))
        ])

        # Update best split information
        if klMean < bestSplit['KL_MEAN']:
            bestSplit['ITER'] = iter
            bestSplit['KL_MEAN'] = klMean
            bestSplit['SPLIT_INFO'] = splInf

        # Print progess
        print(f'Iter [{iter + 1} / {iters}] | Mean KL: {np.round(klMean, 6)}')

    # Add best split for each species
    aInfKL[spe]['BEST_SPLIT'] = bestSplit

    # Update final split lists
    aTra += aInfKL[spe]['BEST_SPLIT']['SPLIT_INFO']['TRAIN']['NAMES']
    aVal += aInfKL[spe]['BEST_SPLIT']['SPLIT_INFO']['VAL']['NAMES']
    aTes += aInfKL[spe]['BEST_SPLIT']['SPLIT_INFO']['TEST']['NAMES']

    # Update final pixel distribution table
    for split in ['TRAIN', 'VAL', 'TEST']:
        pixels = aInfKL[spe]['BEST_SPLIT']['SPLIT_INFO'][split]['ARRAY'].sum(
            axis = 0
        )
        for i, cls in enumerate(['N_BG', 'N_NG', 'N_GG', 'N_PT']):
            str['SPECIES'].append(spe)
            str['SPLIT'].append(split)
            str['CLASS'].append(cls)
            str['N'].append(pixels[i])
            
# Save final split lists
np.savetxt('FILES/aTraKL.txt', sorted(aTra), fmt = '%s')
np.savetxt('FILES/aValKL.txt', sorted(aVal), fmt = '%s')
np.savetxt('FILES/aTesKL.txt', sorted(aTes), fmt = '%s')

# Save final pixel distribution
dis = pd.DataFrame(str)
dis.to_excel('FILES/pixelDistributionKL.xlsx', index = False)