'''
This scripts calculates the per-class pixel distribution for each annotated
image. Then, it splits annotated images into train, val, and test minimizing
the Kullback-Leibler divergence between the full pixel distribution and the
pixel distribution in each split for each species.
'''

#-----------------------------------------------------------------------------#

from utils import split_information
from functions import normalize, KLDistance

import numpy as np
import pandas as pd
import json

#-----------------------------------------------------------------------------#

# Image and mask folders
masks_folder = 'CucurPollen/masks'

# Read master_image table
master_image = pd.read_csv('CucurPollen/metadata/master_image.csv', sep = ';')
master_image = master_image[master_image['annotated']]

# Initialize dataframe for the initial pixel distribution
pixel_distribution = {
    'image_name': [],
    'image_path': [],
    'species': [],
    'microscopy': [],
    'bg': [],
    'ng': [],
    'gg': [],
    'pt': []
}

# Initialize dataframe for the final distribution
pixel_distribution_final = {
    'species': [],
    'split': [],
    'class': [],
    'n': []
}

# Initialize image to split assignment
split_lists = {
    'train': [],
    'val': [],
    'test': []
}

# Initialize random generator with seed 42
generator = np.random.default_rng(seed = 42)


#-----------------------------------------------------------------------------#

# Loop over annotated images and calculate per-class pixel distribution
for image_name, image_path in zip(master_image['name'], master_image['path']):

    # Read mask
    mask = np.load(f'{masks_folder}/{image_name}.npy')

    # Get species and microscopy
    aux = image_name.split('_')
    species, microscopy = aux[1], aux[2]

    # Update distribution
    pixel_distribution['image_name'].append(image_name)
    pixel_distribution['image_path'].append(image_path)
    pixel_distribution['species'].append(species)
    pixel_distribution['microscopy'].append(microscopy)
    pixel_distribution['bg'].append((mask == 0).sum())
    pixel_distribution['ng'].append((mask == 1).sum())
    pixel_distribution['gg'].append((mask == 2).sum())
    pixel_distribution['pt'].append((mask == 3).sum())

# Convert to dataframe
pixel_distribution = pd.DataFrame(pixel_distribution)

#-----------------------------------------------------------------------------#

# Loop over species
for species in split_information.keys():

    # Filter pixel distribution by species
    pixel_distribution_species = pixel_distribution[
        pixel_distribution['species'] == species
    ]

    # Initialize KL Distance
    target = normalize(
        pixel_distribution_species[['bg', 'ng', 'gg', 'pt']].to_numpy()
    )
    kl_distance = KLDistance(target.astype(float))

    # Get predefined number of iterations for each species
    iterations = split_information[species]['iterations']

    # Iterate
    for iter in range(iterations):

        # If species is melon or watermelon, start with the 3 Leica images
        if species in ['MEL', 'WAT']:
            array = pixel_distribution_species[
                pixel_distribution_species['microscopy'] == 'LEI'
            ][['image_name', 'bg', 'ng', 'gg', 'pt']].to_numpy()
            generator.shuffle(array)

        # Else, start with 3 random images
        else:
            array = pixel_distribution_species[
                ['image_name', 'bg', 'ng', 'gg', 'pt']
            ].to_numpy()
            generator.shuffle(array)

        # Get shuffled names and eliminate names from array
        names = array[:, 0]
        array = array[:, 1:]

        # Initialize split info for current iteration
        split_information_iter = {
            'train': {
                'array': array[0, :].reshape(1, 4),
                'names': [names[0]]
            },
            'val': {
                'array': array[1, :].reshape(1, 4),
                'names': [names[1]]
            },
            'test': {
                'array': array[2, :].reshape(1, 4),
                'names': [names[2]]
            }
        }

        # If species is melon or watermelon, initialize again array of images
        if species in ['MEL', 'WAT']:
            array = pixel_distribution_species[
                pixel_distribution_species['microscopy'] != 'LEI'
            ][['image_name', 'bg', 'ng', 'gg', 'pt']].to_numpy()
            generator.shuffle(array)

            # Get shuffled names and eliminate names from array
            names = array[:, 0]
            array = array[:, 1:]

            # Get counts and initialize visited images
            counts = split_information[species]['counts']
            visited = []
        else:
            # Get counts - 1 and initialize visited images
            counts = [
                x - 1 for x in split_information[species]['counts']
            ]
            visited = [0, 1, 2]

        # Distribute splits randomly
        splits = np.repeat(list(split_information_iter.keys()), counts)
        generator.shuffle(splits)

        # Initialize best split
        if iter == 0:
            best_split = {
                'iteration': None,
                'kl_mean': np.inf,
                'split_information': split_information_iter
            }

        # Loop over splits and add best image
        for i, split in enumerate(splits):

            # Initialize idx and best KL
            idx, best_kl = None, np.inf

            # Loop over images and find the best add
            for j in range(array.shape[0]):

                # Ignore if already visited
                if j in visited:
                    continue

                # Try adding image
                split_aux = np.vstack([
                    split_information_iter[split]['array'], array[j]
                ])
                kl = kl_distance(normalize(split_aux))

                # Update best idx and kl
                if kl < best_kl:
                    idx, best_kl = j, kl

            # Update split information
            split_information_iter[split]['array'] = np.vstack([
                split_information_iter[split]['array'],
                array[idx]
            ])
            split_information_iter[split]['names'].append(names[idx])

            # Update visited indices
            visited.append(idx)

        # Get mean KL for current iteration
        kl_mean = np.mean([
            kl_distance(normalize(split_information_iter['train']['array'])),
            kl_distance(normalize(split_information_iter['val']['array'])),
            kl_distance(normalize(split_information_iter['test']['array']))
        ])

        # Update best split information
        if kl_mean < best_split['kl_mean']:
            best_split['iteration'] = iter
            best_split['kl_mean'] = kl_mean
            best_split['split_information'] = split_information_iter

        # Print progess
        print(
            f'Iter [{iter + 1} / {iterations}] |',
            f'Mean KL: {np.round(kl_mean, 6)}'
        )

    # Add best split for each species
    split_information[species]['best_split'] = best_split

    for split in ['train', 'val', 'test']:

        # Update final split lists
        split_lists[split] += split_information[
            species
        ]['best_split']['split_information'][split]['names']

        # Update final pixel distribution table
        pixels = split_information[
            species
        ]['best_split']['split_information'][split]['array'].sum(
            axis = 0
        )
        for i, cls in enumerate(['bg', 'ng', 'gg', 'pt']):
            pixel_distribution_final['species'].append(species)
            pixel_distribution_final['split'].append(split)
            pixel_distribution_final['class'].append(cls)
            pixel_distribution_final['n'].append(pixels[i])

# Save split lists
with open('files/split_lists_kld.json', 'w') as src:
    json.dump(split_lists, src, indent = 4)

# Save final pixel distribution
pixel_distribution_final = pd.DataFrame(pixel_distribution_final)
pixel_distribution_final.to_excel(
    'files/pixel_distribution_final.xlsx',
    index = False
)