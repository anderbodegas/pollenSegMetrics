'''
This script gets the segmentation-derived metrics for each visually scored
image, plots the distribution of their EI with the calculated thresholds, and
selects the highly sensitive images.
'''

#-----------------------------------------------------------------------------#

from utils import map_species

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import shutil

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9
})

#-----------------------------------------------------------------------------#

# Read inference metrics
metrics = pd.read_excel('inference/inference_metrics.xlsx')

# Get species
metrics['species'] = metrics['image_name'].str.split('_').str[1]
metrics['species'] = metrics['species'].map(map_species)

# Initialize thresholds
thresh_dict = {}

#-----------------------------------------------------------------------------#

# Get logarithms
metrics['ei_pollen_number_log'] = np.log10(metrics['ei_pollen_number'])
metrics['ei_germination_log'] = np.log10(metrics['ei_germination'])
metrics['ei_tube_length_log'] = np.log10(metrics['ei_tube_length'])

# Get maps
traits_to_ei = {
    'pollen_number': 'ei_pollen_number_log',
    'germination': 'ei_germination_log',
    'tube_length': 'ei_tube_length_log'
}
latex_ylabel = {
    'pollen_number': r'$\widehat{EI}_{PQ}$',
    'germination': r'$\widehat{EI}_{GR}$',
    'tube_length': r'$\widehat{EI}_{TL}$'
}

#-----------------------------------------------------------------------------#

# Get ordered species
species_ordered = ['Melon', 'Watermelon', 'Cucumber', 'Pumpkin']

#-----------------------------------------------------------------------------#

# Initialize figure
fig, axes = plt.subplots(
    len(traits_to_ei),
    len(species_ordered),
    # figsize=(2.4 * len(groups), 3.2 * len(traits)),
    figsize = (3 * len(species_ordered), 3 * len(traits_to_ei)),
    sharex = False,
    sharey = False
)

#-----------------------------------------------------------------------------#

for j, sp in enumerate(species_ordered):

    # Get subset species
    subset = metrics[metrics['species'] == sp]

    for i, (trait, col) in enumerate(traits_to_ei.items()):

        ax = axes[i, j]

        data = subset[col].dropna()

        if len(data) == 0:
            ax.axis('off')
            continue

        # Compute threshold as 1.5 * IQR over Q3
        q1 = data.quantile(0.25)
        q2 = data.quantile(0.5)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        thresh = q3 + 1.5 * iqr
        thresh_dict[f'{trait}_{sp}'] = thresh

        # Plot histogram
        sns.histplot(
            data,
            bins = 30,
            ax = ax,
            color = 'tab:blue',
            alpha = 0.6
        )

        # Plot line on the median
        ax.axvline(
            q2,
            color = 'black',
            linestyle = '--',
            linewidth = 1,
            label = 'median'
        )

        # Plot line on the threshold (if considered)
        if trait != 'pollen_number':
            ax.axvline(
                thresh,
                color = 'black',
                linestyle = ':',
                linewidth = 1,
                label = 'threshold'
            )

        ax.legend(frameon=False)

        ax.set_xlabel("")
        ax.set_ylabel("")

        if j == 0:
            ax.set_ylabel(latex_ylabel[trait])

        if i == 0:
            ax.set_title(f'{sp}')

        ax.tick_params()

#-----------------------------------------------------------------------------#

# Save figure
plt.tight_layout()
plt.savefig('figures/ei_traits_final.png', dpi = 300)
plt.close()

#------------------------------------------------------------#

# Loop over traits
for trait in ['germination', 'tube_length']:
    folder_plots = f'inference/high_ei_{trait}'
    if not os.path.exists(folder_plots):
        os.makedirs(folder_plots)
        print('Folder created')

    # Loop over images and EI value
    for image_name, ei_trait in zip(
        metrics['image_name'], metrics[f'ei_{trait}_log']
    ):
        _, sp, _, _, _, _, _ = image_name.split('_')
        sp = map_species[sp]

        # If EI exceeds threshol, copy image to the highly sensitive folder
        if ei_trait > thresh_dict[f'{trait}_{sp}']:
            shutil.copy(
                f'inference/plots/{image_name}.png',
                f'inference/high_ei_{trait}/{image_name}.png',
            )