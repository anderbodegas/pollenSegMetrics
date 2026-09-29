'''
This script gets the revised segmentation-derived metrics for each image and
compares them with the visual scores by using the Spearman's correlation,
generating violin plots to visualize the relationship between variables.
'''

#-----------------------------------------------------------------------------#

from utils import map_species
from scipy.stats import spearmanr

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#-----------------------------------------------------------------------------#

map_traits = {
    'pollen_quantity': 'Pollen Quantity',
    'germination_ratio': 'Germination Ratio',
    'tube_development': 'Tube Development'
}

map_metrics_latex = {
    'pollen_quantity': r'$PQ$',
    'germination_ratio': r'$GR$',
    'tube_development': r'$TD$'
}

# Read visual scores and revised model metrics
metrics = pd.read_excel('inference/inference_metrics_revised.xlsx')
metrics['species'] = metrics['image_name'].str.split('_').str[1]

# Loop over traits
for trait in ['pollen_quantity', 'germination_ratio', 'tube_development']:

    share = True
    if trait == 'tube_development':
        share = False

    score = f'score_{trait}'
    metric = f'metric_{trait}'

    # Initialize figure
    fig, ax = plt.subplots(
        1,
        len(map_species.keys()),
        figsize = (3 * len(map_species.keys()), 4),
        sharey = share
    )

    # Loop over species
    for ax, species in zip(ax, map_species.keys()):

        metrics_plot = metrics[metrics['species'] == species][[score, metric]]
        metrics_plot = metrics_plot.dropna()

        # Compute Spearman's correlation
        rho, pval = spearmanr(metrics_plot[score], metrics_plot[metric])

        order = sorted(metrics_plot[score].unique())

        # Plot violin plot
        sns.violinplot(
            data = metrics_plot,
            x = score,
            y = metric,
            order = order,
            inner = None,
            cut = 0,
            ax = ax
        )

        # Set limits
        if trait == 'pollen_quantity':
            ax.set_ylim(-0.05, 0.25)
        elif trait == 'germination_ratio':
            ax.set_ylim(-0.05, 1.05)

        ax.set_ylabel('')
        ax.set_xlabel('')
        ax.set_title(f'{map_species[species]}\nSpearman ρ = {rho:.2f}')

    # Save figure
    fig.supxlabel(f'Visual Score for {map_traits[trait]}')
    fig.supylabel(map_metrics_latex[trait])
    plt.tight_layout()
    plt.savefig(f'figures/violin_{trait}.png', dpi = 300)
    plt.close()
