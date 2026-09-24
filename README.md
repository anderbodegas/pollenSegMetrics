# pollen-segmentation

This repository provides scripts to replicate the work at 'Semantic Segmentation for Robust Pollen Viability Assessment'.

![Annotation Example](figure.png)

## Overview

The repository includes tools for:

- Converting COCO-format instance annotations into semantic segmentation masks
- Generating balanced splits based on the Kullback-Leibler divergence
- Generating patched datasets for training
- Training and evaluating segmentation models
- Segmenting and calculating segmentation-derived metrics for all images in the CucurPollen dataset, as well as their corresponding expected impacts (EIs)
- Comparing the segmentation-derived metrics with expert visual scores

These scripts are intended to support reproducibility and simplify further work.

---

## Scripts

### `generate_semantic_masks.py`

Generates semantic segmentation masks from COCO-format annotation files located in: `CucurPollen/annotations`.

For each annotated image, a single-channel mask (`.npy`) is created and saved in: `CucurPollen/masks`.

Pixel values correspond to the following classes:

| Label value | Class name           |
|-------------|----------------------|
| 0           | background           |
| 1           | non_germinated_grain |
| 2           | germinated_grain     |
| 3           | pollen_tube          |

In cases of overlapping annotations, pixel labels are assigned using the following priority: non_germinated_grain > germinated_grain > pollen_tube, ensuring that minority classes overwrite lower-priority labels during mask construction.

This ensures that higher-priority classes overwrite lower-priority labels during mask construction.

---

### `generate_patched_dataset.py`

Creates a ready-to-use dataset of patches with the selected patch size.

For each image flagged as `annotated = True` in: `CucurPollen/metadata/master_image.csv`, the script:

1. Loads the original microscopy image
2. Loads the corresponding semantic mask (`.npy`)  
3. Resizes the image and the mask to the nearest dimensions divisible by the selected patch size.
4. Divides the resized image and mask into patches of the selected patch size.
5. Saves the generated patches to: `CucurPollen/dataset`

Test images are not patched so test metrics can be calculated at the full image level.

---

### `split_train_val_test_kld.py`

Calculates the per-class pixel distribution for each annotated image. Then, it splits annotated images into train, val, and test minimizing the Kullback-Leibler divergence between the full pixel distribution and the pixel distribution in each split for each species.

---

### `datasets.py`

Contains the PyTorch dataset of patched pollen images ready for training.

---

### `models.py`

Contains all the models used in the study, including foundation-based models and baseline models from SMP.

---

### `train_models.py`

Trains the selected model using the CucucPollen annotated subset, previously patched. A set of baseline models can be selected using the SMP package, including U-Net, U-Net++, Deeplabv3, Deeplabv3+, and Segformer. Similarly, a set of foundation-based models can be also selected, incluiding encoders such as SAM3, MedSAM3, Dinov3ViT, CLIP, and MAE. Two decoder configurations can be selected for the latter models: the standard DPT and our proposed architecture.

The script:

1. Creates torch datasets and dataloaders.
2. Initializes models (foundation encoders remain frozen).
3. Performs training and validation loops.
4. Saves logs and best checkpoint to `checkpoints/{model_name}`.
   
A patience criterion based on the validation loss is used to prevent overfitting and save time.

---

### `test_models.py`

Evaluates trained models on the test subset at the full image level.

The script:

1. Loads, preprocesses and patches the test images as in `generate_patched_dataset`.
2. Predicts each patch with the selected trained model.
3. Reconstructs full predicted masks.
4. Calculates test metrics at the full image level.
5. Saves metrics to `test/test_metrics.xlsx`.

---

### `inference_visually_scored.py`

Processes the visually scored images, obtaining predicted masks and calculating the segmentation-derived metrics, as well as their corresponding expected impacts.

---

### `select_highly_sensitive_images.py`

Gets the segmentation-derived metrics for each visually scored image, plots the distribution of their EI with the calculated thresholds, and selects the highly sensitive images.

---

### `evaluate_inference_metrics.py`

Gets the revised segmentation-derived metrics for each visually-scored image and compares them with the visual scores by using the Spearman's correlation, generating violin plots to visualize the relationship between variables.

---

### `utils.py`

Contains some variables needed in other scripts.

---

### `functions.py`

Contains some functions and classes needed for the rest of scripts.

---

## Citation
