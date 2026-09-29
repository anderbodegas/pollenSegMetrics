'''
This script contains some functions and classes needed for the rest of scripts.
'''

#-----------------------------------------------------------------------------#

from torchmetrics.classification import MulticlassConfusionMatrix
from copy import deepcopy

import torch
import torchmetrics
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import cv2
import utils

#-----------------------------------------------------------------------------#

def normalize(array: np.array):
    array = array.sum(axis = 0)
    return array / array.sum()

#-----------------------------------------------------------------------------#

class KLDistance():

    def __init__(self, target: np.array):
        self.target = target
        self.eps = 1e-12

    def __call__(self, distribution: np.array):
        distribution = np.clip(distribution, self.eps, 1)
        distribution = (distribution / distribution.sum()).astype(float)
        return np.sum(self.target * np.log(self.target / distribution))

#-----------------------------------------------------------------------------#

def patchify(array: np.array, patch_size: int, interpolation: str = 'linear'):

    # Get image dimensions
    H_0, W_0 = array.shape

    # Get number of patches
    n = max(int(np.round(H_0 / patch_size, 0)), 1)
    m = max(int(np.round(W_0 / patch_size, 0)), 1)

    # Get new shape
    H, W = n * patch_size, m * patch_size

    # Resize
    if interpolation == 'linear':
        resized = cv2.resize(array, (W, H), interpolation = cv2.INTER_LINEAR)
    elif interpolation == 'nearest':
        resized = cv2.resize(array, (W, H), interpolation = cv2.INTER_NEAREST)

    # Intialize patch and position lists
    patch_list = []
    position_list = []

    # Loop to patch
    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):

            # Get image and mask patch
            patch = resized[i : i + patch_size, j : j + patch_size]

            # Update path and position lists
            patch_list.append(patch)
            position_list.append((i, j))

    return patch_list, position_list, resized.shape

#-----------------------------------------------------------------------------#

def unpatchify(
    patch_list: list,
    position_list: list,
    shape_resized: tuple,
    shape_original: tuple,
    interpolation: str = 'nearest'
):

    # Get patch size
    patch_size = patch_list[0].shape[0]

    # Initialize reconstructed array
    recons = np.zeros(shape_resized)

    # Merge patches
    for patch, (i, j) in zip(patch_list, position_list):

        # Add patch to its position in the reconstructed image
        recons[i : i + patch_size, j : j + patch_size] = patch

    # Resize to the original dimensions
    H, W = shape_original
    if interpolation == 'linear':
        resized = cv2.resize(recons, (W, H), interpolation = cv2.INTER_LINEAR)
    elif interpolation == 'nearest':
        resized = cv2.resize(recons, (W, H), interpolation = cv2.INTER_NEAREST)
    else:
        return recons

    return resized

#-----------------------------------------------------------------------------#

def kaiming_init(m):
    if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        torch.nn.init.kaiming_normal_(
            m.weight,
            mode = 'fan_out',
            nonlinearity = 'relu'
        )
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)

    elif isinstance(m, torch.nn.Linear):
        torch.nn.init.kaiming_normal_(
            m.weight,
            mode = 'fan_in',
            nonlinearity = 'relu'
        )
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)

    elif isinstance(m, torch.nn.BatchNorm2d):
        torch.nn.init.constant_(m.weight, 1)
        torch.nn.init.constant_(m.bias, 0)

#-----------------------------------------------------------------------------#

class MultiDiceCE(torch.nn.Module):
    def __init__(
            self,
            w_class_dice: torch.Tensor,
            w_class_ce: torch.Tensor,
            w_dice: float = 0.5,
            w_ce: float = 0.5,
            background_idx: int = 0
        ):
        super().__init__()
        self.w_class_dice = w_class_dice
        self.w_class_ce = w_class_ce
        self.w_dice = w_dice
        self.w_ce = w_ce
        self.loss_ce = torch.nn.CrossEntropyLoss(
            weight = self.w_class_ce,
            reduction = 'none'
        )
        self.background_idx = background_idx
        self.eps = 1e-6

    def forward(self, y_pred: torch.tensor, y_targ: torch.tensor):

        # Compute CE
        dims = (1, 2)
        ce = self.loss_ce(y_pred, y_targ).mean(dim = dims).mean()

        # Compute Dice
        preds = torch.softmax(y_pred, dim = 1)
        targs = y_targ.long()
        dice = 0.0
        w = 0.0
        for i, w_i in enumerate(self.w_class_dice):
            if i == self.background_idx:
                continue
            targs_i = (targs == i).float()
            preds_i = preds[:, i]
            if targs_i.sum().item() == 0:
                continue
            inter = (preds_i * targs_i).sum(dim = dims)
            union = preds_i.sum(dim = dims) + targs_i.sum(dim = dims)
            dice_i = (2 * inter + self.eps) / (union + self.eps)
            dice += w_i * dice_i.mean()
            w += w_i
        dice = dice / w if (w > 0) else 1

        # Return weighted loss
        return self.w_dice * (1 - dice) + self.w_ce * ce

#-----------------------------------------------------------------------------#

def compute_metrics(computed_matrix: torch.Tensor, per_class: bool = False):

    eps = 1e-8

    # Basic metrics
    TP = torch.diag(computed_matrix)
    FP = computed_matrix.sum(dim = 0) - TP
    FN = computed_matrix.sum(dim = 1) - TP

    # Per-class metrics
    iou = TP / (TP + FP + FN + eps)
    dice = 2 * TP / (2 * TP + FP + FN + eps)
    prec = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)

    if per_class:
        return iou, dice, prec, recall

    # Remove background (class 0)
    fg = slice(1, None)

    iou = iou[fg].mean().item()
    dice = dice[fg].mean().item()
    prec = prec[fg].mean().item()
    recall = recall[fg].mean().item()

    # Global accuracy
    accuracy = (TP.sum() / computed_matrix.sum()).item()

    return iou, dice, prec, recall, accuracy

#-----------------------------------------------------------------------------#

def compute_metrics_pollen(n_pixels: list, confusion_matrix: np.array):

    # Get counts and impact matrices
    n_bg, n_ng, n_gg, n_pt = n_pixels
    (
        impact_matrix_pollen_quantity,
        impact_matrix_germination_ratio,
        impact_matrix_tube_development
    ) = compute_impact_matrices(n_pixels)

    # Compute pollen metrics
    n_tot = n_bg + n_ng + n_gg + n_pt
    metric_pollen_quantity = (n_ng + n_gg) / n_tot
    metric_germination_ratio = n_gg / (n_ng + n_gg) if (n_ng + n_gg) > 0 else 0
    metric_tube_development = n_pt / n_gg if n_gg > 0 else 0

    # Compute expected impacts
    ei_pollen_quantity = (
        confusion_matrix * np.abs(impact_matrix_pollen_quantity)
    ).sum()
    ei_germination_ratio = (
        confusion_matrix * np.abs(impact_matrix_germination_ratio)
    ).sum()
    ei_tube_development = (
        confusion_matrix * np.abs(impact_matrix_tube_development)
    ).sum()

    return (
        metric_pollen_quantity,
        metric_germination_ratio,
        metric_tube_development,
        ei_pollen_quantity,
        ei_germination_ratio,
        ei_tube_development
    )

#-----------------------------------------------------------------------------#

def train(
    model: torch.nn.Module,
    loader_train: torch.utils.data.DataLoader,
    loader_val: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    loss_function: torch.nn.Module,
    n_epochs: int,
    patience_epochs: int,
    folder_checkpoint: str,
    device: torch.device | str
):
    
    # Get logs
    logs = utils.logs

    # Ensure all lists are empty
    for key in logs.keys():
        logs[key] = []
    print('Logs reset')

    # Initialize best loss
    best_loss = np.inf

    # Create confusion matrix
    confusion_matrix = MulticlassConfusionMatrix(
        num_classes = 4
    ).to(device)

    # Move model to device
    model = model.to(device)

    # Start epoch and patience counter
    epoch = 1
    patience_counter = 0

    # Epoch loop
    while (epoch <= n_epochs) and (patience_counter < patience_epochs):

        # Update logs
        logs['epoch'].append(epoch)
        logs['patience_counter'].append(patience_counter)
        logs['learning_rate'].append(optimizer.param_groups[0]['lr'])

        # Get intial time
        time_init = time.time()

        # Train loop
        loss, computed_matrix = loop_train(
            model = model,
            loader_train = loader_train,
            optimizer = optimizer,
            scheduler = scheduler,
            confusion_matrix = confusion_matrix,
            loss_function = loss_function,
            device = device
        )

        # Compute metrics and update logs
        with torch.no_grad():
            iou, dice, precision, recall, accuracy = compute_metrics(
                computed_matrix = computed_matrix
            )
            logs['iou_train'].append(iou)
            logs['dice_train'].append(dice)
            logs['precision_train'].append(precision)
            logs['recall_train'].append(recall)
            logs['accuracy_train'].append(accuracy)
            logs['loss_train'].append(loss)

            # Validation loop
            loss, computed_matrix = loop_val(
                model = model,
                loader_val = loader_val,
                confusion_matrix = confusion_matrix,
                loss_function = loss_function,
                device = device
            )

        # Compute metrics and update logs
        with torch.no_grad():
            iou, dice, precision, recall, accuracy = compute_metrics(
                computed_matrix = computed_matrix
            )
            logs['iou_val'].append(iou)
            logs['dice_val'].append(dice)
            logs['precision_val'].append(precision)
            logs['recall_val'].append(recall)
            logs['accuracy_val'].append(accuracy)
            logs['loss_val'].append(loss)
        
        # Get final time and calculate total time
        time_final = time.time()
        time_total = (time_final - time_init) / 60.0

        # Update logs
        logs['minutes'].append(time_total)

        # Print progress
        print((
            f'EPOCH [{logs['epoch'][-1]} / {n_epochs}] | '
            f'MIN.: {logs['minutes'][-1]: .2f} | '
            f'PATIENCE: {logs['patience_counter'][-1]} | '
            f'LR: {logs['learning_rate'][-1]: .2e} | '
            f'LOSS T.: {logs['loss_train'][-1]: .2f} | '
            f'LOSS V.: {logs['loss_val'][-1]: .2f} | '
        ))

        # Check if loss has improved
        if logs['loss_val'][-1] < best_loss:
            best_loss = logs['loss_val'][-1]
            patience_counter = 0
            torch.save(
                model.state_dict(), f'{folder_checkpoint}/best_loss.pth'
            )
            plot_curves(logs, folder_checkpoint, 'best_loss')
        else:
            patience_counter += 1

        # Plot last model's training process
        plot_curves(logs, folder_checkpoint, 'last')

        # Save logs
        if epoch % 10 == 0:
            logs_df = pd.DataFrame(logs)
            logs_df.to_excel(f'{folder_checkpoint}/logs.xlsx', index = False)

        # Update epoch
        epoch += 1

    # Save logs
    logs_df = pd.DataFrame(logs)
    logs_df.to_excel(f'{folder_checkpoint}/logs.xlsx', index = False)

#-----------------------------------------------------------------------------#

def loop_train(
    model: torch.nn.Module,
    loader_train: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    confusion_matrix: torchmetrics.Metric,
    loss_function,
    device: torch.device | str
):
    
    # Reset confusion matrix
    confusion_matrix.reset()
    
    # Set model in training mode
    if hasattr(model, 'train_only_decoder'):
        model.train_only_decoder()
    else:
        model.train()

    # Initialize epoch loss
    epoch_loss = 0.0

    # Train loop
    for (image, mask) in loader_train:

        # Reset optimizer
        optimizer.zero_grad()

        # Move to device
        image, mask = image.to(device), mask.to(device)

        with torch.autocast(device_type = device, dtype = torch.float32):
            mask_pred = model(image)
        loss = loss_function(mask_pred, mask)

        # Update confusion matrix
        with torch.no_grad():
            preds = torch.argmax(mask_pred, dim = 1)
            confusion_matrix.update(preds, mask)

        # Update epoch loss
        epoch_loss += loss.item()

        # Loss backward
        loss.backward()

        # Optimizer step
        optimizer.step()

        # Scheduler step
        if scheduler:
            scheduler.step()

    # Compute matrix
    with torch.no_grad():
        computed_matrix = confusion_matrix.compute()

    return epoch_loss / len(loader_train), computed_matrix

#-----------------------------------------------------------------------------#

def loop_val(
    model: torch.nn.Module,
    loader_val: torch.utils.data.DataLoader,
    confusion_matrix: torchmetrics.Metric,
    loss_function,
    device: torch.device | str
):
    
    # Reset confusion matrix
    confusion_matrix.reset()
    
    # Set model in evaluation mode
    model.eval()

    # Initialize epoch loss
    epoch_loss = 0.0

    # Disable gradient calculations
    with torch.no_grad():

        # Val loop
        for image, mask in loader_val:

            # Move to device
            image, mask = image.to(device), mask.to(device)

            # Forward pass
            with torch.autocast(device_type = device, dtype = torch.float32):
                mask_pred = model(image)

            # Update confusion matrix
            preds = torch.argmax(mask_pred, dim = 1)
            confusion_matrix.update(preds, mask)

            # Compute loss function
            loss = loss_function(mask_pred, mask)

            # Update epoch loss
            epoch_loss += loss.item()

        # Compute matrix
        computed_matrix = confusion_matrix.compute()

    return epoch_loss / len(loader_val), computed_matrix

#-----------------------------------------------------------------------------#

def plot_curves(logs: dict, folder_checkpoint: str, model_name: str):

    # Get epoch
    epoch = logs['epoch'][-1]

    # Plot progress
    plt.style.use('ggplot')
    plt.plot(
        range(1, epoch + 1),
        logs['loss_train'],
        label = 'Train Loss',
        color = 'red',
        linestyle = '-'
    )
    plt.plot(
        range(1, epoch + 1),
        logs['loss_val'],
        label = 'Val Loss',
        color = 'red',
        linestyle = '--'
    )
    plt.plot(
        range(1, epoch + 1),
        logs['precision_train'],
        label = 'Train Pre',
        color = 'blue',
        linestyle = '-'
    )
    plt.plot(
        range(1, epoch + 1),
        logs['precision_val'],
        label = 'Val Pre',
        color = 'blue',
        linestyle = '--'
    )
    plt.plot(
        range(1, epoch + 1),
        logs['recall_train'],
        label = 'Train Rec',
        color = 'green',
        linestyle = '-'
    )
    plt.plot(
        range(1, epoch + 1),
        logs['recall_val'],
        label = 'Val Rec',
        color = 'green',
        linestyle = '--'
    )
    plt.title('Training Process')
    plt.xlabel('Epoch')
    plt.ylabel('Loss / Precision / Recall')
    plt.ylim(0, 1)
    plt.legend()

    # Save figure
    plt.savefig(f'{folder_checkpoint}/{model_name}.png')
    plt.close()
    plt.style.use('default')

#-----------------------------------------------------------------------------#

def compute_impact_matrices(n_pixels: list):

    # We expect n_pixels array to have n_bg, n_ng, n_gg, and n_pt
    B, N, G, T = n_pixels[0], n_pixels[1], n_pixels[2], n_pixels[3]
    S = B + N + G + T
    R = N + G

    # Compute basic impacts
    I1 = 1. / S
    I2 = -G / (R ** 2 + R) if R > 0 else np.nan
    I3 = N / (R ** 2 + R) if R > 0 else np.nan
    I4 = G / (R ** 2 - R) if R > 1 else np.nan
    I5 = -N / (R ** 2 - R) if R > 1 else np.nan
    I6 = 1. / R if R > 0 else np.nan
    I7 = -T / (G ** 2 + G) if G > 0 else np.nan
    I8 = 1. / G if G > 0 else np.nan
    I9 = T / (G ** 2 - G) if G > 1 else np.nan
    I10 = (G + T) / (G ** 2 - G) if G > 1 else np.nan
    I11 = (-G - T) / (G ** 2 + G) if G > 0 else np.nan

    # Impact matrix for PQ
    impact_matrix_pollen_quantity = np.array([
        [0., I1, I1, 0.],
        [-I1, 0., 0., -I1],
        [-I1, 0., 0., -I1],
        [0., I1, I1, 0.]
    ])

    # Impact matrix for GR
    impact_matrix_germination_ratio = np.array([
        [0., I2, I3, 0.],
        [I4, 0., I6, I4],
        [I5, -I6, 0., I5],
        [0., I2, I3, 0.]
    ])

    # Impact matrix for TD
    impact_matrix_tube_development = np.array([
        [0., 0., I7, I8],
        [0., 0., I7, I8],
        [I9, I9, 0., I10],
        [-I8, -I8, I11, 0.]
    ])

    return (
        impact_matrix_pollen_quantity,
        impact_matrix_germination_ratio,
        impact_matrix_tube_development
    )

#-----------------------------------------------------------------------------#

def controled_round(real_numers: list):

    S = int(np.round(sum(real_numers)))
    integer_numbers = [int(np.floor(x)) for x in real_numers]
    D = S - sum(integer_numbers)
    indexes = sorted(
        range(len(real_numers)),
        key = lambda i: real_numers[i] - np.floor(real_numers[i]),
        reverse = True
    )

    for i in indexes[:D]:
        integer_numbers[i] += 1

    return integer_numbers
