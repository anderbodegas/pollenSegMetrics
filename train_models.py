'''
This script trains the models using the patched pollen dataset. A set of
baseline models can be selected using the SMP package, including U-Net,
U-Net++, Deeplabv3, Deeplabv3+, and Segformer. Similarly, a set of
foundation-based models can be selected, incluing SAM3, MedSAM3, Dinov3ViT,
MAE, and CLIP.

A patience criterion based on the validation loss is used to prevent
overfitting and save time.

A folder named 'checkpoints/{model_name}' is created in the root folder to
store the logs and model checkpoints.
'''

#-----------------------------------------------------------------------------#

from functions import kaiming_init, MultiDiceCE, train
from utils import model_requirements
from datasets import PollenDataset
from models import initialize_models

import os
import torch
import numpy as np
import random

#-----------------------------------------------------------------------------#

# Reproducibility
seed = 42
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
    
#-----------------------------------------------------------------------------#

# Options
model_name = 'unet'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

#-----------------------------------------------------------------------------#

# Ensure checkpoint folder exists
folder_checkpoint = f'checkpoints/{model_name}'
if not os.path.exists(folder_checkpoint):
    os.makedirs(folder_checkpoint)
    print('Folder created')

# Number of epochs depends on model type
if model_name in [
    'unet',
    'unet++',
    'deeplabv3',
    'deeplabv3+',
    'segformer'
]:
    n_epochs = 100
    patience_epochs = 10
else:
    n_epochs = 50
    patience_epochs = 5 

# Get model requirements
input_size = model_requirements[model_name]['input_size']
batch_size = model_requirements[model_name]['batch_size']
model_type = model_requirements[model_name]['model_type']

# Create datasets for each split
dataset_train = PollenDataset(
    folder = f'CucurPollen/datasets/dataset_{input_size}/train',
    model_type = model_type,
    augment = True
)
dataset_val = PollenDataset(
    folder = f'CucurPollen/datasets/dataset_{input_size}/val',
    model_type = model_type,
    augment = False
)

# Get generator for reproducibility
generator = torch.Generator()
generator.manual_seed(seed)

# Get number of workers
num_workers = min(4, os.cpu_count())

# Get worker initializon function
def seed_worker(worker_id: int):
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Get train and val loaders
loader_train = torch.utils.data.DataLoader(
    dataset_train,
    batch_size = batch_size,
    shuffle = True,
    generator = generator,
    num_workers = num_workers,
    worker_init_fn = seed_worker
)
loader_val = torch.utils.data.DataLoader(
    dataset_val,
    batch_size = batch_size,
    shuffle = False,
    generator = generator,
    num_workers = num_workers,
    worker_init_fn = seed_worker
)

# Initialize model
model = initialize_models(model_name)

# Kaiming initialization
if hasattr(model, 'train_only_decoder'):
    with torch.no_grad():
        model.decoder.apply(fn = kaiming_init)
else:
    with torch.no_grad():
        model.apply(fn = kaiming_init)

# Freeze encoder
if hasattr(model, 'train_only_decoder'):
    for param in model.encoder.parameters():
        param.requires_grad = False

# Initialize optimizer
optimizer = torch.optim.AdamW(
    params = [p for p in model.parameters() if p.requires_grad],
    lr = 1e-3,
    weight_decay = 1e-3
)

# Scheduler
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr = 1e-4,
    total_steps = n_epochs * len(loader_train),
    pct_start = 0.1,
    div_factor = 10,
    final_div_factor = 100
)

# Criterion
loss_function = MultiDiceCE(
    w_class_dice = torch.tensor([0, 1/3, 1/3, 1/3]),
    w_class_ce = torch.tensor([0.0050, 0.3603, 0.3463, 0.2884]),
    w_dice = 0.75,
    w_ce = 0.25,
    background_idx = 0
)
loss_function = loss_function.to(device)

# Show number of frozen and trainable parameters
n_frozen_params = sum(
    param.numel() for param in model.parameters() if not param.requires_grad
)
n_trainable_params = sum(
    param.numel() for param in model.parameters() if param.requires_grad
)
print(model_name)
print(f'Frozen params: {np.round(n_frozen_params / 1e6, 2)}M')
print(f'Trainable params: {np.round(n_trainable_params / 1e6, 2)}M\n')

# Train model
train(
    model = model,
    loader_train = loader_train,
    loader_val = loader_val,
    optimizer = optimizer,
    scheduler = scheduler,
    loss_function = loss_function,
    n_epochs = n_epochs,
    patience_epochs = patience_epochs,
    folder_checkpoint = folder_checkpoint,
    device = device
)