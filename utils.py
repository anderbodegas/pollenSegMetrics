'''
This script contains some variables needed in other scripts.
'''

#-----------------------------------------------------------------------------#

from torchvision.transforms import v2

import torch

#-----------------------------------------------------------------------------#

map_species = {
    'MEL': 'Melon',
    'WAT': 'Watermelon',
    'CUC': 'Cucumber',
    'PUM': 'Pumpkin'
}

#-----------------------------------------------------------------------------#

split_information = {
    'MEL': {
        'counts': [32, 5, 5],
        'iterations': 1000,
        'best_split': None
    },
    'WAT': {
        'counts': [32, 5, 5],
        'iterations': 1000,
        'best_split': None
    },
    'CUC': {
        'counts': [12, 2, 2],
        'iterations': 10000,
        'best_split': None
    },
    'PUM': {
        'counts': [12, 2, 2],
        'iterations': 10000,
        'best_split': None
    }
}

#-----------------------------------------------------------------------------#

# Logs for training
logs = {
    'epoch': list(),
    'minutes': list(),
    'patience_counter': list(),
    'learning_rate': list(),
    'loss_train': list(),
    'loss_val': list(),
    'iou_train': list(),
    'iou_val': list(),
    'dice_train': list(),
    'dice_val': list(),
    'precision_train': list(),
    'precision_val': list(),
    'recall_train': list(),
    'recall_val': list(),
    'accuracy_train': list(),
    'accuracy_val': list()
}

# Test metrics
test_metrics = {
    'dataset_name': list(),
    'model_name': list(),
    'fiou': list(),
    'fdice': list(),
    'fprec': list(),
    'frecall': list(),
    'ei_pollen_number': list(),
    'ei_germination': list(),
    'ei_tube_development': list()
}

# Inference metrics
inference_metrics = {
    'image_name': list(),
    'score_pollen_number': list(),
    'score_germination': list(),
    'score_tube_length': list(),
    'metric_pollen_number': list(),
    'metric_germination': list(),
    'metric_tube_length': list(),
    'ei_pollen_number': list(),
    'ei_germination': list(),
    'ei_tube_development': list()
}

#-----------------------------------------------------------------------------#

# Model requirements
model_requirements = {
    'unet': {
        'input_size': 512,
        'batch_size': 16,
        'model_type': 'custom'
    },
    'unet++': {
        'input_size': 512,
        'batch_size': 8,
        'model_type': 'custom'
    },
    'deeplabv3': {
        'input_size': 512,
        'batch_size': 16,
        'model_type': 'custom'
    },
    'deeplabv3+': {
        'input_size': 512,
        'batch_size': 16,
        'model_type': 'custom'
    },
    'segformer': {
        'input_size': 512,
        'batch_size': 8,
        'model_type': 'custom'
    },
    'sam3dpt': {
        'input_size': 1008,
        'batch_size': 1,
        'model_type': 'sam3'
    },
    'sam3ours': {
        'input_size': 1008,
        'batch_size': 1,
        'model_type': 'sam3'
    },
    'medsam3dpt': {
        'input_size': 1008,
        'batch_size': 1,
        'model_type': 'sam3'
    },
    'medsam3ours': {
        'input_size': 1008,
        'batch_size': 1,
        'model_type': 'sam3'
    },
    'dinov3vitdpt': {
        'input_size': 224,
        'batch_size': 16,
        'model_type': 'dino'
    },
    'dinov3vitours': {
        'input_size': 224,
        'batch_size': 16,
        'model_type': 'dino'
    },
    'maedpt': {
        'input_size': 224,
        'batch_size': 16,
        'model_type': 'mae'
    },
    'maeours': {
        'input_size': 224,
        'batch_size': 16,
        'model_type': 'mae'
    },
    'clipdpt': {
        'input_size': 336,
        'batch_size': 16,
        'model_type': 'clip'
    },
    'clipours': {
        'input_size': 336,
        'batch_size': 8,
        'model_type': 'clip'
    }
}

#-----------------------------------------------------------------------------#
    
# Patch transforms
transforms = {
    'base_custom': v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale = True)
    ]),
    'base_sam3': v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale = True),
        v2.Lambda(lambda x: x.repeat(3, 1, 1))
    ]),
    'base_dino': v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale = True),
        v2.Lambda(lambda x: x.repeat(3, 1, 1))
    ]),
    'base_mae': v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale = True),
        v2.Lambda(lambda x: x.repeat(3, 1, 1))
    ]),
    'base_clip': v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale = True),
        v2.Lambda(lambda x: x.repeat(3, 1, 1))
    ]),
    'aug_geom': v2.Compose([
        v2.RandomHorizontalFlip(p = 0.5),
        v2.RandomVerticalFlip(p = 0.5)
    ]),
    'aug_bright': v2.ColorJitter(brightness = 0.2, contrast = 0.2),
    'norm_sam3': v2.Normalize(
        mean = [0.5, 0.5, 0.5],
        std = [0.5, 0.5, 0.5]
    ),
    'norm_dino': v2.Normalize(
        mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225]
    ),
    'norm_mae': v2.Normalize(
        mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225]
    ),
    'norm_clip': v2.Normalize(
        mean = [0.48145466, 0.4578275, 0.40821073],
        std = [0.26862954, 0.26130258, 0.27577711]
    )
}
