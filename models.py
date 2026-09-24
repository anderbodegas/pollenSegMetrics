'''
This script contains all the models used in the study, including foundation-
based models and baseline models from SMP.
'''

#-----------------------------------------------------------------------------#

import sys
sys.path.append('/workspace/sam3')
sys.path.append('/workspace/MedSAM3')

from sam3.model_builder import build_sam3_image_model
from MedSAM3.lora_layers import (
    LoRAConfig,
    apply_lora_to_model,
    load_lora_weights
)

import torch
import segmentation_models_pytorch as smp
import timm
import yaml
import clip
    
#-----------------------------------------------------------------------------#

class ResidualConvUnit(torch.nn.Module):

    def __init__(self, channels: int):
        super().__init__()

        # Create layers
        self.layers = torch.nn.Sequential(
            torch.nn.ReLU(inplace = True),
            torch.nn.Conv2d(
                in_channels = channels,
                out_channels = channels,
                kernel_size = 3,
                stride = 1,
                padding = 1,
                bias = True
            ),
            torch.nn.ReLU(inplace = True),
            torch.nn.Conv2d(
                in_channels = channels,
                out_channels = channels,
                kernel_size = 3,
                stride = 1,
                padding = 1,
                bias = True
            )
        )

    def forward(self, x: torch.Tensor):
        return self.layers(x) + x
    
#-----------------------------------------------------------------------------#

class ConvUnit(torch.nn.Module):

    def __init__(self, in_channels: int, out_channels):
        super().__init__()

        # Create layers
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels = in_channels,
                out_channels = out_channels,
                kernel_size = 3,
                stride = 1,
                padding = 1,
                bias = False
            ),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace = True),
            torch.nn.Conv2d(
                in_channels = out_channels,
                out_channels = out_channels,
                kernel_size = 3,
                stride = 1,
                padding = 1,
                bias = False
            ),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace = True)
        )

    def forward(self, x: torch.Tensor):
        return self.layers(x)

#-----------------------------------------------------------------------------#

class FusionBlock(torch.nn.Module):
    def __init__(
            self,
            channels: int,
            skip: bool = True
        ):
        super().__init__()

        # Save variable
        self.skip = skip

        # Create residual conv units
        self.RCU_1 = ResidualConvUnit(channels)
        self.RCU_2 = ResidualConvUnit(channels)

        # Create out convolution
        self.out_conv = torch.nn.Conv2d(
            in_channels = channels,
            out_channels = channels,
            kernel_size = 1,
            stride = 1,
            padding = 0,
            bias = True,
            groups = 1
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor = None):
        if (self.skip) and (y is not None):
            x += self.RCU_1(y)
        x = self.RCU_2(x)
        x = torch.nn.functional.interpolate(
            input = x,
            scale_factor = 2,
            mode = 'bilinear',
            align_corners = True
        )
        x = self.out_conv(x)
        return x
    
#-----------------------------------------------------------------------------#

class ConcatBlock(torch.nn.Module):
    def __init__(
            self,
            channels: int,
            skip: bool = True
        ):
        super().__init__()

        # Save variable
        self.skip = skip

        # Create up and conv unit
        self.up = torch.nn.ConvTranspose2d(
            in_channels = channels,
            out_channels = channels // 2 if skip else channels,
            kernel_size = 2,
            stride = 2,
            padding = 0
        )
        self.cu = ConvUnit(
            in_channels = channels,
            out_channels = channels // 2
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor = None):
        x = self.up(x)
        if (self.skip) and (y is not None):
            x = torch.cat([x, y], dim = 1)
        x = self.cu(x)
        return x
    
#-----------------------------------------------------------------------------#

def create_reassemble_blocks_dpt(
    in_channels_list: list,
    inter_channels: int = 256
):

    # Initialize reassemble blocks
    reassemble_blocks = torch.nn.ModuleList()

    # Scale 0.5 reassemble block
    reassemble_blocks.append(
        torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels = in_channels_list[0],
                out_channels = inter_channels,
                kernel_size = 1,
                stride = 1,
                padding = 0
            ),
            torch.nn.Conv2d(
                in_channels = inter_channels,
                out_channels = inter_channels,
                kernel_size = 3,
                stride = 2,
                padding = 1
            )
        )
    )

    # Scale 1 reassemble block
    reassemble_blocks.append(
        torch.nn.Conv2d(
            in_channels = in_channels_list[1],
            out_channels = inter_channels,
            kernel_size = 1,
            stride = 1,
            padding = 0
        )
    )

    # Scales 2, 4 reassemble blocks
    for i, scale in zip([2, 3], [2, 4]):
        reassemble_blocks.append(
            torch.nn.Sequential(
                torch.nn.Conv2d(
                    in_channels = in_channels_list[i],
                    out_channels = inter_channels,
                    kernel_size = 1,
                    stride = 1,
                    padding = 0
                ),
                torch.nn.ConvTranspose2d(
                    in_channels = inter_channels,
                    out_channels = inter_channels,
                    kernel_size = scale,
                    stride = scale,
                    padding = 0,
                )
            )
        )

    return reassemble_blocks

#-----------------------------------------------------------------------------#

def create_reassemble_blocks_ours(
    in_channels_list: list,
    inter_channels: int = 512
):

    # Initialize reassemble blocks
    reassemble_blocks = torch.nn.ModuleList()

    # Scale 1 reassemble block
    reassemble_blocks.append(
        torch.nn.Conv2d(
            in_channels = in_channels_list[0],
            out_channels = inter_channels,
            kernel_size = 1,
            stride = 1,
            padding = 0
        )
    )

    # Scales 2, 4, 8 reassemble blocks
    for i, scale in zip([1, 2, 3], [2, 4, 8]):
        reassemble_blocks.append(
            torch.nn.Sequential(
                torch.nn.Conv2d(
                    in_channels = in_channels_list[i],
                    out_channels = inter_channels,
                    kernel_size = 1,
                    stride = 1,
                    padding = 0
                ),
                *[
                    torch.nn.Sequential(
                        torch.nn.ConvTranspose2d(
                            in_channels = inter_channels // (2 ** j),
                            out_channels = inter_channels // (2 ** (j + 1)),
                            kernel_size = 2,
                            stride = 2,
                            padding = 0
                        ),
                        ConvUnit(
                            in_channels = inter_channels // (2 ** (j + 1)),
                            out_channels = inter_channels // (2 ** (j + 1))
                        )
                    )
                    for j in range(i)
                ]
            )
        )

    return reassemble_blocks

#-----------------------------------------------------------------------------#

class DecoderDPT(torch.nn.Module):
    def __init__(
            self,
            in_channels_list: list,
            n_classes: int,
            inter_channels: int = 256
        ):
        super().__init__()

        # Create reassemble blocks
        self.reassemble_blocks = create_reassemble_blocks_dpt(
            in_channels_list = in_channels_list,
            inter_channels = inter_channels
        )

        # Create fusion blocks
        self.fusion_blocks = torch.nn.ModuleList()
        for i in range(4):
            self.fusion_blocks.append(
                FusionBlock(
                    channels = inter_channels,
                    skip = (i > 0)
                )
            )

        # Create head
        self.head = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels = inter_channels,
                out_channels = inter_channels,
                kernel_size = 3,
                padding = 1,
                bias = False
            ),
            torch.nn.BatchNorm2d(inter_channels),
            torch.nn.ReLU(inplace = True),
            torch.nn.Dropout(0.1, False),
            torch.nn.Conv2d(
                in_channels = inter_channels,
                out_channels = n_classes,
                kernel_size = 1
            )
        )

    def forward(self, features: list):
        features = features[::-1]
        x = self.reassemble_blocks[0](features[0])
        x = self.fusion_blocks[0](x, None)
        for i in range(1, 4):
            x = self.fusion_blocks[i](
                x,
                y = self.reassemble_blocks[i](features[i])
            )
        x = self.head(x)
        x = torch.nn.functional.interpolate(
            input = x,
            scale_factor = 2,
            mode = 'bilinear',
            align_corners = True
        )
        return x

#-----------------------------------------------------------------------------#

class DecoderOurs(torch.nn.Module):
    def __init__(
            self,
            in_channels_list: list,
            n_classes: int,
            inter_channels: int = 512
        ):
        super().__init__()

        # Create reassemble blocks
        self.reassemble_blocks = create_reassemble_blocks_ours(
            in_channels_list = in_channels_list,
            inter_channels = inter_channels
        )
        in_channels_list = [
            inter_channels // (2 ** i)
            for i in range(4)
        ]

        # Create concat blocks
        self.concat_blocks = torch.nn.ModuleList()
        for i in range(4):
            self.concat_blocks.append(
                ConcatBlock(
                    channels = in_channels_list[i],
                    skip = (i < 3)
                )
            )

        # Create head
        out_channels = in_channels_list[-1] // 2
        self.head = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels = out_channels,
                out_channels = out_channels,
                kernel_size = 3,
                padding = 1,
                bias = False
            ),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace = True),
            torch.nn.Dropout(0.1, False),
            torch.nn.Conv2d(
                in_channels = out_channels,
                out_channels = n_classes,
                kernel_size = 1
            )
        )

    def forward(self, features: list):
        features = features[::-1]
        if self.reassemble_blocks:
            for i in range(4):
                features[i] = self.reassemble_blocks[i](features[i])
        x = features[0]
        for i in range(3):
            x = self.concat_blocks[i](
                x,
                y = features[i + 1]
            )
        x = self.concat_blocks[-1](x, y = None)
        x = self.head(x)
        return x

#-----------------------------------------------------------------------------#

class SAM3DPT(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # SAM3 initialization
        sam = build_sam3_image_model(
            bpe_path = 'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
        )

        # Get encoder
        self.encoder = sam.backbone.vision_backbone.trunk
        self.encoder.return_interm_layers = True

        # Create DPT decoder
        self.decoder = DecoderDPT(
            in_channels_list = [1024] * 4,
            n_classes = n_classes,
            inter_channels = 256
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder(x)
        x = self.decoder(features)
        x = torch.nn.functional.interpolate(
            x,
            size = (1008, 1008),
            mode = 'bilinear',
            align_corners = False
        )
        return x

#-----------------------------------------------------------------------------#

class SAM3Ours(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # SAM3 initialization
        sam = build_sam3_image_model(
            bpe_path = 'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
        )

        # Get encoder
        self.encoder = sam.backbone.vision_backbone.trunk
        self.encoder.return_interm_layers = True

        # Create our decoder
        self.decoder = DecoderOurs(
            in_channels_list = [1024] * 4,
            n_classes = n_classes,
            inter_channels = 512
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder(x)
        x = self.decoder(features)
        x = torch.nn.functional.interpolate(
            x,
            size = (1008, 1008),
            mode = 'bilinear',
            align_corners = False
        )
        return x

#-----------------------------------------------------------------------------#

class MedSAM3DPT(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # SAM3 initialization
        sam = build_sam3_image_model(
            bpe_path = 'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
        )

        # Apply LoRA weights
        with open('checkpoints/encoders/full_lora_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        lora_cfg = config['lora']
        lora_config = LoRAConfig(
            rank = lora_cfg['rank'],
            alpha = lora_cfg['alpha'],
            dropout = 0.0,
            target_modules = lora_cfg['target_modules'],
            apply_to_vision_encoder = lora_cfg['apply_to_vision_encoder'],
            apply_to_text_encoder = lora_cfg['apply_to_text_encoder'],
            apply_to_geometry_encoder = lora_cfg['apply_to_geometry_encoder'],
            apply_to_detr_encoder = lora_cfg['apply_to_detr_encoder'],
            apply_to_detr_decoder = lora_cfg['apply_to_detr_decoder'],
            apply_to_mask_decoder = lora_cfg['apply_to_mask_decoder'],
        )
        sam = apply_lora_to_model(sam, lora_config)
        load_lora_weights(sam, 'checkpoints/encoders/best_lora_weights.pt')

        # Get encoder
        self.encoder = sam.backbone.vision_backbone.trunk
        self.encoder.return_interm_layers = True

        # Create DPT decoder
        self.decoder = DecoderDPT(
            in_channels_list = [1024] * 4,
            n_classes = n_classes,
            inter_channels = 256
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder(x)
        x = self.decoder(features)
        x = torch.nn.functional.interpolate(
            x,
            size = (1008, 1008),
            mode = 'bilinear',
            align_corners = False
        )
        return x

#-----------------------------------------------------------------------------#

class MedSAM3Ours(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # SAM3 initialization
        sam = build_sam3_image_model(
            bpe_path = 'sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
        )

        # Apply LoRA weights
        with open('checkpoints/encoders/full_lora_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        lora_cfg = config['lora']
        lora_config = LoRAConfig(
            rank = lora_cfg['rank'],
            alpha = lora_cfg['alpha'],
            dropout = 0.0,
            target_modules = lora_cfg['target_modules'],
            apply_to_vision_encoder = lora_cfg['apply_to_vision_encoder'],
            apply_to_text_encoder = lora_cfg['apply_to_text_encoder'],
            apply_to_geometry_encoder = lora_cfg['apply_to_geometry_encoder'],
            apply_to_detr_encoder = lora_cfg['apply_to_detr_encoder'],
            apply_to_detr_decoder = lora_cfg['apply_to_detr_decoder'],
            apply_to_mask_decoder = lora_cfg['apply_to_mask_decoder'],
        )
        sam = apply_lora_to_model(sam, lora_config)
        load_lora_weights(sam, 'checkpoints/encoders/best_lora_weights.pt')

        # Get encoder
        self.encoder = sam.backbone.vision_backbone.trunk
        self.encoder.return_interm_layers = True

        # Create DPT decoder
        self.decoder = DecoderOurs(
            in_channels_list = [1024] * 4,
            n_classes = n_classes
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder(x)
        x = self.decoder(features)
        x = torch.nn.functional.interpolate(
            x,
            size = (1008, 1008),
            mode = 'bilinear',
            align_corners = False
        )
        return x

#-----------------------------------------------------------------------------#

class Dinov3ViTDPT(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # Get encoder
        self.encoder = self.encoder = torch.hub.load(
            repo_or_dir = 'dinov3',
            model = 'dinov3_vith16plus',
            source = 'local',
            weights = 'checkpoints/encoders/' \
                'dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth'
        )
        self.attn_idx = [2, 5, 8, 11]

        # Create DPT decoder
        self.decoder = DecoderDPT(
            in_channels_list = [1280] * 4,
            n_classes = n_classes,
            inter_channels = 256
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder.get_intermediate_layers(
                x,
                n = self.attn_idx,
                reshape = True,
                return_class_token = False,
                norm = True,
            )
        x = self.decoder(list(features))
        return x

#-----------------------------------------------------------------------------#

class Dinov3ViTOurs(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # Get encoder
        self.encoder = self.encoder = torch.hub.load(
            repo_or_dir = 'dinov3',
            model = 'dinov3_vith16plus',
            source = 'local',
            weights = 'checkpoints/encoders/' \
                'dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth'
        )
        self.attn_idx = [2, 5, 8, 11]

        # Create our decoder
        self.decoder = DecoderOurs(
            in_channels_list = [1280] * 4,
            n_classes = n_classes
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder.get_intermediate_layers(
                x,
                n = self.attn_idx,
                reshape = True,
                return_class_token = False,
                norm = True,
            )
        x = self.decoder(list(features))
        return x

#-----------------------------------------------------------------------------#

class MAEDPT(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # Get MAE encoder
        self.encoder = timm.create_model(
            model_name = 'vit_large_patch16_224.mae',
            pretrained = True,
            features_only = True,
            out_indices = (5, 11, 17, 23)
        )

        # Create DPT decoder
        self.decoder = DecoderDPT(
            in_channels_list = [1024] * 4,
            n_classes = n_classes,
            inter_channels = 256
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder(x)
        x = self.decoder(features)
        return x

#-----------------------------------------------------------------------------#

class MAEOurs(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # Get MAE encoder
        self.encoder = timm.create_model(
            model_name = 'vit_large_patch16_224.mae',
            pretrained = True,
            features_only = True,
            out_indices = (5, 11, 17, 23)
        )

        # Create our decoder
        self.decoder = DecoderOurs(
            in_channels_list = [1024] * 4,
            n_classes = n_classes
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = self.encoder(x)
        x = self.decoder(features)
        return x

#-----------------------------------------------------------------------------#

def return_features_clip(encoder, x):
    x = encoder.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    x = x.permute(0, 2, 1)
    x = torch.cat(
        [
            encoder.class_embedding.to(x.dtype) + torch.zeros(
                x.shape[0],
                1,
                x.shape[-1],
                dtype = x.dtype,
                device = x.device
            ),
            x
        ],
        dim = 1
    )
    x = x + encoder.positional_embedding.to(x.dtype)
    x = encoder.ln_pre(x)

    B = x.shape[0]
    x = x.permute(1, 0, 2)
    features = []
    for i, resblock in enumerate(encoder.transformer.resblocks):
        x = resblock(x)
        if i in [5, 11, 17, 23]:
            features.append(x[1:].permute(1, 2, 0).reshape(B, -1, 24, 24))
    return features

#-----------------------------------------------------------------------------#
    
class CLIPDPT(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # Get CLIP encoder
        model, _ = clip.load('ViT-L/14@336px', device = 'cuda')
        self.encoder = model.visual.float()

        # Create DPT decoder
        self.decoder = DecoderDPT(
            in_channels_list = [1024] * 4,
            n_classes = n_classes,
            inter_channels = 256
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = return_features_clip(self.encoder, x)
        x = self.decoder(features)
        x = torch.nn.functional.interpolate(
            x,
            size = (336, 336),
            mode = 'bilinear',
            align_corners = False
        )
        return x
    
#-----------------------------------------------------------------------------#
    
class CLIPOurs(torch.nn.Module):
    def __init__(self, n_classes: int = 1):
        super().__init__()

        # Get CLIP encoder
        model, _ = clip.load('ViT-L/14@336px', device = 'cuda')
        self.encoder = model.visual.float()

        # Create DPT decoder
        self.decoder = DecoderOurs(
            in_channels_list = [1024] * 4,
            n_classes = n_classes
        )

    def train_only_decoder(self):
        self.decoder.train()
        self.encoder.eval()

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            features = return_features_clip(self.encoder, x)
        x = self.decoder(features)
        x = torch.nn.functional.interpolate(
            x,
            size = (336, 336),
            mode = 'bilinear',
            align_corners = False
        )
        return x

#-----------------------------------------------------------------------------#

def initialize_models(model_name: str):
    if model_name == 'unet':
        return smp.Unet(
            encoder_name = 'resnet34',
            encoder_depth = 5,
            encoder_weights = None,
            in_channels = 1,
            classes = 4
        )
    elif model_name == 'unet++':
        return smp.UnetPlusPlus(
            encoder_name = 'resnet34',
            encoder_depth = 5,
            encoder_weights = None,
            in_channels = 1,
            classes = 4
        )
    elif model_name == 'deeplabv3':
        return smp.DeepLabV3(
            encoder_name = 'resnet34',
            encoder_depth = 5,
            encoder_weights = None,
            in_channels = 1,
            classes = 4
        )
    elif model_name == 'deeplabv3+':
        return smp.DeepLabV3Plus(
            encoder_name = 'resnet34',
            encoder_depth = 5,
            encoder_weights = None,
            in_channels = 1,
            classes = 4
        )
    elif model_name == 'segformer':
        return smp.Segformer(
            encoder_name = 'mit_b2',
            encoder_depth = 5,
            encoder_weights = None,
            in_channels = 1,
            classes = 4
        )
    elif model_name == 'sam3dpt':
        return SAM3DPT(
            n_classes = 4
        )
    elif model_name == 'sam3ours':
        return SAM3Ours(
            n_classes = 4
        )
    elif model_name == 'medsam3dpt':
        return MedSAM3DPT(
            n_classes = 4
        )
    elif model_name == 'medsam3ours':
        return MedSAM3Ours(
            n_classes = 4
        )
    elif model_name == 'dinov3vitdpt':
        return Dinov3ViTDPT(
            n_classes = 4
        )
    elif model_name == 'dinov3vitours':
        return Dinov3ViTOurs(
            n_classes = 4
        )
    elif model_name == 'maedpt':
        return MAEDPT(
            n_classes = 4
        )
    elif model_name == 'maeours':
        return MAEOurs(
            n_classes = 4
        )
    elif model_name == 'clipdpt':
        return CLIPDPT(
            n_classes = 4
        )
    elif model_name == 'clipours':
        return CLIPOurs(
            n_classes = 4
        )