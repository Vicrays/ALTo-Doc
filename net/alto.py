import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from net.modules.base_model import BaseModel
from net.modules.blocks_multi_length import TiTokEncoder,TiTokDecoder
from net.quantizer import VectorQuantizer
from net.modules.maskgit_vqgan import Encoder as Pixel_Eecoder
from net.modules.maskgit_vqgan import Decoder as Pixel_Decoder
from net.modules.maskgit_vqgan import VectorQuantizer as Pixel_Quantizer
import json
from omegaconf import OmegaConf
from pathlib import Path
from net.modules.segment_anything.build_sam import sam_model_registry
# from net.modules.swin_transformer import SwinConditionEncoder


import numpy as np
import os
# from diffusers import AutoencoderKL
import random
class ALTo(BaseModel):
    def __init__(self, config):
        super().__init__()
        if isinstance(config, dict):
            config = OmegaConf.create(config)
        self.config = config
        self.select_vae_info_inject = False
        self.condition_encoder = None
        self.swin = None
        self.use_expert_condition = config.model.get("use_expert_condition", True)
        ### encoder
        self.encoder = TiTokEncoder(config)
        self.num_latent_tokens = config.model.vq_model.num_latent_tokens
        scale = self.encoder.width ** -0.5
        self.latent_tokens = nn.Parameter(scale * torch.randn(self.num_latent_tokens, self.encoder.width))
        
        ### quantizer
        self.quantize = VectorQuantizer(
            codebook_size=config.model.vq_model.codebook_size,
            token_size=config.model.vq_model.token_size,
            commitment_cost=config.model.vq_model.commitment_cost,
            use_l2_norm=config.model.vq_model.use_l2_norm,)
        
        ### vae
        # vae="/mnt/wlf/models/mar-vae-kl16"
        # self.vae = AutoencoderKL.from_pretrained(vae)
        # self.scaling_factor = self.vae.config.scaling_factor

        ###  decoder
        self.decoder = TiTokDecoder(config)
        self.pixel_decoder = Pixel_Decoder(OmegaConf.create(
            {"channel_mult": [1, 1, 2, 2, 4],
            "num_resolutions": 5,
            "dropout": 0.0,
            "hidden_channels": 128,
            "num_channels": 3,
            "num_res_blocks": 2,
            "resolution": 256,
            "z_channels": 1024}))
        if config.model.use_vae and self.use_expert_condition:
            # ## sam decoder
            # # real_sam_checkpoint = config.experiment.sam_checkpoint if os.path.exists(config.experiment.sam_checkpoint) else None
            # # if 'sam_vit_h' in config.experiment.sam_checkpoint:
            # #     self.sam = sam_model_registry['vit_h'](checkpoint=real_sam_checkpoint)
            # # elif 'sam_vit_b' in config.experiment.sam_checkpoint:
            # #     self.sam = sam_model_registry['vit_b'](checkpoint=real_sam_checkpoint)
            # # elif 'sam_vit_l' in config.experiment.sam_checkpoint:
            # #     self.sam = sam_model_registry['vit_l'](checkpoint=real_sam_checkpoint)
            # # else:
            # #     raise ValueError(f"Unsupported SAM checkpoint: {config.experiment.sam_checkpoint}")
            # real_checkpoint = config.experiment.get('swin_checkpoint', config.experiment.sam_checkpoint)
            # if os.path.exists(real_checkpoint):
            #     # 实例化我们定义的 Swin 类
            #     # target_channels=256 对应 TiTokDecoder 的 vae_in_channels
            #     self.swin = SwinConditionEncoder(
            #         checkpoint_path=real_checkpoint,
            #         target_channels=256, 
            #         use_layer_idx='fusion'  # 使用第3层 (Stride 16)，保留更多细节
            #     )
            # else:
            #     # print(f"Warning: Swin checkpoint not found at {real_checkpoint}")
            #     # self.swin = None
            #     print(f"Warning: Swin checkpoint not found at {real_checkpoint}")
            #     self.swin = None
            condition_type = config.model.vq_model.get("condition_type", "swin")
            use_segformer_condition = config.model.vq_model.get("use_segformer_condition", False)
            use_swin_condition = config.model.vq_model.get("use_swin_condition", False)
            use_ffdn_condition = config.model.vq_model.get("use_ffdn_condition", False)

            if use_ffdn_condition or condition_type == "ffdn":
                from net.modules.ffdn_condition import FFDNConditionEncoder

                ffdn_config = config.experiment.get("ffdn_config", "")
                ffdn_checkpoint = config.experiment.get("ffdn_checkpoint", "")

                if not ffdn_config or not os.path.exists(ffdn_config):
                    raise FileNotFoundError(f"FFDN config not found: {ffdn_config}")

                if ffdn_checkpoint and not os.path.exists(ffdn_checkpoint):
                    raise FileNotFoundError(f"FFDN checkpoint not found: {ffdn_checkpoint}")

                self.condition_encoder = FFDNConditionEncoder(
                    config_path=ffdn_config,
                    checkpoint_path=ffdn_checkpoint if ffdn_checkpoint else None,
                    target_channels=256,
                    use_layer_idx="fusion",
                    run_in_fp32=True,
                    jpeg_quality=config.experiment.get("ffdn_jpeg_quality", 75),
                    jpeg_quality_min=config.experiment.get("ffdn_jpeg_quality_min", None),
                    jpeg_quality_max=config.experiment.get("ffdn_jpeg_quality_max", None),
                    random_quality_train=config.experiment.get("ffdn_random_quality_train", True),
                    resize_to=config.experiment.get("ffdn_resize_to", 512),
                    mimic_mmseg_bgr=config.experiment.get("ffdn_mimic_mmseg_bgr", True),
                )
                self.swin = None
                print(f"FFDN condition encoder loaded: {ffdn_checkpoint}")

            elif use_segformer_condition or condition_type == "segformer":
                from net.modules.segformer_condition import SegFormerConditionEncoder

                segformer_config = config.experiment.get("segformer_config", "")
                segformer_checkpoint = config.experiment.get("segformer_checkpoint", "")

                if not segformer_config or not os.path.exists(segformer_config):
                    raise FileNotFoundError(f"SegFormer config not found: {segformer_config}")

                if segformer_checkpoint and not os.path.exists(segformer_checkpoint):
                    raise FileNotFoundError(f"SegFormer checkpoint not found: {segformer_checkpoint}")

                self.condition_encoder = SegFormerConditionEncoder(
                    config_path=segformer_config,
                    checkpoint_path=segformer_checkpoint if segformer_checkpoint else None,
                    target_channels=256,
                    use_layer_idx="fusion",
                    run_in_fp32=True,
                    auto_normalize=True,
                )

                # SegFormer 路线不要再注册到 self.swin，否则 state_dict 可能出现重复/误导性 key。
                self.swin = None
                print(f"✅ SegFormer condition encoder loaded: {segformer_checkpoint}")

            elif use_swin_condition or condition_type == "swin":
                from net.modules.swin_transformer import SwinConditionEncoder

                real_checkpoint = config.experiment.get("swin_checkpoint", config.experiment.get("sam_checkpoint", ""))
                if os.path.exists(real_checkpoint):
                    self.condition_encoder = SwinConditionEncoder(
                        checkpoint_path=real_checkpoint,
                        target_channels=256,
                        use_layer_idx="fusion",
                    )

                    # 旧 Swin 路线保留 self.swin 作为兼容别名。
                    self.swin = self.condition_encoder
                    print(f"✅ Swin condition encoder loaded: {real_checkpoint}")
                else:
                    print(f"Warning: Swin checkpoint not found at {real_checkpoint}")
                    self.condition_encoder = None
                    self.swin = None

            elif condition_type == "sam":
                print("SAM condition path requested; SAM is attached externally when needed.")
                self.condition_encoder = None
                self.swin = None

            else:
                print(f"Warning: no condition encoder enabled. condition_type={condition_type}")
                self.condition_encoder = None
                self.swin = None
        else:
            # 如果不使用 VAE/SAM，直接设为 None，保留属性占位
            # self.sam = None
            self.swin = None
        
        # 增加 self.swin is not None 的判断
        # if getattr(self, 'swin', None) is not None and not self.config.model.get('finetune_swin', True):
        #     for param in self.swin.parameters():
        #         param.requires_grad = False 
        #     print("🔒 Swin Encoder (including Adapter) is completely frozen for Stage 1.5.")
        if getattr(self, "condition_encoder", None) is not None:
            condition_type = self.config.model.vq_model.get("condition_type", "swin")
            use_segformer_condition = self.config.model.vq_model.get("use_segformer_condition", False)
            use_ffdn_condition = self.config.model.vq_model.get("use_ffdn_condition", False)

            if condition_type == "ffdn" or use_ffdn_condition:
                finetune_backbone = self.config.model.get("finetune_ffdn_backbone", False)
                finetune_adapter = self.config.model.get("finetune_ffdn_adapter", True)

                if hasattr(self.condition_encoder, "backbone"):
                    for param in self.condition_encoder.backbone.parameters():
                        param.requires_grad = finetune_backbone
                    if not finetune_backbone:
                        self.condition_encoder.backbone.eval()

                if hasattr(self.condition_encoder, "adapter"):
                    for param in self.condition_encoder.adapter.parameters():
                        param.requires_grad = finetune_adapter

                print(
                    f"FFDN Condition Encoder: "
                    f"backbone_train={finetune_backbone}, adapter_train={finetune_adapter}"
                )

            elif condition_type == "segformer" or use_segformer_condition:
                finetune_backbone = self.config.model.get("finetune_segformer_backbone", False)
                finetune_adapter = self.config.model.get("finetune_segformer_adapter", True)

                if hasattr(self.condition_encoder, "backbone"):
                    for param in self.condition_encoder.backbone.parameters():
                        param.requires_grad = finetune_backbone
                    if not finetune_backbone:
                        self.condition_encoder.backbone.eval()

                if hasattr(self.condition_encoder, "adapter"):
                    for param in self.condition_encoder.adapter.parameters():
                        param.requires_grad = finetune_adapter

                # up_x4 通常没有参数，但保留兼容
                if hasattr(self.condition_encoder, "up_x4"):
                    for param in self.condition_encoder.up_x4.parameters():
                        param.requires_grad = finetune_adapter

                print(
                    f"🧩 SegFormer Condition Encoder: "
                    f"backbone_train={finetune_backbone}, adapter_train={finetune_adapter}"
                )

            else:
                finetune_swin = self.config.model.get("finetune_swin", True)

                # Swin 路线：通常 backbone 冻结，adapter 可训练
                if hasattr(self.condition_encoder, "swin_backbone"):
                    for param in self.condition_encoder.swin_backbone.parameters():
                        param.requires_grad = False

                if hasattr(self.condition_encoder, "adapter"):
                    for param in self.condition_encoder.adapter.parameters():
                        param.requires_grad = finetune_swin

                if hasattr(self.condition_encoder, "up_x4"):
                    for param in self.condition_encoder.up_x4.parameters():
                        param.requires_grad = finetune_swin

                print(f"🧩 Swin Condition Encoder: backbone_train=False, adapter_train={finetune_swin}")
        # del self.sam.prompt_encoder
        # del self.sam.mask_decoder
        # self.sam.mask_decoder.train()
        # self.sam.prompt_encoder.train()
        # self.sam.requires_grad_(False)

    def _save_pretrained(self, save_directory: Path) -> None:
        """Save weights and config to a local directory."""
        # Assume 'self.config' is your DictConfig object
        # Convert to a regular dictionary
        dict_config = OmegaConf.to_container(self.config)
        # Save as JSON
        file_path = Path(save_directory) / "config.json"
        with open(file_path, 'w') as json_file:
            json.dump(dict_config, json_file, indent=4)
        super()._save_pretrained(save_directory)

    def _init_weights(self, module):
        """ Initialize the weights.
            :param:
                module -> torch.nn.Module: module to initialize
        """
        if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d) or isinstance(module, nn.Conv2d):
            module.weight.data = nn.init.trunc_normal_(module.weight.data, mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data = nn.init.trunc_normal_(module.weight.data, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    # def encode(self, x):
    def encode(self, x, heatmap=None):
        z, length_probs, length_loss, lengths_to_keep = self.encoder(
            pixel_values=x, latent_tokens=self.latent_tokens,
            # 新增的heatmap参数
            heatmap=heatmap
            )
        z_quantized, result_dict = self.quantize(z)
        z_quantized = z_quantized * length_probs.unsqueeze(1).unsqueeze(1) # N,D,1,L * N,1,1,L -> N,D,1,L
        result_dict.update({"length_loss":length_loss, "lengths_to_keep":lengths_to_keep})
        # === [探针 2：VQGAN 编码出口] ===
        # if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        #     # result_dict 中通常包含 'length_indices' 或 'min_encoding_indices'
        #     # 依据你的 quantizer.py 里的返回键值为准，通常是 'min_encoding_indices'
        #     if 'min_encoding_indices' in result_dict:
        #         indices = result_dict['min_encoding_indices'][0].view(-1).cpu().tolist()
        #         print(f"\n[探针 2] Tensor->Tokens: 真实掩码被编码为: {indices[:15]}...")
        #         if len(set(indices)) <= 2:
        #             print("    🚨 警告：编码出的 Token 高度重复，掩码特征已被抹平！")
        # ============================
        return z_quantized, result_dict
    
    def decode_tokens(self, tokens, image_src=None):
        if self.quantize_mode == "vq":
            tokens = tokens.squeeze(1)
            batch, seq_len = tokens.shape # B x N
            z_quantized = self.quantize.get_codebook_entry(
                tokens.reshape(-1)).reshape(batch, 1, seq_len, -1)
            z_quantized = rearrange(z_quantized, 'b h w c -> b c h w').contiguous()
        elif self.quantize_mode == "vae":
            z_quantized = tokens
        decoded = self.decode(z_quantized, image_src=image_src)[0]
        return decoded
    
    def decode_token_only(self, z_quantized, image_src=None):
        decoded, lengths_to_keep = self.decoder(z_quantized, 
                                                pixel_decoder=self.pixel_decoder,
                                                image_src=image_src, 
                                                random_length=False)

        # decoded_image = decoded.mean(1, keepdim=True)#.repeat(1, 3, 1, 1)  #sigmoid(x)

        masks_logits = (decoded.mean(1, keepdim=True) * 2 - 1) * 6
        decoded_image = masks_logits.sigmoid()

        # extra_result_dict["masks_logits"] = decoded_image
        # decoded_image = decoded
        extra_result_dict = {
            "masks_logits":masks_logits,
            "masks_token_only":decoded_image,
            "lengths_to_keep": lengths_to_keep,
            'decode_logits':decoded[-1][:,:2,:,:] if isinstance(decoded, list) else decoded[:,:2,:,:]}
        return decoded_image, extra_result_dict
    def load_ckpt(self, ckpt_path, verbose=True):
        if verbose:
            print(f"Loading checkpoint from {ckpt_path}")
        self.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=False)
        if verbose:
            print(f"Checkpoint loaded successfully")
    
    def decode_token_by_vae(self, z_quantized, image_src, lengths_to_keep=None):
        # image_src = F.interpolate(image_src, (256, 256), mode='bilinear', align_corners=False)
        # image_embedding = self.vae_encode(image_src)  #torch.Size([b, 16, 64, 64])
        # ================= [修改开始] Step 2: 增加 SAM 前向保护 =================
        image_embedding = None # 默认为 None
        
        # 只有在 use_vae=True 且 self.sam 真的加载了的情况下，才计算
        # if self.config.model.use_vae and self.sam is not None:
        #     image_src = image_src*255   #b,3,1024,1024
        #     image_src = self.sam.preprocess(image_src)  
        #     image_embedding = self.sam.image_encoder(image_src)
        condition_encoder = getattr(self, "condition_encoder", None)
        if condition_encoder is None:
            condition_encoder = getattr(self, "swin", None)  # 兼容旧 Swin 路线

        if self.config.model.use_vae and self.use_expert_condition and condition_encoder is not None:
            cond_dtype = next(condition_encoder.parameters()).dtype
            image_src_aligned = image_src.to(cond_dtype)

            condition_type = self.config.model.vq_model.get("condition_type", "swin")
            use_segformer_condition = self.config.model.vq_model.get("use_segformer_condition", False)
            use_ffdn_condition = self.config.model.vq_model.get("use_ffdn_condition", False)

            if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                if not hasattr(self, "_probe_condition_input_printed"):
                    if condition_type == "ffdn" or use_ffdn_condition:
                        name = "FFDN"
                    elif condition_type == "segformer" or use_segformer_condition:
                        name = "SegFormer"
                    else:
                        name = "Swin"
                    print("\n" + "🔥" * 25)
                    print(f"🚀 [Stage 1 物理验证] {name} 条件输入监控:")
                    print(f"    👉 [掩码隐变量] z_quantized: {z_quantized.shape} (源自 Mask)")
                    print(f"    👉 [条件原图] image_src_aligned: {image_src_aligned.shape} (通常应为 [B, 3, 512, 512])")
                    print("🔥" * 25 + "\n")
                    self._probe_condition_input_printed = True

            image_embedding = condition_encoder(image_src_aligned)
        # ================= [修改结束] =================
        # print("image_embedding.shape",image_embedding.shape)    
        decoded, lengths_to_keep = self.decoder(z_quantized,    # torch.Size([b, 12, 1, 32])
                                                pixel_decoder=self.pixel_decoder,
                                                image_embedding=image_embedding,    #torch.Size([b, 16, 64, 64])
                                                random_length=self.config.model.use_random_length,
                                                test_length=self.config.model.test_length,
                                                tune_decoder=self.config.model.vq_model.finetune_decoder,
                                                use_vae=self.config.model.use_vae,
                                                lengths_to_keep=lengths_to_keep,
                                                select_vae_info_inject=self.select_vae_info_inject)

        masks_logits = (decoded.mean(1, keepdim=True) * 2 - 1) * 6
        decoded_image = masks_logits.sigmoid()

        # decoded_image = decoded
        extra_result_dict = {
            "masks_logits":masks_logits,
            "masks_token_only":decoded_image,
            "lengths_to_keep": lengths_to_keep,
            'decode_logits':decoded[-1][:,:2,:,:] if isinstance(decoded, list) else decoded[:,:2,:,:]}
        return decoded_image, extra_result_dict
    
    def random_morphology_augment(self, mask, p=0.5):
        """Random morphological augmentation (dilation or erosion) for each image independently
        Args:
            mask (torch.Tensor): Input mask tensor (B, 1, H, W)
            p (float): Probability of applying augmentation
        Returns:
            torch.Tensor: Augmented mask
        """
        batch_size = mask.shape[0]
        output = []
        
        for i in range(batch_size):
            single_mask = mask[i:i+1]  # Keep batch dimension
            if torch.rand(1).item() < p:
                # Random kernel size between 3 and 7
                kernel_size = torch.randint(3, 7, (1,)).item()
                if kernel_size % 2 == 0:
                    kernel_size += 1  # Ensure odd kernel size
                
                # Create kernel
                kernel = torch.ones((1, 1, kernel_size, kernel_size), device=mask.device, dtype=mask.dtype)
                
                # Randomly choose between dilation and erosion for each image
                if torch.rand(1).item() < 0.5:
                    # Dilation
                    aug_mask = torch.clamp(F.conv2d(
                        single_mask,
                        kernel,
                        padding=kernel_size//2,
                        groups=1
                    ) > 0, 0, 1).float()
                else:
                    # Erosion
                    aug_mask = torch.clamp(F.conv2d(
                        single_mask,
                        kernel,
                        padding=kernel_size//2,
                        groups=1
                    ) >= kernel_size*kernel_size, 0, 1).float()
                if aug_mask.sum() > 10:
                    output.append(aug_mask)
                else:
                    output.append(single_mask)
            else:
                output.append(single_mask)
        
        return torch.cat(output, dim=0)

    def calculate_mask_properties(self, mask_prompt, image_src=None):
        """Calculate mask centroids and determine foreground/background for each mask in the batch.
        
        Args:
            mask_prompt (torch.Tensor): Binary masks of shape (B, 1, H, W)
            image_src (torch.Tensor, optional): Source image of shape (B, C, H, W)
            
        Returns:
            tuple: (centroids, is_foreground)
                - centroids: Tensor of shape (B, 2) containing (x, y) coordinates
                - is_foreground: Tensor of shape (B,) containing boolean values
        """
        batch_size = mask_prompt.shape[0]
        device = mask_prompt.device
        
        # Initialize coordinate grids
        y_coords = torch.arange(mask_prompt.shape[2], device=device).float()
        x_coords = torch.arange(mask_prompt.shape[3], device=device).float()
        y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        centroids = []
        is_foreground = []
        
        for b in range(batch_size):
            mask = mask_prompt[b, 0]
            mask_sum = mask.sum()
            
            if mask_sum > 0:
                # Calculate centroid coordinates
                centroid_y = (y_grid * mask).sum() / mask_sum
                centroid_x = (x_grid * mask).sum() / mask_sum
                
                # Method 1: Check if mask touches image boundary
                touches_boundary = (
                    mask[0].any() or  # top
                    mask[-1].any() or  # bottom
                    mask[:, 0].any() or  # left
                    mask[:, -1].any()  # right
                )
                
                # Method 2: Calculate mask compactness
                # More compact usually means foreground object
                perimeter = self._calculate_perimeter(mask)
                compactness = 4 * np.pi * mask_sum / (perimeter ** 2) if perimeter > 0 else 0

                is_bg =  touches_boundary and compactness < 0.1
                is_fg = not is_bg               
            else:
                # Default to image center if mask is empty
                centroid_y = torch.tensor(mask.shape[0]*0.5,device=device)
                centroid_x = torch.tensor(mask.shape[1]*0.5,device=device)
                is_fg = True
                
            centroids.append(torch.stack([centroid_x, centroid_y]))
            is_foreground.append(is_fg)
        
        centroids = torch.stack(centroids)
        is_foreground = torch.tensor(is_foreground, device=device)
        
        return centroids*4, is_foreground

    def _calculate_perimeter(self, mask):
        """Calculate the perimeter of a binary mask."""
        # Use morphological operations to find boundary
        kernel = torch.ones(3, 3, device=mask.device)
        dilated = torch.nn.functional.conv2d(
            mask.unsqueeze(0).unsqueeze(0), 
            kernel.unsqueeze(0).unsqueeze(0),
            padding=1
        ).squeeze() > 0
        perimeter = (dilated != mask).sum().float()
        return perimeter

    def _check_contrast_with_surroundings(self, image, mask, kernel_size=3):
        """Check if mask region has higher contrast with its surroundings."""
        # Dilate mask to get surrounding region
        kernel = torch.ones(kernel_size, kernel_size, device=mask.device)
        dilated = torch.nn.functional.conv2d(
            mask.unsqueeze(0).unsqueeze(0),
            kernel.unsqueeze(0).unsqueeze(0),
            padding=kernel_size//2
        ).squeeze() > 0
        
        surrounding = dilated & (~mask)
        
        # Calculate mean intensity inside and outside mask
        if image.dim() == 3:  # RGB image
            image_gray = image.mean(dim=0)  # Convert to grayscale
        else:
            image_gray = image
        
        mask_mean = (image_gray * mask).sum() / (mask.sum() + 1e-6)
        surr_mean = (image_gray * surrounding).sum() / (surrounding.sum() + 1e-6)
        
        # Higher contrast usually indicates foreground object
        return torch.abs(mask_mean - surr_mean) > 0.1

        
    def decode_sam(self, z_quantized, image_src=None):
        assert image_src is not None, "image_src is required for SAM decoder"
        mask_prompt, extra_result_dict = self.decode_token_only(z_quantized)
        mask_prompt = (mask_prompt.clamp(0,1).mean(1, keepdim=True)>0.5).float()
        
        # Apply random morphological augmentation
        # mask_prompt = self.random_morphology_augment(mask_prompt,p=0.8)
        # Get mask centroids and foreground/background information
        centroids, is_foreground = self.calculate_mask_properties(mask_prompt, image_src=None)
        
        mask_prompt_logits = (mask_prompt*2-1)*6
        
        input_image = self.sam.preprocess(image_src)
        self.features = self.sam.image_encoder(input_image)
        
        # Prepare point prompts with labels
        point_coords = centroids.unsqueeze(1)  # Shape: (B, 1, 2)
        point_labels = is_foreground.long().unsqueeze(1)  # Shape: (B, 1)
        
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(    
            points=(point_coords,point_labels),
            boxes=None,
            masks=mask_prompt_logits,
        )
        
        low_res_masks, iou_predictions = self.sam.mask_decoder(
            image_embeddings=self.features, #1，256，64，64
            image_pe=self.sam.prompt_encoder.get_dense_pe(), 
            sparse_prompt_embeddings=sparse_embeddings, #1，0，256
            dense_prompt_embeddings=dense_embeddings, #1，256，64，64
            multimask_output=False,
        )

        decoded_image = low_res_masks.sigmoid()
        decoded_image = decoded_image.repeat(1, 3, 1, 1)
        if decoded_image.shape[2:] != (256, 256):
            decoded_image = F.interpolate(decoded_image, (256, 256), mode='bilinear', align_corners=False)
        
        extra_result_dict["masks_logits"] = low_res_masks
        extra_result_dict["masks"] = decoded_image
        extra_result_dict["iou"] = iou_predictions
        return decoded_image, extra_result_dict
    
    @torch.no_grad()
    def vae_encode(self, x):
        x = x * 2 - 1
        x = self.vae.encode(x)
        if hasattr(x, 'latent_dist'):
            x = x.latent_dist
        return x.sample().mul_(self.scaling_factor)

    @torch.no_grad()
    def vae_decode(self, z):# z:torch.Size([1, 16, 16, 16])
        z = self.vae.decode(z / self.scaling_factor)# process z:torch.Size([1, 3, 256, 256])
        if hasattr(z, 'sample'):
            z = z.sample
        return (z + 1) / 2 
    
    def forward(self, x, image_src=None, heatmap=None):
        # if random.random() < 0.5:
        #     self.select_vae_info_inject = False
        # else:
        #     self.select_vae_info_inject = True
        
        # if self.select_vae_info_inject:
        if self.config.model.use_random_morphology_augment:
            x = self.random_morphology_augment(x.mean(1, keepdim=True),p=0.7)
            x = x.repeat(1, 3, 1, 1)
        use_heat_guidance = self.config.model.get("use_heat_guidance", True)
        if not use_heat_guidance:
            input_heatmap = None
        elif heatmap is None:
            if x.shape[1] > 1:
                input_heatmap = x.mean(dim=1, keepdim=True)
            else:
                input_heatmap = x
        else:
            input_heatmap = heatmap
        
        # z_quantized, encode_extra_result = self.encode(x)
        z_quantized, encode_extra_result = self.encode(x, heatmap=input_heatmap)
        # print("z_quantized.shape",z_quantized.shape)
        decoded_image, extra_result_dict = self.decode_token_by_vae(z_quantized, image_src, lengths_to_keep=encode_extra_result.get("lengths_to_keep", None))
        # decoded_image, extra_result_dict = self.decode_token_only(z_quantized)
        encode_extra_result.update(extra_result_dict)
        encode_extra_result.update({"random_morphology_augment":x})
        # decoded_image, decode_extra_result = self.decode(z_quantized, image_src=image_src)
        # encode_extra_result.update(decode_extra_result)
        return decoded_image, encode_extra_result
