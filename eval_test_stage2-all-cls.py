#!/usr/bin/env python3
import os
import sys
import json
import torch
import argparse
import logging
import traceback
import numpy as np
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import warnings
import random
import types
import datetime

warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")

current_path = os.path.abspath(os.path.dirname(__file__))
if os.path.basename(current_path) == 'eval':
    root_path = os.path.dirname(current_path)
else:
    root_path = current_path
if root_path not in sys.path:
    sys.path.insert(0, root_path)

try:
    from internvl.model.internvl_chat.configuration_internvl_chat import InternVLChatConfig
    from internvl.model.internvl_chat.modeling_altollm import ALToLLM
    from internvl.train.constants import IMAGENET_MEAN, IMAGENET_STD
    from internvl.train.dataset import alto_dynamic_preprocess

except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

DEFAULT_PROMPTS = [
    "Segment the tampered regions in the image and provide their mask by adaptive length.",
    "Locate tampered regions and return the corresponding mask tokens by adaptive length.",
    "Identify and segment the manipulated areas; output the binary mask by adaptive length."
]
TFR_PROMPT = (
    "Determine whether this document image is real, entirely generated, or tampered. "
    "If it is tampered, describe the tampered text and return the corresponding "
    "tampered-region mask by adaptive length."
)

def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    logger = logging.getLogger("ALToEval")
    logger.setLevel(logging.INFO)
    logger.handlers = [] 
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=8, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def _expand_token(token, batch_size: int):
    return token.unsqueeze(0).expand(batch_size, -1, -1)

def monkey_patch_decoder(model):
    """移除 permute 操作并适配 lengths_to_keep 的截断逻辑"""
    decoder = model.decoder
    
    def patched_forward(self, z_quantized, pixel_decoder=None, **kwargs):
        test_length = kwargs.get("test_length", 32)
        image_embedding = kwargs.get("image_embedding", None) 
        use_vae = kwargs.get("use_vae", True)
        lengths_to_keep = kwargs.get("lengths_to_keep", None)
        
        N, C, H, W = z_quantized.shape
        x = z_quantized.reshape(N, C*H, W).permute(0, 2, 1) # NLD
        x = self.decoder_embed(x)
        
        image_tokens = None 
        
        if image_embedding is not None:
            image_embedding = self.spatial_mapper(image_embedding).flatten(2)
            image_embedding = image_embedding.permute(0, 2, 1)
            image_tokens = self.vae_project(image_embedding)

            if lengths_to_keep is None:
                lengths_to_keep = torch.tensor([test_length]*N, device=x.device)

        if x.shape[1] < self.num_latent_tokens:
            x = torch.cat([x, torch.zeros(N, self.num_latent_tokens-x.shape[1], self.width, device=x.device)], dim=1)
        
        mask_tokens = self.mask_token.repeat(N, self.grid_size**2, 1).to(x.dtype)
        
        if image_tokens is not None:
            if use_vae:
                mask_tokens = mask_tokens + image_tokens
            else:
                mask_tokens = mask_tokens + image_tokens*0
            
        mask_tokens = torch.cat([_expand_token(self.class_embedding, N).to(mask_tokens.dtype), mask_tokens], dim=1)
        mask_tokens = mask_tokens + self.positional_embedding.to(mask_tokens.dtype)
        x = x + self.latent_token_positional_embedding[:self.num_latent_tokens]
        x = torch.cat([mask_tokens, x], dim=1)
        
        x = self.ln_pre(x)
        
        for i in range(self.num_layers):
            x = self.transformer[i](x)
            
        x = x[:, 1:1+self.grid_size**2]
        x = self.ln_post(x)
        
        x = x.permute(0, 2, 1).reshape(N, self.width, self.grid_size, self.grid_size)
        x = self.ffn(x.contiguous())
        x = self.conv_out(x)

        if pixel_decoder is not None:
            x = pixel_decoder(x)
        return x, lengths_to_keep

    model.decoder.forward = types.MethodType(patched_forward, model.decoder)
    return model


class ALToPredictor:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.device = 'cuda'
        
        self.debug_txt = os.path.join(args.output_dir, "debug_responses.txt")
        self.vis_dir = os.path.join(args.output_dir, "debug_vis_inputs")
        os.makedirs(self.vis_dir, exist_ok=True)
        with open(self.debug_txt, "w", encoding="utf-8") as f: 
            f.write("=== RAW LLM LOG ===\n")

        self._init_models()
        self.transform = self._build_transform()
        
    def _force_mask_decoder_condition_fp32(self):
        if not hasattr(self.model, "mask_decoder"):
            return None

        condition_encoder = getattr(self.model.mask_decoder, "condition_encoder", None)
        if condition_encoder is None:
            condition_encoder = getattr(self.model.mask_decoder, "swin", None)

        if condition_encoder is None:
            return None

        try:
            condition_encoder.to(device=self.device, dtype=torch.float32)
        except Exception:
            for p in condition_encoder.parameters():
                p.data = p.data.float()
            for b in condition_encoder.buffers():
                if torch.is_floating_point(b):
                    b.data = b.data.float()

        if hasattr(condition_encoder, "_force_backbone_fp32"):
            condition_encoder._force_backbone_fp32()

        if hasattr(condition_encoder, "backbone"):
            condition_encoder.backbone.float()
            condition_encoder.backbone.eval()

        if hasattr(condition_encoder, "adapter"):
            condition_encoder.adapter.float()
            condition_encoder.adapter.eval()

        condition_encoder.eval()

        if not getattr(self, "_condition_fp32_printed", False):
            try:
                first_param = next(condition_encoder.parameters())
                self.logger.info(
                    f"🛡️ MaskDecoder condition encoder FP32 guard: "
                    f"type={type(condition_encoder)}, dtype={first_param.dtype}, device={first_param.device}"
                )
            except Exception:
                pass
            self._condition_fp32_printed = True

        return condition_encoder
    def _init_models(self):
        self.logger.info(f"Loading Tokenizer from: {self.args.checkpoint}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.checkpoint, trust_remote_code=True, use_fast=False)
        
        self.original_decode = self.tokenizer.decode
        def patched_decode(*args, **kwargs):
            kwargs['skip_special_tokens'] = False
            return self.original_decode(*args, **kwargs)
        self.tokenizer.decode = patched_decode

        self.logger.info(f"Loading Config (Local Class)...")
        config = InternVLChatConfig.from_pretrained(self.args.checkpoint)

        # ===== Stage1 / MaskDecoder config =====
        config.mask_decoder_config = self.args.decoder_config

        # ===== B1/B2 fusion config =====
        config.fusion_type = self.args.fusion_type
        config.segformer_feature_mode = self.args.segformer_feature_mode
        config.ffdn_feature_mode = self.args.ffdn_feature_mode
        config.ffdn_feature_source = self.args.ffdn_feature_source
        config.ffdn_jpeg_quality = self.args.ffdn_jpeg_quality
        config.ffdn_resize_to = self.args.ffdn_resize_to
        config.ffdn_pad_to_multiple = self.args.ffdn_pad_to_multiple
        config.ffdn_mimic_mmseg_bgr = self.args.ffdn_mimic_mmseg_bgr
        config.max_expert_tokens = self.args.max_expert_tokens
        config.token_fusion_heads = self.args.token_fusion_heads
        config.segformer_pad_to_multiple = self.args.segformer_pad_to_multiple
        
        config.spatial_bias_type = self.args.spatial_bias_type
        config.spatial_bias_weight = self.args.spatial_bias_weight
        config.spatial_sigma = self.args.spatial_sigma
        config.spatial_window_radius = self.args.spatial_window_radius
        
        self.logger.info(f"Using mask decoder config: {config.mask_decoder_config}")
        self.logger.info(
            f"Using fusion config: fusion_type={config.fusion_type}, "
            f"segformer_feature_mode={config.segformer_feature_mode}, "
            f"ffdn_feature_mode={config.ffdn_feature_mode}, "
            f"ffdn_feature_source={config.ffdn_feature_source}, "
            f"max_expert_tokens={config.max_expert_tokens}, "
            f"token_fusion_heads={config.token_fusion_heads}, "
            f"segformer_pad_to_multiple={config.segformer_pad_to_multiple}, "
        )
        self.logger.info(
            f"Using spatial fusion config: "
            f"type={config.spatial_bias_type}, "
            f"weight={config.spatial_bias_weight}, "
            f"sigma={config.spatial_sigma}, "
            f"window={config.spatial_window_radius}"
        )

        self.logger.info(f"Loading ALToLLM Model from: {self.args.checkpoint} with Strict Matching...")
        self.model = ALToLLM.from_pretrained(
            self.args.checkpoint,
            config=config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False
        ).to(self.device)
        
        self.model.mask_decoder = monkey_patch_decoder(self.model.mask_decoder)
        self._force_mask_decoder_condition_fp32()

        # 加载 Stage 1.5 重建器
        if getattr(self.args, 'use_external_reconstructor', False):
            if getattr(self.args, 'reconstructor_ckpt', '') and os.path.exists(self.args.reconstructor_ckpt):
                print(f"🔄 [强制接管] 正在覆盖加载外部 Stage 1 Reconstructor 权重: {self.args.reconstructor_ckpt}")
                recon_sd = torch.load(self.args.reconstructor_ckpt, map_location='cpu')
                if 'model' in recon_sd:
                    recon_sd = recon_sd['model']
                
                recon_new_dict = {}
                for k, v in recon_sd.items():
                    k = k.replace('mask_decoder.', '').replace('module.', '')
                    recon_new_dict[k] = v
                
                # 修复：类方法内必须使用 self.model，且 Stage 1 权重直接加载进 mask_decoder
                msg = self.model.mask_decoder.load_state_dict(recon_new_dict, strict=False)
                print(f"✅ 外部 Reconstructor 权重覆盖完成！缺失的 keys: {len(msg.missing_keys)}")
                self._force_mask_decoder_condition_fp32()
            else:
                print(f"❌ 警告：开启了强制接管，但未找到路径: {self.args.reconstructor_ckpt}")
        else:
            print(f"⏭️ [默认沿用] 未开启外部重载，完美继承当前 Stage 2 Checkpoint 的 Decoder 权重。")
        # ==========================================================
        # 🤖 双专家自适应雷达系统
        # ==========================================================
        swin_weight_path = os.path.join(self.args.checkpoint, "swin_weights.pth")
        sparsevit_weight_path = os.path.join(self.args.checkpoint, "sparsevit_weights.pth")
        segformer_weight_path = os.path.join(self.args.checkpoint, "segformer_weights.pth")
        ffdn_weight_path = os.path.join(self.args.checkpoint, "ffdn_weights.pth")
        
        self.model.expert_type = None # 初始化标记

        if os.path.exists(ffdn_weight_path):
            self.model.expert_type = 'ffdn'

            if not getattr(self.args, 'ffdn_config', ''):
                raise ValueError(
                    "Detected ffdn_weights.pth, but --ffdn_config was not provided. "
                    "Please pass the MMSeg FFDN config used for training."
                )

            ffdn_init_ckpt = getattr(self.args, 'ffdn_init_ckpt', '')
            if ffdn_init_ckpt == "":
                ffdn_init_ckpt = None

            self.logger.info(f"[FFDN] detected weights: {ffdn_weight_path}")
            self.logger.info(f"   - ffdn_config      : {self.args.ffdn_config}")
            self.logger.info(f"   - ffdn_init_ckpt   : {ffdn_init_ckpt}")
            self.logger.info(f"   - ffdn_source      : {self.args.ffdn_feature_source}")
            self.logger.info(f"   - ffdn_jpeg_quality: {self.args.ffdn_jpeg_quality}")

            self.model.enable_ffdn(
                ffdn_config=self.args.ffdn_config,
                ffdn_path=ffdn_init_ckpt,
                train_ffdn=False,
                feature_source=self.args.ffdn_feature_source,
                jpeg_quality=self.args.ffdn_jpeg_quality,
                resize_to=self.args.ffdn_resize_to,
                mimic_mmseg_bgr=self.args.ffdn_mimic_mmseg_bgr,
            )

            ffdn_state = torch.load(ffdn_weight_path, map_location='cpu', weights_only=False)
            ffdn_state_dict = ffdn_state.get('model', ffdn_state.get('state_dict', ffdn_state))
            clean_ffdn_dict = {k[6:] if k.startswith('model.') else k: v for k, v in ffdn_state_dict.items()}
            msg = self.model.ffdn_extractor.load_state_dict(clean_ffdn_dict, strict=False)
            self.logger.info(
                f"[FFDN] weights loaded: missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
            )

            if getattr(self.model, 'ffdn_extractor', None) is not None:
                self.model.ffdn_extractor = self.model.ffdn_extractor.to(device=self.device)
                if hasattr(self.model.ffdn_extractor, '_force_extractor_fp32'):
                    self.model.ffdn_extractor._force_extractor_fp32()
                self.model.ffdn_extractor.eval()

        elif os.path.exists(segformer_weight_path):
            self.model.expert_type = 'segformer'

            if not getattr(self.args, 'segformer_config', ''):
                raise ValueError(
                    "检测到 segformer_weights.pth，但没有传入 --segformer_config。"
                    "请传入训练时对应的 MMSeg SegFormer config。"
                )

            seg_init_ckpt = getattr(self.args, 'segformer_init_ckpt', '')
            if seg_init_ckpt == "":
                seg_init_ckpt = None

            self.logger.info(f"🟢 [自适应雷达] 检测到 SegFormer 权重: {segformer_weight_path}")
            self.logger.info(f"   - segformer_config   : {self.args.segformer_config}")
            self.logger.info(f"   - segformer_init_ckpt: {seg_init_ckpt}")

            # 注意：enable_segformer 内部必须保持 backbone FP32 forward。
            # 不要对 segformer_extractor 调用 .bfloat16()。
            self.model.enable_segformer(
                segformer_config=self.args.segformer_config,
                segformer_path=seg_init_ckpt,
                train_segformer=False
            )
            self.logger.info(f"fusion_12 type after enable_segformer: {type(self.model.fusion_12)}")
            self.logger.info(f"segformer_extractor feature_mode: {getattr(self.model.segformer_extractor, 'feature_mode', None)}")
            
            seg_state = torch.load(segformer_weight_path, map_location='cpu', weights_only=False)
            seg_state_dict = seg_state.get('model', seg_state.get('state_dict', seg_state))
            clean_seg_dict = {k[6:] if k.startswith('model.') else k: v for k, v in seg_state_dict.items()}

            msg = self.model.segformer_extractor.load_state_dict(clean_seg_dict, strict=False)
            self.logger.info(
                f"✅ [SegFormer] 权重加载完成，missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}"
            )

            if getattr(self.model, 'segformer_extractor', None) is not None:
                self.model.segformer_extractor = self.model.segformer_extractor.to(device=self.device)
                if hasattr(self.model.segformer_extractor, '_force_backbone_fp32'):
                    self.model.segformer_extractor._force_backbone_fp32()
                if hasattr(self.model.segformer_extractor, 'backbone'):
                    self.model.segformer_extractor.backbone.float()
                self.model.segformer_extractor.eval()

        elif os.path.exists(swin_weight_path):
            self.model.expert_type = 'swin'
            self.model.enable_swin(swin_path=None, train_swin=False)
            self.logger.info(f"🟢 [自适应雷达] 检测到 Swin 权重，正在清洗并加载: {swin_weight_path}")
            
            sv_state = torch.load(swin_weight_path, map_location='cpu', weights_only=False)
            sv_state_dict = sv_state.get('model', sv_state.get('state_dict', sv_state))
            clean_sv_dict = {k[6:] if k.startswith('model.') else k: v for k, v in sv_state_dict.items()}
            
            msg = self.model.swin_extractor.model.load_state_dict(clean_sv_dict, strict=False)
            self.logger.info(f"✅ [Swin] 外部切除手术成功，缺失: {len(msg.missing_keys)}")
            if getattr(self.model, 'swin_extractor', None) is not None:
                self.model.swin_extractor = self.model.swin_extractor.to(self.device).bfloat16()
                
        elif os.path.exists(sparsevit_weight_path):
            self.model.expert_type = 'sparsevit'
            self.model.enable_sparsevit(sparsevit_path=None, train_sparsevit=False)
            self.logger.info(f"🟢 [自适应雷达] 检测到 SparseViT 权重，正在清洗并加载: {sparsevit_weight_path}")
            
            sv_state = torch.load(sparsevit_weight_path, map_location='cpu', weights_only=False)
            sv_state_dict = sv_state.get('model', sv_state.get('state_dict', sv_state))
            clean_sv_dict = {k[6:] if k.startswith('model.') else k: v for k, v in sv_state_dict.items()}
            
            msg = self.model.sparsevit_extractor.model.load_state_dict(clean_sv_dict, strict=False)
            self.logger.info(f"✅ [SparseViT] 外部切除手术成功，缺失: {len(msg.missing_keys)}")
            if getattr(self.model, 'sparsevit_extractor', None) is not None:
                self.model.sparsevit_extractor = self.model.sparsevit_extractor.to(self.device).bfloat16()
        else:
            self.logger.warning("⚠️ [自适应雷达] 未检测到任何专家权重(segformer/swin/sparsevit)！")

        
        
        # 加载 Fusion 层
        fusion_weight_path = os.path.join(self.args.checkpoint, "fusion_weights.pth")
        if os.path.exists(fusion_weight_path):
            fusion_state = torch.load(fusion_weight_path, map_location="cpu", weights_only=False)

            if "fusion_12" in fusion_state:
                msg12 = self.model.fusion_12.load_state_dict(fusion_state["fusion_12"], strict=False)
                msg24 = self.model.fusion_24.load_state_dict(fusion_state["fusion_24"], strict=False)
            elif "fusion_layer12" in fusion_state:
                msg12 = self.model.fusion_12.load_state_dict(fusion_state["fusion_layer12"], strict=False)
                msg24 = self.model.fusion_24.load_state_dict(fusion_state["fusion_layer24"], strict=False)
            else:
                msg12 = self.model.fusion_12.load_state_dict(fusion_state, strict=False)
                msg24 = self.model.fusion_24.load_state_dict(fusion_state, strict=False)

            self.logger.info(
                f"✅ Fusion weights loaded after expert init: "
                f"fusion_12 missing={len(msg12.missing_keys)}, unexpected={len(msg12.unexpected_keys)}; "
                f"fusion_24 missing={len(msg24.missing_keys)}, unexpected={len(msg24.unexpected_keys)}"
            )
        else:
            self.logger.warning(f"⚠️ No fusion weights found at: {fusion_weight_path}")
        
        self.model.eval()
        self._force_mask_decoder_condition_fp32()
        self.model.mask_decoder.init_tt_ids(self.tokenizer)
        
        self.start_id = self.model.mask_decoder.tt_start
        self.end_id = self.model.mask_decoder.tt_end
        self.token_offset = self.model.mask_decoder.tt_index_start

    def _build_transform(self):
        return T.Compose([
            T.Lambda(lambda img: img.convert('RGB')),
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    def predict(self, image_path, mask_path):
        if self.args.prompt_mode == "tfr":
            base_question = TFR_PROMPT
        else:
            base_question = random.choice(DEFAULT_PROMPTS)

        question = f"<image>\n{base_question}"
        
        img_pil = Image.open(image_path).convert('RGB')
        orig_w, orig_h = img_pil.size
        
        # 🚀 1. 使用全新解耦的双轨预处理 (输出纯净 PIL)
        llm_patches, expert_local, expert_global = alto_dynamic_preprocess(
            img_pil, min_num=1, max_num=self.args.max_dynamic_patch, 
            image_size=448, use_thumbnail=self.args.use_thumbnail
        )
        
        # 🚀 2. LLM 通道保持 Transform 与 Stack 不变
        pixel_values = [self.transform(img) for img in llm_patches]
        pixel_values = torch.stack(pixel_values).to(self.device).bfloat16()
        num_patches = pixel_values.shape[0]

        # 🚀 3. 专家通道：纯净的 PIL 列表拼装，不改变尺寸，不转 Tensor！
        expert_images_total = expert_local
        if expert_global is not None:
            expert_images_total.append(expert_global)
            global_patch_pil = expert_global  # 🎯 记录下来
        else:
            global_patch_pil = img_pil        # 🎯 兜底原图
            
        # # ==========================================================
        # # 🚨 [外部探针]：在数据送入大模型前，打印我们收集到的 PIL 信息
        # # ==========================================================
        # print(f"\n" + "📡"*15)
        # print(f"👉 [探针 A] 预处理物理输出 (即将送入大模型):")
        # print(f"   原图物理分辨率: {orig_w}x{orig_h}")
        # print(f"   专家图片总数: {len(expert_images_total)} 张")
        # for i, img in enumerate(expert_images_total):
        #     print(f"     -> 图片 [{i}] 尺寸: {img.size}")
        # print("📡"*15 + "\n")
        # # ==========================================================
        
        if mask_path and os.path.exists(mask_path):
            gt_mask_pil = Image.open(mask_path).convert('L').resize((256, 256), Image.NEAREST)
        else:
            gt_mask_pil = Image.new("L", (256, 256), 0)

        gt_mask_tensor = torch.from_numpy(np.array(gt_mask_pil) / 255.0).float()
        gt_mask_tensor = gt_mask_tensor.unsqueeze(0).repeat(3, 1, 1).unsqueeze(0).to(self.device).bfloat16()
        
        gt_tokens_list = []
        gt_tokens = torch.zeros(32, dtype=torch.long, device=self.device)
        valid_len_gt = 32

        try:
            with torch.no_grad():
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    input_heatmap = gt_mask_tensor.mean(dim=1, keepdim=True) if gt_mask_tensor.shape[1] > 1 else gt_mask_tensor
                    
                    outputs = self.model.mask_decoder.encoder(
                        pixel_values=gt_mask_tensor, 
                        latent_tokens=self.model.mask_decoder.latent_tokens,
                        heatmap=input_heatmap
                    )
                    z_raw = outputs[0]
                    
                    if len(outputs) >= 2:
                        pred_lengths_clamped = torch.clamp(outputs[1], min=1, max=32).long()
                        valid_len_gt = int(pred_lengths_clamped.item())
                    
                    if hasattr(self.model.mask_decoder, 'quant_conv'):
                        z_raw = self.model.mask_decoder.quant_conv(z_raw)
                        
                    quant_out = self.model.mask_decoder.quantize(z_raw)
                    
                    def find_token_indices(obj):
                        if isinstance(obj, dict):
                            for k in ['min_encoding_indices', 'indices', 'token_ids', 'encoding_indices']:
                                if k in obj: return obj[k]
                            for v in obj.values():
                                res = find_token_indices(v)
                                if res is not None: return res
                        elif isinstance(obj, (list, tuple)):
                            for v in reversed(obj):
                                res = find_token_indices(v)
                                if res is not None: return res
                        elif isinstance(obj, torch.Tensor):
                            if not obj.is_floating_point() and obj.numel() >= 1: return obj
                            if obj.numel() == 32: return obj
                        return None
                        
                    found_tokens = find_token_indices(quant_out)
                    
                    if found_tokens is not None:
                        gt_tokens = found_tokens.view(-1).long()
                        gt_tokens_list = gt_tokens.cpu().tolist()[:valid_len_gt]

        except Exception as e:
            self.logger.warning(f"⚠️ GT Mask 提取失败: {e}")

        # 🚀 4. 终极一键推流！
        with torch.no_grad():
            chat_kwargs = {
                "tokenizer": self.tokenizer,
                "pixel_values": pixel_values,
                # 🎯 核心保留：用 [] 包裹起来，代表这是一个 Batch Size 为 1 的二维列表
                "pixel_values_expert": [expert_images_total], 
                # 🗑️ 删除 "pixel_values_global": [global_patch_pil] 这一行
                "questions": [question],
                "generation_config": {"max_new_tokens": 3096, "do_sample": False, "return_ids": True},
                "num_patches_list": [num_patches]
            }
            
            # =========================================================
            # 🚨 [探针 3: 测试端推流核验]
            # =========================================================
            # print(f"\n👉 [探针 3] 测试端准备送入 batch_chat 的数据结构:")
            # print(f"   - expert 外层列表长度 (必须为 1): {len(chat_kwargs['pixel_values_expert'])}")
            # print(f"   - expert 内层该样本图片数 (切片+1): {len(chat_kwargs['pixel_values_expert'][0])}")
            # =========================================================

            if getattr(self.model, "expert_type", None) == "segformer":
                if getattr(self.model, "segformer_extractor", None) is not None:
                    if hasattr(self.model.segformer_extractor, "_force_backbone_fp32"):
                        self.model.segformer_extractor._force_backbone_fp32()
                    if hasattr(self.model.segformer_extractor, "backbone"):
                        self.model.segformer_extractor.backbone.float()
                        self.model.segformer_extractor.backbone.eval()
            # 模型原生处理，不再需要猴子补丁的掩护
            if getattr(self.model, "expert_type", None) == "ffdn":
                if getattr(self.model, "ffdn_extractor", None) is not None:
                    if hasattr(self.model.ffdn_extractor, "_force_extractor_fp32"):
                        self.model.ffdn_extractor._force_extractor_fp32()
                    self.model.ffdn_extractor.eval()
            responses, input_ids, completion_ids_rets = self.model.batch_chat(**chat_kwargs)
            
            comp_id = completion_ids_rets[0]
            raw_response_text = responses[0]
            
            valid_len = 0
            padded_indices = torch.zeros((1, 32), dtype=torch.long, device=self.device)
            parsed_tokens_list = []

            for i, c_id in enumerate(completion_ids_rets):
                try:
                    start_idx = (c_id == 92553).nonzero(as_tuple=True)[0][0]
                    end_idx = (c_id == 92554).nonzero(as_tuple=True)[0][0]
                    tokens = c_id[start_idx + 1:end_idx] - 92555
                    mask_valid = (tokens >= 0) & (tokens < 1024)
                    tokens = tokens[mask_valid]
                    valid_len = tokens.size(0)
                    
                    if valid_len > 0:
                        valid_len = min(valid_len, 32)
                        padded_indices[i, :valid_len] = tokens[:valid_len]
                        parsed_tokens_list = tokens[:valid_len].cpu().tolist()
                except Exception as e:
                    valid_len = 0

            with open(self.debug_txt, "a", encoding="utf-8") as f:
                f.write(f"\n[{os.path.basename(image_path)}]\n")
                f.write(f"Patch Num: {num_patches}\n")
                f.write(f"Expert Type: {getattr(self.model, 'expert_type', 'None')}\n")
                f.write(f"Prompt Used: {question}\n")
                f.write(f"LLM RAW Response: {raw_response_text}\n")
                f.write(f"🌟 GT Tokens:   {gt_tokens_list} (Len: {valid_len_gt})\n")
                f.write(f"🤖 LLM Tokens:  {parsed_tokens_list} (Len: {valid_len})\n")
                f.write("-" * 40 + "\n")

            global_patch_pil = expert_images_total[-1] 
            image_src_tensor = T.ToTensor()(global_patch_pil).unsqueeze(0).to(self.device)
            image_src = F.interpolate(image_src_tensor.float(), size=(512, 512), mode='bilinear', align_corners=False).to(self.device).bfloat16()
            
            image_embedding = None

            condition_encoder = getattr(self.model.mask_decoder, "condition_encoder", None)
            if condition_encoder is None:
                condition_encoder = getattr(self.model.mask_decoder, "swin", None)

            if condition_encoder is not None:
                condition_encoder = self._force_mask_decoder_condition_fp32()
                with torch.cuda.amp.autocast(enabled=False):
                    image_src_fp32 = image_src.float()
                    image_embedding = condition_encoder(image_src_fp32)
            else:
                self.logger.warning("⚠️ mask_decoder has no condition_encoder/swin; decode without image condition.")

            if valid_len > 0:
                z_quantized = self.model.mask_decoder.quantize.get_codebook_entry(padded_indices.reshape(-1))
                z_quantized = z_quantized.reshape(1, 32, -1).unsqueeze(1).permute(0, 3, 1, 2).contiguous().bfloat16()
                
                mask_llm = (torch.arange(32, device=self.device) < valid_len).view(1, 1, 1, 32).bfloat16()
                z_quantized = z_quantized * mask_llm

                llm_lengths_to_keep = torch.tensor([valid_len], device=self.device).long()

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    decoded_masks, _ = self.model.mask_decoder.decoder(
                        z_quantized, 
                        pixel_decoder=self.model.mask_decoder.pixel_decoder,
                        image_embedding=image_embedding,
                        lengths_to_keep=llm_lengths_to_keep,
                        random_length=False
                    )
                output_masks = (decoded_masks.mean(1, keepdim=True) * 2 - 1) * 6
                output_masks = output_masks.sigmoid()
                pred_mask = F.interpolate(output_masks.float(), size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                pred_mask = pred_mask.squeeze(1).squeeze(0) > 0.5
            else:
                pred_mask = torch.zeros((orig_h, orig_w), dtype=torch.bool)

            gt_padded_indices = torch.zeros((1, 32), dtype=torch.long, device=self.device)
            if valid_len_gt > 0 and len(gt_tokens_list) > 0:
                gt_padded_indices[0, :valid_len_gt] = gt_tokens[:valid_len_gt]
                
                gt_z_quantized = self.model.mask_decoder.quantize.get_codebook_entry(gt_padded_indices.reshape(-1))
                gt_z_quantized = gt_z_quantized.reshape(1, 32, -1).unsqueeze(1).permute(0, 3, 1, 2).contiguous().bfloat16()
                
                mask_gt = (torch.arange(32, device=self.device) < valid_len_gt).view(1, 1, 1, 32).bfloat16()
                gt_z_quantized = gt_z_quantized * mask_gt

                gt_lengths_to_keep = torch.tensor([valid_len_gt], device=self.device).long()

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    gt_decoded_masks, _ = self.model.mask_decoder.decoder(
                        gt_z_quantized, 
                        pixel_decoder=self.model.mask_decoder.pixel_decoder,
                        image_embedding=image_embedding,
                        lengths_to_keep=gt_lengths_to_keep,
                        random_length=False
                    )
                gt_output_masks = (gt_decoded_masks.mean(1, keepdim=True) * 2 - 1) * 6
                gt_output_masks = gt_output_masks.sigmoid()
                gt_recon_mask = F.interpolate(gt_output_masks.float(), size=(orig_h, orig_w), mode='bilinear', align_corners=False)
                gt_recon_mask = gt_recon_mask.squeeze(1).squeeze(0) > 0.5
            else:
                gt_recon_mask = torch.zeros((orig_h, orig_w), dtype=torch.bool)

        return pred_mask, gt_recon_mask, valid_len, comp_id, raw_response_text

TFR3_CLASSES = ["real", "generated", "tampered"]
TFR3_CLASS_TO_ID = {name: i for i, name in enumerate(TFR3_CLASSES)}


def normalize_category_for_tfr3(category, gt_has_mask=False):
    """Normalize dataset category to real / generated / tampered."""
    cat = str(category or "").strip().lower()

    if cat in [
        "fake", "tampered", "forged", "positive", "manipulated",
        "local_tampered", "copy-paste", "copy_paste", "inpaint", "1"
    ]:
        return "tampered"

    if cat in [
        "generated", "generate", "entirely_generated", "fully_generated",
        "synthetic", "ai_generated", "aigc", "gen", "2"
    ]:
        return "generated"

    if cat in [
        "real", "authentic", "normal", "untampered", "negative", "clean", "0"
    ]:
        return "real"

    # fallback：没有 category 时，mask 有前景就认为是 tampered，否则默认为 real
    return "tampered" if gt_has_mask else "real"


def normalize_category_for_binary(category, gt_has_mask=False):
    """Normalize dataset category to binary tampered / non-tampered."""
    tfr3 = normalize_category_for_tfr3(category, gt_has_mask=gt_has_mask)
    return tfr3 == "tampered"


def infer_tfr3_class_from_response(raw_text, num_tokens=0, pred_has_mask=False, rule="text_tokens_or_mask"):
    """Infer real / generated / tampered from LLM response.

    rule:
      text               : only use generated text
      text_tokens        : use text, and force tampered when mask tokens exist
      text_tokens_or_mask: use text, and force tampered when mask tokens or mask foreground exists
    """
    text = str(raw_text or "").lower()

    has_tokens = bool(num_tokens > 0)
    has_mask = bool(pred_has_mask)

    # 如果模型已经生成了 mask tokens，通常应该判为 tampered。
    # 但 rule=text 时完全按文本判断，方便做纯文本分类评估。
    if rule in ["text_tokens", "text_tokens_or_mask"] and has_tokens:
        return "tampered"

    if rule == "text_tokens_or_mask" and has_mask:
        return "tampered"

    generated_keywords = [
        "entirely generated",
        "fully generated",
        "generated image",
        "image is generated",
        "this image is generated",
        "synthetic",
        "ai-generated",
        "ai generated",
        "生成",
        "完全生成",
    ]

    tampered_keywords = [
        "tampered",
        "forged",
        "manipulated",
        "altered",
        "copy-paste",
        "copy paste",
        "inpaint",
        "tampered text",
        "manipulated text",
        "<alto_start>",
        "<tok_",
        "篡改",
        "伪造",
    ]

    real_keywords = [
        "this image is real",
        "image is real",
        "is real",
        "real image",
        "authentic",
        "not tampered",
        "no tamper",
        "no artifacts",
        "真实",
        "未篡改",
    ]

    # 顺序很重要：generated 优先于 real，tampered 优先于 real。
    for kw in generated_keywords:
        if kw in text:
            return "generated"

    for kw in tampered_keywords:
        if kw in text:
            return "tampered"

    for kw in real_keywords:
        if kw in text:
            return "real"

    # fallback：有 token/mask 就 tampered，否则默认 real
    if has_tokens or has_mask:
        return "tampered"
    return "real"


def update_tfr3_confmat(confmat, gt_cls, pred_cls):
    gt_id = TFR3_CLASS_TO_ID[gt_cls]
    pred_id = TFR3_CLASS_TO_ID[pred_cls]
    confmat[gt_id][pred_id] += 1


def compute_tfr3_metrics(confmat):
    confmat = np.asarray(confmat, dtype=np.int64)
    total = int(confmat.sum())
    correct = int(np.trace(confmat))
    acc = correct / total if total > 0 else 0.0

    per_class = {}
    f1_list = []

    for i, name in enumerate(TFR3_CLASSES):
        tp = int(confmat[i, i])
        fp = int(confmat[:, i].sum() - tp)
        fn = int(confmat[i, :].sum() - tp)
        support = int(confmat[i, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        f1_list.append(f1)

    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0

    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "confmat": confmat,
        "per_class": per_class,
        "total": total,
        "correct": correct,
    }

class DocDataset(Dataset):
    def __init__(self, json_path):
        self.data = []

        if json_path.endswith(".jsonl"):
            with open(json_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    img_path = item.get("image")
                    mask_path = item.get("mask") or item.get("mask_path") or ""
                    category = item.get("category", "fake")
                    if img_path is None:
                        continue
                    self.data.append((img_path, {
                        "mask_path": mask_path,
                        "category": category,
                        "conversations": item.get("conversations", []),
                    }))
        else:
            with open(json_path, "r", encoding="utf-8") as f:
                obj = json.load(f)

            if isinstance(obj, dict):
                for img_path, info in obj.items():
                    if isinstance(info, str):
                        info = {"mask_path": info, "category": "fake"}
                    if "mask_path" not in info and "mask" in info:
                        info["mask_path"] = info["mask"]
                    if "category" not in info:
                        info["category"] = "fake"
                    self.data.append((img_path, info))

            elif isinstance(obj, list):
                for item in obj:
                    img_path = item.get("image")
                    mask_path = item.get("mask") or item.get("mask_path") or ""
                    category = item.get("category", "fake")
                    if img_path is None:
                        continue
                    self.data.append((img_path, {
                        "mask_path": mask_path,
                        "category": category,
                        "conversations": item.get("conversations", []),
                    }))
            else:
                raise ValueError(f"Unsupported test json format: {type(obj)}")

        print(f"[EvalDataset] loaded {len(self.data)} samples from {json_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./eval_results_debug")
    parser.add_argument("--vis_num", type=int, default=50)
    parser.add_argument('--use_external_reconstructor', action='store_true', 
                        help="是否强制加载外部的 Stage 1 重建器权重")
    parser.add_argument('--reconstructor_ckpt', type=str, default="",
                        help="外部 Stage 1 重建器权重路径")
    parser.add_argument(
        "--decoder_config",
        type=str,
        default="/path/to/private_resource",
        help="Config path used to build MaskDecoder / Stage1 reconstructor."
    )
    parser.add_argument("--max_dynamic_patch", type=int, default=8,
                        help="The maximum number of dynamic patches.")
    parser.add_argument("--segformer_config", type=str, default="",
                        help="MMSeg SegFormer config path. Required when checkpoint contains segformer_weights.pth.")
    parser.add_argument("--segformer_init_ckpt", type=str, default="",
                        help="Optional original MMSeg SegFormer checkpoint used to build/init the extractor before loading stage2 segformer_weights.pth.")
    parser.add_argument("--ffdn_config", type=str, default="",
                        help="MMSeg FFDN config path. Required when checkpoint contains ffdn_weights.pth.")
    parser.add_argument("--ffdn_init_ckpt", type=str, default="",
                        help="Optional original MMSeg FFDN checkpoint used to build/init the extractor before loading stage2 ffdn_weights.pth.")
    parser.add_argument("--ffdn_feature_source", type=str, default="backbone", choices=["backbone", "neck"],
                        help="FFDN features used for fusion. backbone gives 512/1024 frequency-aware features; neck gives 256/256 FPN features.")
    parser.add_argument("--ffdn_feature_mode", type=str, default="grid",
                        choices=["grid", "adaptive_grid", "tokens", "patch_tokens", "geom_tokens"],
                        help="FFDN feature mode.")
    parser.add_argument("--ffdn_jpeg_quality", type=int, default=75,
                        help="JPEG quality used inside FFDNExtractor for DCT/Q-table extraction.")
    parser.add_argument("--ffdn_resize_to", type=int, default=512,
                        help="Resize expert image to this square size before FFDN extraction; set 0 to keep size.")
    parser.add_argument("--ffdn_pad_to_multiple", type=int, default=32,
                        help="Pad FFDN expert image to this multiple; set 0 for no padding.")
    parser.add_argument("--ffdn_mimic_mmseg_bgr", action="store_true", default=True,
                        help="Mimic mmseg BGR->JPEG->RGB preprocessing used by successful FFDN eval.")
    parser.add_argument("--no_ffdn_mimic_mmseg_bgr", action="store_false", dest="ffdn_mimic_mmseg_bgr",
                        help="Use RGB->JPEG->RGB preprocessing instead of mmseg-like BGR path.")
    parser.add_argument("--fake_only", action="store_true",  help="Only evaluate fake/tampered samples for localization metrics." )

    parser.add_argument(
        "--eval_cls",
        action="store_true",
        help="Also evaluate classification metrics."
    )

    parser.add_argument(
        "--cls_task",
        type=str,
        default="auto",
        choices=["auto", "binary", "tfr3"],
        help=(
            "Classification task. "
            "auto: use tfr3 when --prompt_mode tfr or generated samples exist; "
            "binary: tampered vs non-tampered; "
            "tfr3: real / generated / tampered."
        )
    )

    parser.add_argument(
        "--cls_pred_rule", type=str,
        default="tokens",
        choices=["tokens", "mask", "tokens_or_mask",
                 "text",
                 "text_tokens",
                 "text_tokens_or_mask",],
        help=(
            "Classification prediction rule. "
            "For binary cls: tokens/mask/tokens_or_mask. "
            "For TFR-3 cls: text/text_tokens/text_tokens_or_mask., recommended: text_tokens_or_mask."
        )
    )
    parser.add_argument(
        "--fusion_type",
        type=str,
        default="grid",
        choices=["grid", "adaptive_grid", "token_cross_attn", "patch_token_cross_attn", "geom_token_cross_attn"],
        help="Fusion type used by SegFormer expert."
    )

    parser.add_argument(
        "--segformer_feature_mode",
        type=str,
        default="grid",
        choices=["grid", "adaptive_grid", "tokens", "patch_tokens", "geom_tokens"],
        help="SegFormer feature output mode."
    )

    parser.add_argument(
        "--max_expert_tokens",
        type=int,
        default=4096,
        help="Max expert tokens for B2 token cross-attention fusion."
    )

    parser.add_argument(
        "--token_fusion_heads",
        type=int,
        default=8,
        help="Number of heads for token cross-attention fusion."
    )

    parser.add_argument(
        "--segformer_pad_to_multiple",
        type=int,
        default=32,
        help="Pad expert image to multiple. Use 0 for B2 no image padding."
    )

    parser.add_argument(
        "--use_thumbnail",
        action="store_true",
        help="Whether to add thumbnail in dynamic preprocessing."
    )

    parser.add_argument(
        "--no_use_thumbnail",
        action="store_false",
        dest="use_thumbnail",
        help="Disable thumbnail."
    )
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="mask",
        choices=["mask", "tfr"],
        help="Prompt mode for evaluation."
    )
    parser.add_argument("--spatial_bias_type", type=str, default="none", choices=["none", "gaussian"])
    parser.add_argument("--spatial_bias_weight", type=float, default=1.0)
    parser.add_argument("--spatial_sigma", type=float, default=0.25)
    parser.add_argument("--spatial_window_radius", type=float, default=0.0)
    
    parser.set_defaults(use_thumbnail=False)
    args = parser.parse_args()

    logger = setup_logger(args.output_dir)
    logger.info("🚀 Start Evaluation (Auto-Detect Expert & Pure 512 Injection)")
    
    try:
        predictor = ALToPredictor(args, logger)
    except Exception as e:
        logger.error(f"❌ Startup Error: {e}")
        return

    dataset = DocDataset(args.test_json)
    
    has_generated_category = any(
        normalize_category_for_tfr3(info.get("category", ""), False) == "generated"
        for _, info in dataset
    )

    if args.cls_task == "tfr3":
        tfr3_enabled = True
    elif args.cls_task == "binary":
        tfr3_enabled = False
    else:
        # auto 模式：TFR prompt 或数据中有 generated 样本，则使用三分类
        tfr3_enabled = bool(args.prompt_mode == "tfr" or has_generated_category)

    if args.eval_cls and tfr3_enabled and args.cls_pred_rule in ["tokens", "mask", "tokens_or_mask"]:
        logger.warning(
            "⚠️ TFR-3 classification requires text-based prediction. "
            f"Current cls_pred_rule={args.cls_pred_rule}; auto switch to text_tokens_or_mask."
        )
        args.cls_pred_rule = "text_tokens_or_mask"
        
    vis_count = 0
    total_iou, total_f1, total_p, total_r = 0.0, 0.0, 0.0, 0.0
    global_inter, global_union, global_pred, global_target = 0.0, 0.0, 0.0, 0.0
    valid_cnt = 0
    cls_tp = 0
    cls_fp = 0
    cls_tn = 0
    cls_fn = 0
    cls_total = 0
    tfr3_confmat = np.zeros((3, 3), dtype=np.int64)
    tfr3_total = 0
    tfr3_enabled = False
    
    total_seen = 0
    total_skipped_real = 0
    total_fake_eval = 0
    total_real_eval = 0
    pbar = tqdm(total=len(dataset))
    
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except:
        font = ImageFont.load_default()
            
    for idx, (img_path, info) in enumerate(dataset):
        mask_path = info["mask_path"]
        total_seen += 1

        category = str(info.get("category", "")).lower()

        try:
            img_for_size = Image.open(img_path).convert("RGB")
            orig_w, orig_h = img_for_size.size

            if mask_path and os.path.exists(mask_path):
                gt_mask_orig = np.array(Image.open(mask_path).convert("L")) > 128
            else:
                gt_mask_orig = np.zeros((orig_h, orig_w), dtype=bool)
            
            gt_has_mask = bool(gt_mask_orig.sum() > 0)

            # 优先使用 category；如果没有 category，就根据 GT mask 是否有前景判断
            gt_tfr3_cls = normalize_category_for_tfr3(category, gt_has_mask=gt_has_mask)
            gt_fake = (gt_tfr3_cls == "tampered")

            if args.fake_only and not gt_fake:
                total_skipped_real += 1
                pbar.update(1)
                continue

            pred_mask, gt_recon_mask, num_tokens, _, raw_response_text = predictor.predict(img_path, mask_path)

            pred_mask = pred_mask.cpu().numpy()
            gt_recon_mask = gt_recon_mask.cpu().numpy()

            pred_has_mask = bool(pred_mask.sum() > 0)

            if args.cls_pred_rule == "tokens":
                pred_fake = bool(num_tokens > 0)
            elif args.cls_pred_rule == "mask":
                pred_fake = pred_has_mask
            else:
                pred_fake = bool(num_tokens > 0 or pred_has_mask)

            if args.eval_cls:
                if tfr3_enabled:
                    pred_tfr3_cls = infer_tfr3_class_from_response(
                        raw_text=raw_response_text,
                        num_tokens=num_tokens,
                        pred_has_mask=pred_has_mask,
                        rule=args.cls_pred_rule,
                    )
                    update_tfr3_confmat(tfr3_confmat, gt_tfr3_cls, pred_tfr3_cls)
                    tfr3_total += 1
                else:
                    cls_total += 1
                    if gt_fake and pred_fake:
                        cls_tp += 1
                    elif (not gt_fake) and pred_fake:
                        cls_fp += 1
                    elif (not gt_fake) and (not pred_fake):
                        cls_tn += 1
                    elif gt_fake and (not pred_fake):
                        cls_fn += 1

            if gt_fake:
                total_fake_eval += 1
            else:
                total_real_eval += 1
            
            if pred_mask.shape != gt_mask_orig.shape: 
                pred_mask = np.zeros_like(gt_mask_orig)
            if gt_recon_mask.shape != gt_mask_orig.shape:
                gt_recon_mask = np.zeros_like(gt_mask_orig)
            
            pred_bin = pred_mask.astype(bool)
            gt_bin = gt_mask_orig.astype(bool)
            
            inter = (pred_bin & gt_bin).sum()
            union = (pred_bin | gt_bin).sum()
            pred_area = pred_bin.sum()
            target_area = gt_bin.sum()
            
            global_inter += inter
            global_union += union
            global_pred += pred_area
            global_target += target_area
            
            if union == 0:
                current_iou, current_p, current_r, current_f1 = 1.0, 1.0, 1.0, 1.0
            else:
                current_iou = inter / union
                current_p = inter / pred_area if pred_area > 0 else 0.0
                current_r = inter / target_area if target_area > 0 else 0.0
                current_f1 = 2 * current_p * current_r / (current_p + current_r) if (current_p + current_r) > 0 else 0.0
            
            total_iou += current_iou
            total_f1 += current_f1
            total_p += current_p
            total_r += current_r
            valid_cnt += 1
            
            if vis_count < args.vis_num:
                img_p = Image.open(img_path).convert('RGB')
                W, H = img_p.size
                gap, top_pad = 50, 50
                vis = Image.new('RGB', (W * 5 + gap * 4, H + top_pad), (240, 240, 240))
                draw = ImageDraw.Draw(vis)
                
                titles = ["1. Input Image", "2. GT Mask", "3. GT Tokens Recon", "4. LLM Tokens Recon", "5. LLM Overlay"]
                for i, title in enumerate(titles):
                    draw.text((i * (W + gap) + 5, 10), title, fill=(0, 0, 0), font=font)
                draw.text((4 * (W + gap) + 5, 45), f"IoU: {current_iou:.4f}", fill=(200, 0, 0), font=font)
                
                img_gt_mask = Image.fromarray((gt_mask_orig * 255).astype(np.uint8)).convert('RGB')
                img_gt_recon = Image.fromarray((gt_recon_mask * 255).astype(np.uint8)).convert('RGB')
                img_pred_mask = Image.fromarray((pred_mask * 255).astype(np.uint8)).convert('RGB')
                
                overlay = img_p.copy()
                overlay.paste(Image.new('RGB', img_p.size, (255, 0, 0)), (0, 0), mask=Image.fromarray((pred_mask * 128).astype(np.uint8), mode='L'))
                
                vis.paste(img_p,         (0, top_pad))
                vis.paste(img_gt_mask,   (W + gap, top_pad))
                vis.paste(img_gt_recon,  ((W + gap) * 2, top_pad))
                vis.paste(img_pred_mask, ((W + gap) * 3, top_pad))
                vis.paste(overlay,       ((W + gap) * 4, top_pad))
                
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                vis.save(os.path.join(args.output_dir, f"vis_{base_name}.jpg"))
                vis_count += 1
                
        except Exception as e:
            logger.error(f"Error {idx}: {e}")
        pbar.update(1)
    
    if valid_cnt > 0:
        macro_iou = total_iou / valid_cnt
        macro_f1 = total_f1 / valid_cnt
        macro_p = total_p / valid_cnt
        macro_r = total_r / valid_cnt
    else:
        macro_iou = macro_f1 = macro_p = macro_r = 0.0

    micro_iou = global_inter / global_union if global_union > 0 else (1.0 if global_union == 0 and global_pred == 0 and global_target == 0 else 0.0)
    micro_p = global_inter / global_pred if global_pred > 0 else (1.0 if global_target == 0 else 0.0)
    micro_r = global_inter / global_target if global_target > 0 else (1.0 if global_pred == 0 else 0.0)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    logger.info(f"\n{'='*40}\n📊 最终评估报告 (样本数: {valid_cnt})\n{'='*40}")
    logger.info(f"评估设置:")
    logger.info(f"   fake_only      : {args.fake_only}")
    logger.info(f"   eval_cls       : {args.eval_cls}")
    logger.info(f"   cls_pred_rule  : {args.cls_pred_rule}")
    logger.info(f"   total_seen     : {total_seen}")
    logger.info(f"   skipped_real   : {total_skipped_real}")
    logger.info(f"   fake_eval      : {total_fake_eval}")
    logger.info(f"   real_eval      : {total_real_eval}")
    logger.info("")
    logger.info(f"[全局平均 (Macro) - 每张图独立计算后求均值]")
    logger.info(f"   Mean IoU : {macro_iou:.4f}")
    logger.info(f"   Mean F1  : {macro_f1:.4f}")
    logger.info(f"   Mean P   : {macro_p:.4f}")
    logger.info(f"   Mean R   : {macro_r:.4f}")
    logger.info(f"")
    logger.info(f"[全局像素 (Micro) - 所有测试集像素混合计算]")
    logger.info(f"   Pixel IoU: {micro_iou:.4f}")
    logger.info(f"   Pixel F1 : {micro_f1:.4f}")
    logger.info(f"   Pixel P  : {micro_p:.4f}")
    logger.info(f"   Pixel R  : {micro_r:.4f}")
    if args.eval_cls and tfr3_enabled and tfr3_total > 0:
        tfr3_metrics = compute_tfr3_metrics(tfr3_confmat)

        logger.info("")
        logger.info("[TFR-3 分类指标: real / generated / tampered]")
        logger.info(f"   Cls Acc     : {tfr3_metrics['acc']:.4f}")
        logger.info(f"   Macro F1    : {tfr3_metrics['macro_f1']:.4f}")
        logger.info(f"   Total       : {tfr3_metrics['total']}")
        logger.info(f"   Correct     : {tfr3_metrics['correct']}")
        logger.info("   Confusion Matrix rows=GT, cols=Pred [real, generated, tampered]:")
        logger.info(f"      {tfr3_metrics['confmat'][0].tolist()}")
        logger.info(f"      {tfr3_metrics['confmat'][1].tolist()}")
        logger.info(f"      {tfr3_metrics['confmat'][2].tolist()}")

        for name in TFR3_CLASSES:
            m = tfr3_metrics["per_class"][name]
            logger.info(
                f"   {name:10s}: "
                f"P={m['precision']:.4f}, R={m['recall']:.4f}, "
                f"F1={m['f1']:.4f}, Support={m['support']}"
            )

    elif args.eval_cls and cls_total > 0:
        cls_acc = (cls_tp + cls_tn) / cls_total
        cls_p = cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) > 0 else 0.0
        cls_r = cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) > 0 else 0.0
        cls_f1 = 2 * cls_p * cls_r / (cls_p + cls_r) if (cls_p + cls_r) > 0 else 0.0

        logger.info("")
        logger.info("[Binary 分类指标: tampered / non-tampered]")
        logger.info(f"   Cls Acc : {cls_acc:.4f}")
        logger.info(f"   Cls F1  : {cls_f1:.4f}")
        logger.info(f"   Cls P   : {cls_p:.4f}")
        logger.info(f"   Cls R   : {cls_r:.4f}")
        logger.info(f"   TP/FP/TN/FN: {cls_tp}/{cls_fp}/{cls_tn}/{cls_fn}")

    report_path = os.path.join(args.output_dir, "final_evaluation_report.txt")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"{'='*50}\n")
            f.write(f"📝 ALTo-Doc 评估报告 (Auto-Detect Expert)\n")
            f.write(f"{'='*50}\n")
            f.write(f"测试时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"模型路径: {args.checkpoint}\n")
            f.write(f"测试数据: {args.test_json}\n")
            f.write(f"样本总数: {valid_cnt}\n")
            f.write(f"{'-'*50}\n\n")
            
            f.write(f"fake_only: {args.fake_only}\n")
            f.write(f"eval_cls: {args.eval_cls}\n")
            f.write(f"cls_pred_rule: {args.cls_pred_rule}\n")
            f.write(f"total_seen: {total_seen}\n")
            f.write(f"skipped_real: {total_skipped_real}\n")
            f.write(f"fake_eval: {total_fake_eval}\n")
            f.write(f"real_eval: {total_real_eval}\n")
            
            f.write(f"[1] 全局平均 (Macro-Average)\n")
            f.write(f"    - Mean IoU : {macro_iou:.4f}\n")
            f.write(f"    - Mean F1  : {macro_f1:.4f}\n")
            f.write(f"    - Mean P   : {macro_p:.4f}\n")
            f.write(f"    - Mean R   : {macro_r:.4f}\n\n")

            f.write(f"[2] 全局像素 (Micro-Average)\n")
            f.write(f"    - Pixel IoU: {micro_iou:.4f}\n")
            f.write(f"    - Pixel F1 : {micro_f1:.4f}\n")
            f.write(f"    - Pixel P  : {micro_p:.4f}\n")
            f.write(f"    - Pixel R  : {micro_r:.4f}\n\n")
            
            if args.eval_cls and tfr3_enabled and tfr3_total > 0:
                tfr3_metrics = compute_tfr3_metrics(tfr3_confmat)

                f.write(f"[3] TFR-3 Classification: real / generated / tampered\n")
                f.write(f"    - Cls Acc : {tfr3_metrics['acc']:.4f}\n")
                f.write(f"    - Macro F1: {tfr3_metrics['macro_f1']:.4f}\n")
                f.write(f"    - Total   : {tfr3_metrics['total']}\n")
                f.write(f"    - Correct : {tfr3_metrics['correct']}\n")
                f.write(f"    - Confusion Matrix rows=GT, cols=Pred [real, generated, tampered]:\n")
                f.write(f"        {tfr3_metrics['confmat'][0].tolist()}\n")
                f.write(f"        {tfr3_metrics['confmat'][1].tolist()}\n")
                f.write(f"        {tfr3_metrics['confmat'][2].tolist()}\n")

                for name in TFR3_CLASSES:
                    m = tfr3_metrics["per_class"][name]
                    f.write(
                        f"    - {name:10s}: "
                        f"P={m['precision']:.4f}, R={m['recall']:.4f}, "
                        f"F1={m['f1']:.4f}, Support={m['support']}\n"
                    )
                f.write("\n")

            elif args.eval_cls and cls_total > 0:
                cls_acc = (cls_tp + cls_tn) / cls_total
                cls_p = cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) > 0 else 0.0
                cls_r = cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) > 0 else 0.0
                cls_f1 = 2 * cls_p * cls_r / (cls_p + cls_r) if (cls_p + cls_r) > 0 else 0.0

                f.write(f"[3] Binary Classification: tampered / non-tampered\n")
                f.write(f"    - Cls Acc : {cls_acc:.4f}\n")
                f.write(f"    - Cls F1  : {cls_f1:.4f}\n")
                f.write(f"    - Cls P   : {cls_p:.4f}\n")
                f.write(f"    - Cls R   : {cls_r:.4f}\n")
                f.write(f"    - TP/FP/TN/FN: {cls_tp}/{cls_fp}/{cls_tn}/{cls_fn}\n")
            f.write(f"{'='*50}\n")
            f.write(f"评估完成。\n")
        
        logger.info(f"✅ 评估报告已成功保存至: {report_path}")
    except Exception as e:
        logger.error(f"❌ 写入报告文件失败: {e}")

if __name__ == "__main__":
    main()

