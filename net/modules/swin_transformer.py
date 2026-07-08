import os
import sys
import torch
import torch.nn as nn
import logging

# ==========================================
# 🎯 修复导入路径：动态将 net/modules 加入系统环境
# 解决 InternVL 根目录下找不到 mmdet 的问题
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

try:
    # 优先尝试直接导入 (如果在 net/modules 目录下运行)
    from mmdet.models.backbones.swin import SwinTransformer
except ImportError:
    try:
        # 兼容备用路径 (如果在 ALTo-Doc 根目录下运行)
        from net.modules.mmdet.models.backbones.swin import SwinTransformer
    except ImportError:
        logging.error("🚨 致命错误: 找不到 mmdet 模块，SwinTransformer 无法加载！请检查路径。")
        SwinTransformer = None

class SwinConditionEncoder(nn.Module):
    def __init__(self, checkpoint_path, target_channels=256, use_layer_idx=2):
        """
        Args:
            checkpoint_path: 预训练权重路径
            target_channels: Decoder 期望的输入通道数 (通常为 256)
            use_layer_idx: 使用 Swin 输出的第几层特征。
                           Idx 2 (x3) -> Stride 16, Channel 384 (推荐，细节更丰富)
                           Idx 3 (x4) -> Stride 32, Channel 768
        """
        super().__init__()
        
        swin_cfg = dict(
            embed_dims=128,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            window_size=7,
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.,
            attn_drop_rate=0.,
            drop_path_rate=0.3,
            patch_norm=True,
            out_indices=(0, 1, 2, 3),
            with_cp=False,
            convert_weights=True
        )
        self.swin_backbone = SwinTransformer(**swin_cfg)
        
        # ==========================================
        # 🎯 纯净加载：剥离一切 dtype 强转，完全信任 PyTorch 原生生态
        # ==========================================
        if checkpoint_path and torch.cuda.is_available() and os.path.exists(checkpoint_path):
            logging.info(f"Loading Stage 1 Swin checkpoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            backbone_weights = {}
            state_dict = checkpoint.get('state_dict', checkpoint)
            for k, v in state_dict.items():
                if k.startswith('backbone.'):
                    backbone_weights[k[9:]] = v
                elif k in self.swin_backbone.state_dict():
                    backbone_weights[k] = v
            self.swin_backbone.load_state_dict(backbone_weights, strict=False)
        
        # 4. [全新]: 多尺度特征融合适配器
        self.use_layer_idx = use_layer_idx
        
        if use_layer_idx == 'fusion':
            # Swin-Base x4 的输出通道数是 1024
            self.up_x4 = nn.ConvTranspose2d(1024, 1024, kernel_size=2, stride=2)
            # 拼接后：x3 (512) + up_x4 (1024) = 1536
            self.adapter = nn.Sequential(
                nn.Conv2d(1536, 512, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(32, target_channels),
                nn.GELU(),
                nn.Conv2d(target_channels, target_channels, kernel_size=1)
            )
        elif use_layer_idx == 3:
            # 原有的单层 x4 逻辑 (备用)：768 -> 1024
            self.adapter = nn.Sequential(
                nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(32, target_channels),
                nn.GELU(),
                nn.Conv2d(target_channels, target_channels, kernel_size=1)
            )
        elif use_layer_idx == 2:
            # 原有的单层 x3 逻辑 (备用)：384 -> 512
            self.adapter = nn.Sequential(
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=1)
            )
        else:
            # Swin-Base 基础维度从 96 变为 128
            in_channels = 128 * (2 ** use_layer_idx)
            self.adapter = nn.Conv2d(in_channels, target_channels, kernel_size=1)
        

    # 强制整个前向传播置于 BFloat16 保护下
    def forward(self, x):
        self.swin_backbone.eval()
        with torch.no_grad():
            outs = self.swin_backbone(x)
        
        if self.use_layer_idx == 'fusion':
            x3 = outs[2] # [B, 384, 16, 16]
            x4 = outs[3] # [B, 768, 8, 8]
            
            # 将深层特征上采样
            x4_up = self.up_x4(x4) # -> [B, 384, 16, 16]
            
            # 在通道维度拼接
            concat_feat = torch.cat([x3, x4_up], dim=1) # -> [B, 768, 16, 16]
            
            # 融合并输出
            condition = self.adapter(concat_feat) # -> [B, 256, 16, 16]
        else:
            feature = outs[self.use_layer_idx]
            condition = self.adapter(feature)
            
        return condition
    
    def get_raw_multiscale_features(self, x):
        """提取多尺度金字塔特征，绕过adapter，供SwEI融合使用"""
        self.swin_backbone.eval()
        with torch.no_grad():
            outs = self.swin_backbone(x)
        return outs