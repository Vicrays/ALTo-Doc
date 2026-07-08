# copied and modified from https://github.com/bytedance/1d-tokenizer

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import einops
from einops.layers.torch import Rearrange
import random
import math
if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
    ATTENTION_MODE = 'flash'
else:
    try:
        import xformers
        import xformers.ops
        ATTENTION_MODE = 'xformers'
    except:
        ATTENTION_MODE = 'math'
# print(f'attention mode is {ATTENTION_MODE}')


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask=None):
        B, L, C = x.shape
        qkv = self.qkv(x)
        
        # [修改点 1]: 统一处理 Flash Attention 的 Bias
        # 如果传入了 attn_mask 且是浮点数，说明是 Bias，我们可能需要回退到 math 模式
        # 或者使用 PyTorch 2.0+ 的 scaled_dot_product_attention (自动处理)
        # 这里为了稳健，建议在使用 bias 时强制走 math 模式，或者使用支持 bias 的 kernel
        
        # 简化逻辑：如果 attn_mask 是 float (Bias)，我们强制使用 math 模式以确保正确相加
        use_math_attention = (ATTENTION_MODE == 'math') or (attn_mask is not None and attn_mask.dtype != torch.bool)
        
        
        # if ATTENTION_MODE == 'flash' and attn_mask is None:
        if ATTENTION_MODE == 'flash' and not use_math_attention:
            if attn_mask is None:
                qkv = einops.rearrange(qkv, 'B L (K H D) -> K B H L D', K=3, H=self.num_heads).float()
                q, k, v = qkv[0], qkv[1], qkv[2]  # B H L D
                x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                x = einops.rearrange(x, 'B H L D -> B L (H D)')
            else:
                # assert attn_mask.dtype == torch.bool
                qkv = einops.rearrange(qkv, 'B L (K H D) -> K B H L D', K=3, H=self.num_heads).float()
                q, k, v = qkv[0], qkv[1], qkv[2]  # B H L D
                x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                x = einops.rearrange(x, 'B H L D -> B L (H D)')
        elif ATTENTION_MODE == 'xformers' and not use_math_attention:
            qkv = einops.rearrange(qkv, 'B L (K H D) -> K B L H D', K=3, H=self.num_heads)
            q, k, v = qkv[0], qkv[1], qkv[2]  # B L H D
            x = xformers.ops.memory_efficient_attention(q, k, v)
            x = einops.rearrange(x, 'B L H D -> B L (H D)', H=self.num_heads)
        # elif ATTENTION_MODE == 'math':
        else:
            qkv = einops.rearrange(qkv, 'B L (K H D) -> K B H L D', K=3, H=self.num_heads)
            q, k, v = qkv[0], qkv[1], qkv[2]  # B H L D
            # 1. 计算 Attention Scores
            attn = (q @ k.transpose(-2, -1)) * self.scale
            
            # 2. [新增]: 注入 Heatmap Bias
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, L, C)
        # else:
        #     raise NotImplemented

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model,
            n_head,
            mlp_ratio = 4.0,
            act_layer = nn.GELU,
            norm_layer = nn.LayerNorm
        ):
        super().__init__()

        self.ln_1 = norm_layer(d_model)
        # self.attn = nn.MultiheadAttention(d_model, n_head)
        self.attn = Attention(d_model, num_heads=n_head, qkv_bias=True)
        # self.attn = Attention(d_model, n_head)
        self.mlp_ratio = mlp_ratio
        # optionally we can disable the FFN
        if mlp_ratio > 0:
            self.ln_2 = norm_layer(d_model)
            mlp_width = int(d_model * mlp_ratio)
            self.mlp = nn.Sequential(OrderedDict([
                ("c_fc", nn.Linear(d_model, mlp_width)),
                ("gelu", act_layer()),
                ("c_proj", nn.Linear(mlp_width, d_model))
            ]))
            # self.mlp = FeedForward(d_model, d_model*mlp_ratio)

    def forward(
            self,
            x: torch.Tensor,
            attn_mask: Optional[torch.Tensor] = None
    ):
        # if isinstance(self.attn, nn.MultiheadAttention):
        #     x_norm = self.ln_1(x)
        #     attn_output = self.attn(x_norm, x_norm, x_norm, need_weights=False, attn_mask=attn_mask)[0]
        # else:
        #     attn_output = self.attn(x=self.ln_1(x), attn_mask=attn_mask)
        x_norm = self.ln_1(x)
        attn_output = self.attn(x_norm, attn_mask=attn_mask)
        x = x + attn_output
        if self.mlp_ratio > 0:
            x = x + self.mlp(self.ln_2(x))
        return x


class FeedForward(nn.Module):
    def __init__(
            self,
            dim: int,
            hidden_dim: int,
            multiple_of: int = 32,
            ffn_dim_multiplier: Optional[float] = None,
    ):
        """
        Initialize the FeedForward module.

        Args:
            dim (int): Input dimension.
            hidden_dim (int): Hidden dimension of the feedforward layer.
            multiple_of (int): Value to ensure hidden dimension is a multiple of this value.
            ffn_dim_multiplier (float, optional): Custom multiplier for hidden dimension. Defaults to None.

        Attributes:
            w1 (ColumnParallelLinear): Linear transformation for the first layer.
            w2 (RowParallelLinear): Linear transformation for the second layer.
            w3 (ColumnParallelLinear): Linear transformation for the third layer.

        """
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        # custom dim factor multiplier
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        # self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class UViTBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, skip=False, use_checkpoint=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.use_checkpoint = use_checkpoint

    def forward(self, x, skip=None):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, skip)
        else:
            return self._forward(x, skip)

    def _forward(self, x, skip=None):
        if self.skip_linear is not None:
            x = self.skip_linear(torch.cat([x, skip], dim=-1))
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    

def _expand_token(token, batch_size: int):
    return token.unsqueeze(0).expand(batch_size, -1, -1)

class LengthEncoder(nn.Module):
    def __init__(
            self,
            width,
            use_random_not_adaptive=False,
            use_tlp_guided_length=False,
            tlp_guided_left=12,
            tlp_guided_right=4):
        super().__init__()
        self.width = width
        self.scale = width ** -0.5
        self.fc1 = nn.Linear(width, width, bias=True)
        self.fc2 = nn.Linear(width, width, bias=True)
        self.fc3 = nn.Linear(width, width, bias=True)
        self.use_random_not_adaptive = use_random_not_adaptive
        self.use_tlp_guided_length = use_tlp_guided_length
        self.tlp_guided_left = tlp_guided_left
        self.tlp_guided_right = tlp_guided_right
    def forward(self, x, q):  # x:         
        L=x.shape[1]
        lengths = torch.arange(L, device=x.device)  # [L]
        value = self.fc1(x)  # [N, L, D]
        gate = torch.sigmoid(self.fc2(x))  # [N, L, D]
        k = value * gate  # [N, L, D]
        q = self.fc3(q)  # [N, 1, D]

        # attn_logits = (torch.matmul(q, k.transpose(-1, -2)) / self.scale).squeeze(1)  # [N, 1, L]
        # attn_probs = F.softmax(attn_logits, dim=-1).squeeze(1)  # [N, L]
        # =======================================================
        # [修复点 2] 核心防爆点：强制隔离 AMP，在 FP32 下计算长度注意力
        # =======================================================
        with torch.amp.autocast('cuda', enabled=False):
            attn_logits = (torch.matmul(q.float(), k.float().transpose(-1, -2)) / self.scale).squeeze(1)  # [N, L]
            attn_probs = F.softmax(attn_logits, dim=-1)  # [N, L]

        length_loss = torch.mul(lengths/L, attn_probs).sum(dim=-1)

        hard_probs = torch.ceil(torch.clamp(length_loss*L, min=0, max=lengths[-1])).long()
        length_loss = length_loss.mean()
        
        one_hot = torch.zeros_like(attn_probs, dtype=torch.float32)  # [N, L]
        one_hot.scatter_(-1, hard_probs.unsqueeze(-1), 1)  # [N, L]
        # Straight-through estimator for backpropagation through argmax
        probs = one_hot + attn_probs - attn_probs.detach()  # [N, L]
        
        # 转回混合精度以对齐后续计算
        probs = probs.to(x.dtype)
        # one_hot = torch.zeros_like(attn_probs)  # [N, L]
        # one_hot.scatter_(-1, hard_probs.unsqueeze(-1), 1)  # [N, L]
        # # Straight-through estimator for backpropagation through argmax
        # probs = one_hot + attn_probs - attn_probs.detach()  # [N, L]

        if self.use_random_not_adaptive:
            probs = random_onehot_with_distribution(x.shape[0], L, device=x.device)
            # current_pred = torch.argmax(probs.detach(), dim=-1) + 1
            # min_len = torch.clamp(current_pred - 12, min=1)
            # # min_len = 1
            # max_len = torch.clamp(current_pred + 4, max=L)
            # # 在动态范围内生成随机目标
            # rand_offset = torch.rand(x.shape[0], device=x.device)
            # target_lengths = min_len + (rand_offset * (max_len - min_len + 1)).long()
            # # 双重保险
            # target_lengths = torch.clamp(target_lengths, min=1, max=L)
            # # 生成新的 One-Hot Mask
            # target_indices = target_lengths - 1
            # new_probs = torch.zeros_like(probs)
            # new_probs.scatter_(-1, target_indices.unsqueeze(-1), 1.0)
            # # # 替换原本的 probs
            # # # probs = new_probs.detach() - attn_probs.detach() + attn_probs
            # probs = new_probs

        if (not self.use_random_not_adaptive) and self.use_tlp_guided_length:
            current_pred = torch.argmax(probs.detach(), dim=-1) + 1
            min_len = torch.clamp(current_pred - int(self.tlp_guided_left), min=1)
            max_len = torch.clamp(current_pred + int(self.tlp_guided_right), max=L)
            span = (max_len - min_len + 1).clamp(min=1)
            rand_offset = torch.floor(torch.rand(x.shape[0], device=x.device) * span.float()).long()
            target_lengths = torch.clamp(min_len + rand_offset, min=1, max=L)
            target_indices = target_lengths - 1
            guided_probs = torch.zeros_like(probs)
            guided_probs.scatter_(-1, target_indices.unsqueeze(-1), 1.0)
            probs = guided_probs

        length_to_keep = torch.argmax(probs, dim=-1)+1

        probs = torch.cat([torch.zeros_like(probs[:,:1]), probs[:,:-1].cumsum(dim=-1)], dim=1)  # [N, L] 累积前n-1个概率
        probs = 1 - probs 

        return probs, length_loss, length_to_keep
    
class TiTokEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.image_size = config.dataset.preprocessing.crop_size 
        self.patch_size = config.model.vq_model.vit_enc_patch_size
        self.grid_size = self.image_size // self.patch_size
        self.model_size = config.model.vq_model.vit_enc_model_size
        self.num_latent_tokens = config.model.vq_model.num_latent_tokens
        self.token_size = config.model.vq_model.token_size

        if config.model.vq_model.get("quantize_mode", "vq") == "vae":
            self.token_size = self.token_size * 2 # needs to split into mean and std

        self.is_legacy = config.model.vq_model.get("is_legacy", True)
        self.use_heat_guidance = config.model.get("use_heat_guidance", True)

        # [新增]: 可学习的 Bias 缩放系数
        # 初始化为 0，确保训练开始时完全等同于原始 ALTo，保证加载权重无误
        self.heatmap_scale = nn.Parameter(torch.zeros(1))
        
        self.width = {
                "small": 512,
                "base": 768,
                "large": 1024,
                "xlarge": 1024,
            }[self.model_size]
        self.num_layers = {
                "small": 8,
                "base": 12,
                "large": 24,
                "xlarge": 32,
            }[self.model_size]
        self.num_heads = {
                "small": 8,
                "base": 12,
                "large": 16,
                "xlarge": 16,
            }[self.model_size]
        
        self.patch_embed = nn.Conv2d(
            in_channels=3, out_channels=self.width,
              kernel_size=self.patch_size, stride=self.patch_size, bias=True)
        
        scale = self.width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(1, self.width))
        self.positional_embedding = nn.Parameter(
                scale * torch.randn(self.grid_size ** 2 + 1, self.width))
        self.latent_token_positional_embedding = nn.Parameter(
            scale * torch.randn(self.num_latent_tokens, self.width))

        self.ln_pre = nn.LayerNorm(self.width)
        self.transformer = nn.ModuleList()
        for i in range(self.num_layers):
            self.transformer.append(ResidualAttentionBlock(
                self.width, self.num_heads, mlp_ratio=4.0
            ))
        self.ln_post = nn.LayerNorm(self.width)
        self.conv_out = nn.Conv2d(self.width, self.token_size, kernel_size=1, bias=True)
        self.length_encoder = LengthEncoder(
            self.width,
            use_random_not_adaptive=config.model.get("use_random_not_adaptive", False),
            use_tlp_guided_length=config.model.get("use_tlp_guided_length", False),
            tlp_guided_left=config.model.get("tlp_guided_left", 12),
            tlp_guided_right=config.model.get("tlp_guided_right", 4),
        )
        
        self.num_image_tokens = 1 + self.grid_size ** 2
        self.num_tokens = 1 + self.grid_size ** 2 + self.num_latent_tokens
        attn_mask = torch.zeros((self.num_tokens, self.num_tokens), dtype=torch.int,requires_grad=False)
        for i in range(self.num_tokens):
            attn_mask[i, max(self.num_image_tokens, i+1):] = 1
        self.register_buffer("attn_mask", attn_mask.bool())

    # [新增函数]: 处理 Heatmap 生成 Bias 矩阵
    def compute_attention_bias(self, heatmap, total_tokens, target_dtype, target_device):
        """
        heatmap: [B, 1, H, W] (输入的 Mask)
        total_tokens: Transformer 的总 Token 数 (包含 CLS 和 Latent)
        """
        if heatmap is None or not self.use_heat_guidance:
            return None
        B = heatmap.shape[0]
        # 1. 强制转入 FP32 沙盒进行池化，防止隐式精度提升导致报错
        heatmap_f32 = heatmap.to(torch.float32)
        # 1. 下采样 Heatmap 到 Patch Grid 尺寸 (16x16)
        # 假设 patch_size=16, grid_size=16
        # heatmap_small = F.avg_pool2d(heatmap, kernel_size=self.patch_size, stride=self.patch_size) # [B, 1, 16, 16]
        avg_map = F.avg_pool2d(heatmap_f32, kernel_size=self.patch_size, stride=self.patch_size)
        max_map = F.max_pool2d(heatmap_f32, kernel_size=self.patch_size, stride=self.patch_size)
        heatmap_small = 0.5 * max_map + 0.5 * avg_map

        # 2. 计算完毕后立即转回目标主干数据类型 (BF16)
        heatmap_small = heatmap_small.to(target_dtype)
        heatmap_flat = heatmap_small.flatten(2)
        # CLS 和 Latent 部分为 0 (无额外偏置)
        # 3. 封杀裸调算子：显式指定 device 和 dtype，防止生成 Float32
        prefix = torch.zeros((B, 1, 1), device=target_device, dtype=target_dtype) 
        suffix = torch.zeros((B, 1, self.num_latent_tokens), device=target_device, dtype=target_dtype) 
        
        bias_seq = torch.cat([prefix, heatmap_flat, suffix], dim=2) 
        bias_seq = bias_seq * self.heatmap_scale.to(target_dtype)
        
        # 5. 扩展为 Attention Mask [B, 1, 1, Total_Len] -> 会广播到 [B, H, L, L]
        # 我们加在最后一维，意味着改变 Key 的权重 (Attention to Where)
        return bias_seq.unsqueeze(1)

    # def forward(self, pixel_values, latent_tokens):
    def forward(self, pixel_values, latent_tokens, heatmap=None):
        batch_size = pixel_values.shape[0]
        x = pixel_values#torch.Size([2, 3, 256, 256])
        x = self.patch_embed(x)#torch.Size([2, 1024, 16, 16])
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1) # shape = [*, grid ** 2, width]#torch.Size([2, 256,1024])
        # class embeddings and positional embeddings
        x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype) # shape = [*, grid ** 2 + 1, width] torch.Size([2, 257, 1024])
        

        latent_tokens = _expand_token(latent_tokens, x.shape[0]).to(x.dtype) # torch.Size([2, 32, 1024])
        latent_tokens = latent_tokens + self.latent_token_positional_embedding.to(x.dtype)
        x = torch.cat([x, latent_tokens], dim=1)

        # 提取当前主干数据流的绝对物理属性
        current_dtype = x.dtype
        current_device = x.device
        
        x = self.ln_pre(x)
        # x = x.permute(1, 0, 2)  # NLD -> LND
        # 传入 dtype 和 device
        attn_bias = self.compute_attention_bias(heatmap, self.num_tokens, current_dtype, current_device)
        
        for i in range(self.num_layers):
            x = self.transformer[i](x, attn_mask=attn_bias)
        # x = x.permute(1, 0, 2)  # LND -> NLD
        
        latent_tokens = x[:, 1+self.grid_size**2:]
        latent_tokens = self.ln_post(latent_tokens)

        cls_token = self.ln_post(x[:, :1])
        length_probs,length_loss,length_to_keep = self.length_encoder(latent_tokens, cls_token)
        # fake 2D shape
        if self.is_legacy:
            latent_tokens = latent_tokens.reshape(batch_size, self.width, self.num_latent_tokens, 1)
        else:
            # Fix legacy problem.
            latent_tokens = latent_tokens.reshape(batch_size, self.num_latent_tokens, self.width, 1).permute(0, 2, 1, 3)
        latent_tokens = self.conv_out(latent_tokens)
        latent_tokens = latent_tokens.reshape(batch_size, self.token_size, 1, self.num_latent_tokens)
        return latent_tokens, length_probs, length_loss, length_to_keep
    

class TiTokDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.image_size = config.dataset.preprocessing.crop_size
        self.patch_size = config.model.vq_model.vit_dec_patch_size
        self.grid_size = self.image_size // self.patch_size
        self.model_size = config.model.vq_model.vit_dec_model_size
        self.num_latent_tokens = config.model.vq_model.num_latent_tokens
        self.token_size = config.model.vq_model.token_size
        self.is_legacy = config.model.vq_model.get("is_legacy", True)
        self.width = {
                "small": 512,
                "base": 768,
                "large": 1024,
                "xlarge": 1024,
            }[self.model_size]
        self.num_layers = {
                "small": 8,
                "base": 12,
                "large": 24,
                "xlarge": 32,
            }[self.model_size]
        self.num_heads = {
                "small": 8,
                "base": 12,
                "large": 16,
                "xlarge": 16,
            }[self.model_size]

        self.decoder_embed = nn.Linear(
            self.token_size, self.width, bias=True)
        scale = self.width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(1, self.width))
        self.positional_embedding = nn.Parameter(
                scale * torch.randn(self.grid_size ** 2 + 1, self.width))
        # add mask token and query pos embed
        self.mask_token = nn.Parameter(scale * torch.randn(1, 1, self.width))
        self.latent_token_positional_embedding = nn.Parameter(
            scale * torch.randn(self.num_latent_tokens, self.width))
        self.ln_pre = nn.LayerNorm(self.width)
        self.transformer = nn.ModuleList()
        for i in range(self.num_layers):
            self.transformer.append(ResidualAttentionBlock(
                self.width, self.num_heads, mlp_ratio=4.0
            ))
        self.ln_post = nn.LayerNorm(self.width)

        if self.is_legacy:
            self.ffn = nn.Sequential(
                nn.Conv2d(self.width, 2 * self.width, 1, padding=0, bias=True),
                nn.Tanh(),
                nn.Conv2d(2 * self.width, 1024, 1, padding=0, bias=True),
            )
            self.conv_out = nn.Identity()
        else:
            # Directly predicting RGB pixels
            self.ffn = nn.Sequential(
                nn.Conv2d(self.width, self.patch_size * self.patch_size * 3, 1, padding=0, bias=True),
                Rearrange('b (p1 p2 c) h w -> b c (h p1) (w p2)',
                    p1 = self.patch_size, p2 = self.patch_size),)
            self.conv_out = nn.Conv2d(3, 3, 3, padding=1, bias=True)
        
        self.enable_vae_condition = config.model.vq_model.get("enable_vae_condition", True) and config.model.get("use_expert_condition", True)
        self.use_swin_condition = config.model.vq_model.get("use_swin_condition", False)
        self.use_segformer_condition = config.model.vq_model.get("use_segformer_condition", False)
        self.use_ffdn_condition = config.model.vq_model.get("use_ffdn_condition", False)
        self.use_expert_condition = config.model.get("use_expert_condition", True) and (
            self.use_swin_condition or self.use_segformer_condition or self.use_ffdn_condition
        )

        if self.enable_vae_condition:
            self.vae_in_channels = config.model.vq_model.get("vae_in_channels", 256)
            if self.use_expert_condition:
                self.spatial_mapper = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))
            else:
                self.spatial_mapper = nn.Conv2d(256, 256, kernel_size=4, stride=4, padding=0)

            self.vae_project = nn.Sequential(
                nn.Linear(self.vae_in_channels, self.width),
    )
        # self.use_swin_condition = config.model.vq_model.get("use_swin_condition", False)
        # if self.enable_vae_condition:
        #     # Default input channels for image_embedding, can be updated in forward
        #     self.vae_in_channels = config.model.vq_model.get("vae_in_channels", 256)
        #     if self.use_swin_condition:
        #         # AdaptiveAvgPool2d 是最安全、最鲁棒的做法
        #         self.spatial_mapper = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))
        #     else:
        #         # 原 SAM 逻辑
        #         self.spatial_mapper = nn.Conv2d(256, 256, kernel_size=4, stride=4, padding=0)
            # Add a spatial mapping layer to reduce token count from 4096 to grid_size**2
            # self.spatial_mapper = nn.Linear(64*64, self.grid_size**2)
            # self.spatial_mapper = nn.Conv2d(256, 256, kernel_size=4, stride=4, padding=0)
            self.vae_project = nn.Sequential(
                nn.Linear(self.vae_in_channels, self.width),
                # nn.LayerNorm(self.width),
            )
    
    def random_mask_tail_tokens(self, x, gamma=4, bs_no_image=None, test_length=32):
        batch_size, seq_len, _ = x.shape
        length_probabilities = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 
                                            1, 1, 1, 1, 1, 1, 1, 1, 
                                            1, 1, 1, 1, 1, 1, 1, 1, 
                                            1, 1, 1, 1, 1, 1, 1, 1], device=x.device,dtype=torch.float)


        length_probabilities[test_length:] = 0
        length_probabilities /= length_probabilities.sum()
        length_probabilities = length_probabilities.clamp(min=1e-4)
        # print(f"length_probabilities: {length_probabilities}")

        # Randomly choose a length to keep for each sample in the batch
        lengths_to_keep = torch.multinomial(length_probabilities, batch_size, replacement=True) #range in [0, seq_len-1]
        # Clamp the length for samples without image embedding to a maximum index of 15
        # lengths_to_keep[:bs_no_image] = torch.clamp(lengths_to_keep[:bs_no_image], min=15)
        # lengths_to_keep = lengths_to_keep.clamp(min=1)
        # print(f"lengths_to_keep: {lengths_to_keep}")

        # Create a mask for each sample
        mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len) <= lengths_to_keep.unsqueeze(1)
        mask = mask.detach()

        x = x * mask.unsqueeze(-1)
        return x, lengths_to_keep.to(x.device)+1

    def forward(self, z_quantized, pixel_decoder=None, **kwargs):
        random_length = kwargs.get("random_length", True)
        test_length = kwargs.get("test_length", 16)
        image_embedding = kwargs.get("image_embedding", None) 
        use_vae = kwargs.get("use_vae", True)
        select_vae_info_inject = kwargs.get("select_vae_info_inject", True)
        tune_decoder = kwargs.get("tune_decoder", False)
        lengths_to_keep = kwargs.get("lengths_to_keep", None)
        N, C, H, W = z_quantized.shape
        assert H == 1 and W <= self.num_latent_tokens, f"{H}, {W}, {self.num_latent_tokens}"
        x = z_quantized.reshape(N, C*H, W).permute(0, 2, 1) # NLD
        x = self.decoder_embed(x)
        bs_no_image = 0
        
        # 增加这一行初始化，防止 UnboundLocalError
        image_tokens = None
        
        if image_embedding is not None:
            # [b, 256, 64, 64] -> [b, 256, 4096]
            # image_embedding = image_embedding.flatten(2)  # shape: [b, 256, 4096]
            # image_embedding = self.spatial_mapper(image_embedding)  # shape: [b, 256, grid_size**2]
            # [b, 256, 64, 64] -> [b, 256, 16, 16]
            image_embedding = self.spatial_mapper(image_embedding)
            image_embedding = image_embedding.flatten(2)
            image_embedding = image_embedding.permute(0, 2, 1)
            image_tokens = self.vae_project(image_embedding)  # shape: [b, grid_size**2, width]
            lengths_to_keep = torch.tensor([test_length]*N, device=x.device)

        # Padding to 32 tokens
        if x.shape[1] < self.num_latent_tokens:
            x = torch.cat([
                x, 
                torch.zeros(N, self.num_latent_tokens-x.shape[1], self.width, device=x.device, dtype=x.dtype)
            ], dim=1)
        
        # Add positional embeddings
        mask_tokens = self.mask_token.repeat(N, self.grid_size**2, 1).to(x.dtype)
        if image_tokens is not None:
            # Add conditional information to mask tokens 
            if use_vae:
                # image_tokens[bs_no_image//2:bs_no_image//2+bs_no_image,:,:] = 0
                # image_tokens[bs_no_image//2+bs_no_image:,:,:] = 0
                # lengths_to_keep[:bs_no_image//2+bs_no_image] += 100
                # image_tokens[:2,:,:] = 0
                # lengths_to_keep[2:] += 100
                mask_tokens = mask_tokens + image_tokens
                # if select_vae_info_inject:
                #     mask_tokens = mask_tokens + image_tokens
                # else:
                #     if random.random() < 0.5:
                #         mask_tokens = mask_tokens + image_tokens*0
                #     else:
                #         mask_tokens = mask_tokens + image_tokens
            else:
                mask_tokens = mask_tokens + image_tokens*0
            
        mask_tokens = torch.cat([
            _expand_token(self.class_embedding, N).to(mask_tokens.dtype),
            mask_tokens
        ], dim=1)
        mask_tokens = mask_tokens + self.positional_embedding.to(mask_tokens.dtype)
        x = x + self.latent_token_positional_embedding[:self.num_latent_tokens]
        x = torch.cat([mask_tokens, x], dim=1)
        
        # Forward through transformer
        x = self.ln_pre(x)
        # x = x.permute(1, 0, 2)  # NLD -> LND
        for i in range(self.num_layers):
            x = self.transformer[i](x)
        # x = x.permute(1, 0, 2)  # LND -> NLD
        x = x[:, 1:1+self.grid_size**2] # remove cls embed
        x = self.ln_post(x)
        
        # Process through final layers
        x = x.permute(0, 2, 1).reshape(N, self.width, self.grid_size, self.grid_size)
        x = self.ffn(x.contiguous()) #torch.Size([2, 1024, 16, 16])
        x = self.conv_out(x) # torch.Size([2, 1024, 16, 16])

        if pixel_decoder is not None:
            x = pixel_decoder(x) 
        return x, lengths_to_keep #x torch.Size([2, 3, 256, 256])

def randomly_shift_onehot(one_hot_tensor, max_shift=None):
    """
    Randomly shifts the position of 1s in a one-hot tensor to later positions.
    
    Args:
        one_hot_tensor: A tensor of shape [N, L] with one-hot encoding
        max_shift: Maximum number of positions to shift (default: up to end of sequence)
    
    Returns:
        Shifted one-hot tensor of same shape [N, L]
    """
    N, L = one_hot_tensor.shape
    
    # Find the current positions of 1s
    indices = torch.argmax(one_hot_tensor, dim=1)  # [N]
    
    # Determine maximum possible shift for each sample
    if max_shift is None:
        max_possible_shift = L - 1 - indices  # How far each 1 can be shifted
    else:
        max_possible_shift = torch.minimum(max_shift * torch.ones_like(indices), L - 1 - indices)
    
    # Generate random shifts (between 1 and max_possible_shift)
    # We add 1 because we want at least 1 position of shift
    random_shifts = torch.zeros_like(indices)
    for i in range(N):
        if max_possible_shift[i] > 0:
            random_shifts[i] = torch.randint(1, max_possible_shift[i] + 1, (1,), device=one_hot_tensor.device).item()
    
    # Calculate new positions
    new_indices = indices + random_shifts
    
    # Create new one-hot tensor
    new_one_hot = torch.zeros_like(one_hot_tensor)
    for i in range(N):
        if new_indices[i] < L:  # Safety check
            new_one_hot[i, new_indices[i]] = 1
    
    return new_one_hot

def random_onehot_with_distribution(batch_size, length, probabilities=None, device=None):
    """
    基于给定概率分布生成随机的 one-hot 向量
    
    Args:
        batch_size: 批量大小
        length: one-hot 向量的长度
        probabilities: 形状为 [length] 的概率分布，如果为 None 则使用均匀分布
        device: 张量所在设备
    """
    if probabilities is None:
        probabilities = torch.ones(length, device=device, dtype=torch.float32)
    else:
        probabilities = probabilities.to(device)
    
    # 基于概率分布采样位置
    indices = torch.multinomial(probabilities, batch_size, replacement=True)
    
    # 创建全零张量
    one_hot = torch.zeros(batch_size, length, device=device, dtype=probabilities.dtype if probabilities is not None else torch.float32)
    
    # 在选定位置设置为 1
    one_hot.scatter_(1, indices.unsqueeze(1), 1)
    
    return one_hot
