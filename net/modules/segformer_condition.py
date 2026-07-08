import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegFormerConditionEncoder(nn.Module):
    """
    Stage1 SegFormer condition encoder.

    It replaces SwinConditionEncoder and returns the same kind of condition:
        [B, target_channels, H, W]

    Default:
        stage3: [B, 320, H/16, W/16]
        stage4: [B, 512, H/32, W/32]
        fuse -> [B, 256, H/16, W/16]

    TiTokDecoder will further use AdaptiveAvgPool2d(grid_size, grid_size),
    so the exact spatial size can be 16x16 or 32x32 as long as channel=256.
    """

    def __init__(
        self,
        config_path,
        checkpoint_path=None,
        target_channels=256,
        use_layer_idx="fusion",
        run_in_fp32=True,
        auto_normalize=True,
    ):
        super().__init__()

        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.target_channels = target_channels
        self.use_layer_idx = use_layer_idx
        self.run_in_fp32 = run_in_fp32
        self.auto_normalize = auto_normalize
        self._debug_printed = False

        try:
            from mmengine.config import Config
            from mmseg.apis import init_model

            cfg = Config.fromfile(config_path)

            # 只用 backbone，避免自定义 loss registry 影响构建。
            try:
                if hasattr(cfg.model, "decode_head") and "loss_decode" in cfg.model.decode_head:
                    cfg.model.decode_head.loss_decode = dict(
                        type="CrossEntropyLoss",
                        use_sigmoid=False,
                        loss_weight=1.0,
                    )
            except Exception:
                pass

            model = init_model(cfg, checkpoint_path, device="cpu")
            self.backbone = model.backbone
            del model

            self.backbone.float()
            logging.info(f"✅ SegFormerConditionEncoder loaded: {checkpoint_path}")

        except Exception as e:
            logging.error(f"❌ Failed to initialize SegFormerConditionEncoder: {e}")
            raise e

        # SegFormer-B2 stage3=320, stage4=512.
        if use_layer_idx == "fusion":
            self.up_x4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.adapter = nn.Sequential(
                nn.Conv2d(320 + 512, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, target_channels),
                nn.GELU(),
                nn.Conv2d(target_channels, target_channels, kernel_size=1),
            )
        elif use_layer_idx == 2:
            self.adapter = nn.Sequential(
                nn.Conv2d(320, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=1),
            )
        elif use_layer_idx == 3:
            self.adapter = nn.Sequential(
                nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, target_channels),
                nn.GELU(),
                nn.Conv2d(target_channels, target_channels, kernel_size=1),
            )
        else:
            raise ValueError(f"Unsupported use_layer_idx for SegFormer: {use_layer_idx}")

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _force_backbone_fp32(self):
        if not self.run_in_fp32:
            return
        self.backbone.to(dtype=torch.float32)

    def _normalize_input(self, x):
        """
        x should be [B,3,H,W].

        This function tries to be robust:
          - [0,255] -> /255 -> ImageNet normalize
          - [0,1]   -> ImageNet normalize
          - [-1,1]  -> (x+1)/2 -> ImageNet normalize
          - already standardized tensor is left as-is only if range is very unusual
        """
        x = x.float()

        x_min = float(x.detach().min())
        x_max = float(x.detach().max())

        if x_max > 2.0:
            x = x / 255.0
        elif x_min < -0.2 and x_max <= 1.2:
            x = (x + 1.0) / 2.0

        x = x.clamp(0.0, 1.0)
        mean = self.mean.to(device=x.device, dtype=torch.float32)
        std = self.std.to(device=x.device, dtype=torch.float32)
        x = (x - mean) / std
        return x

    def _pad_to_32(self, x):
        h, w = x.shape[-2:]
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0)
        return x.contiguous()

    def _sanitize(self, x, name):
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x.clamp(-1e4, 1e4)
        if not torch.isfinite(x).all():
            logging.warning(f"⚠️ SegFormerConditionEncoder {name} still has non-finite values.")
            x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        return x

    def forward(self, x):
        """
        Args:
            x: image_src tensor, expected [B,3,H,W].
        Returns:
            condition: [B, target_channels, H/16, W/16] roughly.
        """
        device = next(self.backbone.parameters()).device
        x = x.to(device=device)

        if self.auto_normalize:
            x = self._normalize_input(x)
        else:
            x = x.float()

        x = self._pad_to_32(x)

        self._force_backbone_fp32()
        self.backbone.eval()

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                outs = self.backbone(x.float())

        x3 = outs[2].float()
        x4 = outs[3].float()

        x3 = self._sanitize(x3, "stage3")
        x4 = self._sanitize(x4, "stage4")

        if self.use_layer_idx == "fusion":
            x4_up = F.interpolate(x4, size=x3.shape[-2:], mode="bilinear", align_corners=False)
            feat = torch.cat([x3, x4_up], dim=1)
            condition = self.adapter(feat)
        elif self.use_layer_idx == 2:
            condition = self.adapter(x3)
        elif self.use_layer_idx == 3:
            condition = self.adapter(x4)
        else:
            raise ValueError(self.use_layer_idx)

        condition = self._sanitize(condition.float(), "condition")

        # Adapter 跟随自身 dtype；输出交给 decoder 前，转回 adapter 参数 dtype。
        out_dtype = next(self.adapter.parameters()).dtype
        condition = condition.to(dtype=out_dtype)

        if not self._debug_printed:
            logging.info(
                f"🔎 SegFormerConditionEncoder: input={tuple(x.shape)}, "
                f"x3={tuple(x3.shape)}, x4={tuple(x4.shape)}, "
                f"condition={tuple(condition.shape)}, condition_dtype={condition.dtype}"
            )
            self._debug_printed = True

        return condition
