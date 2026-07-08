import copy
import logging
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class FFDNConditionEncoder(nn.Module):
    """FFDN condition encoder for ALTo reconstructor.

    Input is the existing reconstructor image tensor [B,3,H,W]. The encoder
    builds FFDN-style x/dct/qtb inputs, runs the MMSeg FFDN backbone, and maps
    stage3/stage4 features to [B, target_channels, H', W'].
    """

    def __init__(
        self,
        config_path,
        checkpoint_path=None,
        target_channels=256,
        use_layer_idx="fusion",
        run_in_fp32=True,
        jpeg_quality=75,
        jpeg_quality_min=None,
        jpeg_quality_max=None,
        random_quality_train=True,
        resize_to=512,
        mimic_mmseg_bgr=True,
        auto_normalize=True,
    ):
        super().__init__()
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.target_channels = target_channels
        self.use_layer_idx = use_layer_idx
        self.run_in_fp32 = run_in_fp32
        self.jpeg_quality = int(jpeg_quality)
        self.jpeg_quality_min = int(jpeg_quality_min) if jpeg_quality_min is not None else self.jpeg_quality
        self.jpeg_quality_max = int(jpeg_quality_max) if jpeg_quality_max is not None else self.jpeg_quality
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"Invalid jpeg_quality: {self.jpeg_quality}")
        if not (1 <= self.jpeg_quality_min <= self.jpeg_quality_max <= 100):
            raise ValueError(
                f"Invalid jpeg quality range: {self.jpeg_quality_min}-{self.jpeg_quality_max}"
            )
        self.random_quality_train = bool(random_quality_train)
        self.resize_to = int(resize_to) if resize_to is not None else 0
        self.mimic_mmseg_bgr = bool(mimic_mmseg_bgr)
        self.auto_normalize = bool(auto_normalize)
        self._debug_printed = False

        old_default_dtype = torch.get_default_dtype()
        try:
            from mmengine.config import Config
            from mmseg.apis import init_model

            cfg = Config.fromfile(config_path)
            self.cfg = cfg
            torch.set_default_dtype(torch.float32)
            model = init_model(cfg, checkpoint_path, device="cpu")
            self.backbone = model.backbone
            del model

            data_preprocessor = getattr(cfg, "data_preprocessor", {})
            self.channel_conversion = bool(
                data_preprocessor.get("bgr_to_rgb", False)
                or data_preprocessor.get("rgb_to_bgr", False)
            )
            mean = data_preprocessor.get("mean", [123.675, 116.28, 103.53])
            std = data_preprocessor.get("std", [58.395, 57.12, 57.375])
            logging.info(f"FFDNConditionEncoder loaded: {checkpoint_path}")
        except Exception as e:
            logging.error(f"Failed to initialize FFDNConditionEncoder: {e}")
            raise e
        finally:
            torch.set_default_dtype(old_default_dtype)

        if use_layer_idx == "fusion":
            self.adapter = nn.Sequential(
                nn.Conv2d(512 + 1024, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, target_channels),
                nn.GELU(),
                nn.Conv2d(target_channels, target_channels, kernel_size=1),
            )
        elif use_layer_idx == 2:
            self.adapter = nn.Sequential(
                nn.Conv2d(512, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=1),
            )
        elif use_layer_idx == 3:
            self.adapter = nn.Sequential(
                nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2),
                nn.GroupNorm(32, 512),
                nn.GELU(),
                nn.Conv2d(512, target_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, target_channels),
                nn.GELU(),
                nn.Conv2d(target_channels, target_channels, kernel_size=1),
            )
        else:
            raise ValueError(f"Unsupported use_layer_idx for FFDN: {use_layer_idx}")

        self.register_buffer(
            "mean",
            torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        if self.run_in_fp32:
            self._force_backbone_fp32()

    def _force_backbone_fp32(self):
        if self.run_in_fp32:
            self.backbone.to(dtype=torch.float32)

    def _tensor_to_uint8_rgb(self, x):
        x = x.detach().float().cpu()
        if x.max() > 2.0:
            x = x / 255.0
        elif float(x.min()) < -0.2 and float(x.max()) <= 1.2:
            x = (x + 1.0) / 2.0
        x = x.clamp(0.0, 1.0)
        arr = (x.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
        return arr

    def _sample_jpeg_quality(self):
        if self.training and self.random_quality_train:
            return random.randint(self.jpeg_quality_min, self.jpeg_quality_max)
        return self.jpeg_quality

    def _build_one_input(self, image_tensor, device):
        import jpegio
        import numpy as np
        import six
        from PIL import Image

        arr_rgb = self._tensor_to_uint8_rgb(image_tensor)
        image = Image.fromarray(arr_rgb).convert("RGB")
        try:
            if self.resize_to and self.resize_to > 0:
                resized = image.resize((self.resize_to, self.resize_to), Image.BICUBIC)
                image.close()
                image = resized
            arr_rgb = np.array(image)
        finally:
            image.close()
        if self.mimic_mmseg_bgr:
            arr_for_jpeg = arr_rgb[:, :, ::-1].copy()
        else:
            arr_for_jpeg = arr_rgb

        jpeg_quality = self._sample_jpeg_quality()
        buffer = six.BytesIO()
        jpeg_image = Image.fromarray(arr_for_jpeg)
        try:
            jpeg_image.save(buffer, format="JPEG", quality=jpeg_quality)
            jpeg_bytes = buffer.getvalue()
        finally:
            jpeg_image.close()
            buffer.close()

        jpeg_buffer = six.BytesIO(jpeg_bytes)
        try:
            with Image.open(jpeg_buffer) as im_jpeg:
                img_np = np.array(im_jpeg.convert("RGB"))
        finally:
            jpeg_buffer.close()

        jpg = jpegio.read(jpeg_bytes)
        dct = copy.deepcopy(jpg.coef_arrays[0])
        qtb = copy.deepcopy(jpg.quant_tables[0]).astype(np.uint8)
        del jpg
        x = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float()
        if self.channel_conversion and x.shape[1] == 3:
            x = x[:, [2, 1, 0], ...]

        x = x.to(device=device, dtype=torch.float32)
        x = (x - self.mean.to(device=device)) / self.std.to(device=device)

        dct = np.clip(np.abs(dct), 0, 20).astype(np.int64)
        qtb = np.expand_dims(np.clip(qtb, 0, 63).astype(np.int64), 0)
        dct = torch.from_numpy(dct).unsqueeze(0).to(device=device, dtype=torch.long)
        qtb = torch.from_numpy(qtb).unsqueeze(0).to(device=device, dtype=torch.long)
        return x.contiguous(), dct.contiguous(), qtb.contiguous()

    def _build_batch_inputs(self, x, device):
        xs, dcts, qtbs = [], [], []
        for i in range(x.shape[0]):
            one_x, one_dct, one_qtb = self._build_one_input(x[i], device=device)
            xs.append(one_x)
            dcts.append(one_dct)
            qtbs.append(one_qtb)
        return {
            "x": torch.cat(xs, dim=0),
            "dct": torch.cat(dcts, dim=0),
            "qtb": torch.cat(qtbs, dim=0),
        }

    def _sanitize(self, x, name):
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x.clamp(-1e4, 1e4)
        if not torch.isfinite(x).all():
            logging.warning(f"FFDNConditionEncoder {name} still has non-finite values.")
            x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        return x

    def forward(self, x):
        device = next(self.backbone.parameters()).device
        x = x.to(device=device)
        inputs = self._build_batch_inputs(x, device=device)

        self._force_backbone_fp32()
        backbone_was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                outs = self.backbone(inputs)
        if backbone_was_training:
            self.backbone.train()

        x3 = self._sanitize(outs[2].float(), "stage3")
        x4 = self._sanitize(outs[3].float(), "stage4")

        if self.use_layer_idx == "fusion":
            x4_up = F.interpolate(x4, size=x3.shape[-2:], mode="bilinear", align_corners=False)
            condition = self.adapter(torch.cat([x3, x4_up], dim=1))
        elif self.use_layer_idx == 2:
            condition = self.adapter(x3)
        elif self.use_layer_idx == 3:
            condition = self.adapter(x4)
        else:
            raise ValueError(self.use_layer_idx)

        condition = self._sanitize(condition.float(), "condition")
        condition = condition.to(dtype=next(self.adapter.parameters()).dtype)

        if not self._debug_printed:
            logging.info(
                f"FFDNConditionEncoder: input={tuple(inputs['x'].shape)}, "
                f"dct={tuple(inputs['dct'].shape)}, qtb={tuple(inputs['qtb'].shape)}, "
                f"x3={tuple(x3.shape)}, x4={tuple(x4.shape)}, condition={tuple(condition.shape)}, "
                f"jpeg_quality={self.jpeg_quality}, "
                f"train_quality_range={self.jpeg_quality_min}-{self.jpeg_quality_max}, "
                f"random_quality_train={self.random_quality_train}, resize_to={self.resize_to}"
            )
            self._debug_printed = True
        return condition
