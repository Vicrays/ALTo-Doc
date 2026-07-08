import os
import json
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image

# --------------------------------------------------------
# 增强辅助函数 (保持不变)
# --------------------------------------------------------

def random_rotate_and_flip(image, mask):
    """
    随机旋转和翻转
    """
    H, W = image.shape[:2]
    
    # 1. 随机翻转
    if random.random() < 0.5:
        image = cv2.flip(image, 1) # 水平翻转
        mask = cv2.flip(mask, 1)
    if random.random() < 0.2:
        image = cv2.flip(image, 0) # 垂直翻转
        mask = cv2.flip(mask, 0)
        
    # 2. 随机旋转
    angle = 0
    if random.random() < 0.3:
        if random.random() < 0.6:
            angle = random.randint(-15, 15)
        else:
            angle = random.choice([90, 180, 270])
    
    if angle != 0:
        M = cv2.getRotationMatrix2D((W // 2, H // 2), angle, 1.0)
        image = cv2.warpAffine(image, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
    return image, mask

def multi_scale_object_crop(image, mask, image_size=512, mask_size=256):
    """
    多尺度随机裁剪 (物理分辨率解耦版)
    """
    H, W = image.shape[:2]
    y_indices, x_indices = np.where(mask > 128)
    
    if len(y_indices) == 0:
        return cv2.resize(image, (image_size, image_size)), cv2.resize(mask, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)

    min_y, max_y = np.min(y_indices), np.max(y_indices)
    min_x, max_x = np.min(x_indices), np.max(x_indices)
    obj_h = max_y - min_y
    obj_w = max_x - min_x
    
    min_crop_size = int(max(obj_h, obj_w) * 1.1)
    max_crop_size = min(H, W)
    min_crop_size = min(min_crop_size, max_crop_size)
    
    this_crop_size = random.randint(min_crop_size, max_crop_size)
    
    x_min_limit = max(0, max_x - this_crop_size)
    x_max_limit = min(W - this_crop_size, min_x)
    y_min_limit = max(0, max_y - this_crop_size)
    y_max_limit = min(H - this_crop_size, min_y)
    
    if x_min_limit > x_max_limit: x1 = random.randint(0, W - this_crop_size)
    else: x1 = random.randint(x_min_limit, x_max_limit)
        
    if y_min_limit > y_max_limit: y1 = random.randint(0, H - this_crop_size)
    else: y1 = random.randint(y_min_limit, y_max_limit)
    
    img_crop = image[y1:y1+this_crop_size, x1:x1+this_crop_size]
    mask_crop = mask[y1:y1+this_crop_size, x1:x1+this_crop_size]
    
    # 🎯 核心解耦：原图缩放至 512，掩码缩放至 256
    img_final = cv2.resize(img_crop, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    mask_final = cv2.resize(mask_crop, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)
    
    return img_final, mask_final

def standard_square_crop(image, mask, image_size=512, mask_size=256):
    """
    标准处理：最大中心正方形裁剪 + Resize (物理分辨率解耦版)
    """
    H, W = image.shape[:2]
    short_side = min(H, W)
    
    start_x = (W - short_side) // 2
    start_y = (H - short_side) // 2
    
    img_crop = image[start_y:start_y+short_side, start_x:start_x+short_side]
    mask_crop = mask[start_y:start_y+short_side, start_x:start_x+short_side]
    
    # 🎯 核心解耦：原图缩放至 512，掩码缩放至 256
    img_final = cv2.resize(img_crop, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    mask_final = cv2.resize(mask_crop, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)
    
    return img_final, mask_final

# --------------------------------------------------------
# Dataset 类 (修改版)
# --------------------------------------------------------
class SupervisedDataset(Dataset):
    def __init__(
        self,
        config,
        is_train=True,
        fixed_size=256, 
        aug_ratio=0.375, 
        **kwargs
    ):
        super(SupervisedDataset, self).__init__()
        
        # 1. 路径配置
        if hasattr(config, 'dataset'):
            json_path = config.dataset.params.train_sam1b_path if is_train else config.dataset.params.eval_sam1b_path
            preprocessing_cfg = config.dataset.get('preprocessing', {})
            if hasattr(config.dataset, 'preprocessing'):
                self.mask_size = config.dataset.preprocessing.crop_size
            else:
                self.mask_size = fixed_size
        else:
            json_path = config['dataset']['params']['train_sam1b_path'] if is_train else config['dataset']['params']['eval_sam1b_path']
            preprocessing_cfg = config.get('dataset', {}).get('preprocessing', {})
            self.mask_size = fixed_size
            
        # 🎯 强制设定图像输入分辨率为 512，喂给 Swin 提取高清特征
        self.image_size = 512
            
        self.is_train = is_train
        self.use_foreground_augmentation = bool(preprocessing_cfg.get("use_foreground_augmentation", True)) if is_train else False
        configured_aug_ratio = preprocessing_cfg.get("foreground_aug_ratio", aug_ratio)
        self.aug_ratio = float(configured_aug_ratio) if self.use_foreground_augmentation else 0.0
        
        print(f"Loading dataset from {json_path} ...")
        
        # 2. 加载并筛选 JSON
        with open(json_path, 'r') as f:
            full_data = json.load(f)
            
        # 筛选: 只保留 'fake' 类别
        self.data_list = []
        skipped_count = 0
        
        # ================= [Fix] 兼容 List 和 Dict 两种格式 =================
        if isinstance(full_data, list):
            # 场景 A: JSON 是列表格式 [ {"image_path": "...", "category": "fake"}, ... ]
            print(f"Detected JSON format: List (len={len(full_data)})")
            for info in full_data:
                if info.get('category') == 'fake':
                    # 列表格式通常自带 image_path 字段，直接添加
                    self.data_list.append(info)
                else:
                    skipped_count += 1
        else:
            # 场景 B: JSON 是字典格式 { "path": {"category": "fake"}, ... }
            print(f"Detected JSON format: Dict (len={len(full_data)})")
            for path, info in full_data.items():
                if info.get('category') == 'fake':
                    # 字典格式通常 path 是 key，需要手动塞入 info 中
                    item = info.copy()
                    item['image_path'] = path
                    self.data_list.append(item)
                else:
                    skipped_count += 1
        # ====================================================================
        
        if self.is_train:
            random.shuffle(self.data_list)

        # 3. [修改] 计算扩充后的数据集大小
        self.num_original = len(self.data_list)
        # 额外增加的数据量 (例如 165046 * 0.38 = 62717)
        self.num_augmented = int(self.num_original * self.aug_ratio)
        # 总数据量 (例如 165046 + 62717 = 227763)
        self.total_len = self.num_original + self.num_augmented

        # 4. 统计打印
        print(f"{'-'*40}")
        print(f"Dataset Statistics ({'Train' if is_train else 'Val'}):")
        print(f"  - Original Data:   {self.num_original}")
        print(f"  - Skipped:         {skipped_count}")
        print(f"  - FG Aug Enabled:  {self.use_foreground_augmentation}")
        print(f"  - Augmented Data:  +{self.num_augmented} (Expand Ratio: {self.aug_ratio:.2f})")
        print(f"  - Total Epoch Len: {self.total_len}")
        print(f"{'-'*40}")

    def __len__(self):
        # [修改] 返回扩充后的总长度
        return self.total_len

    def __getitem__(self, index):
        # [修改] 索引处理逻辑
        
        # 场景 A: 原始数据部分 (0 ~ num_original-1)
        if index < self.num_original:
            actual_index = index
            force_augment = False
        
        # 场景 B: 扩充数据部分 (num_original ~ total_len-1)
        else:
            # 从原始数据中【随机】选取一张来做增强
            # 这样可以保证每个 Epoch 中，增强的数据是随机分布的，避免总是增强前38%的数据
            actual_index = random.randint(0, self.num_original - 1)
            force_augment = True

        # 1. 获取基础数据
        item = self.data_list[actual_index]
        img_path = item['image_path']
        mask_path = item['mask_path']
        
        if not os.path.exists(img_path):
            # 文件丢失，重试 (递归调用，注意这里可能会重新进入随机逻辑)
            return self.__getitem__(random.randint(0, self.total_len - 1))
            
        try:
            # 2. 读取图片和掩码
            image = cv2.imread(img_path)
            if image is None: raise ValueError("Image read error")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if mask_path and os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None: raise ValueError("Mask read error")
            else:
                H, W = image.shape[:2]
                mask = np.zeros((H, W), dtype=np.uint8)
            
            if mask.max() <= 1: mask = mask * 255
            else: _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            # 3. [修改] 数据处理分支
            # 根据索引位置强制决定处理方式
            
            if force_augment:
                # --- 分支 A: 增强 (旋转/翻转 + 多尺度裁剪) ---
                img_aug, mask_aug = random_rotate_and_flip(image, mask)
                img_final, mask_final = multi_scale_object_crop(img_aug, mask_aug, self.image_size, self.mask_size)
            else:
                # --- 分支 B: 原始保留 (最大正方形裁剪 + Resize) ---
                img_final, mask_final = standard_square_crop(image, mask, self.image_size, self.mask_size)
            
            # 4. 质量检查
            if cv2.countNonZero(mask_final) < 30:
                # 重新随机一个样本
                return self.__getitem__(random.randint(0, self.total_len - 1))

            # 5. 转 Tensor
            image_tensor = torch.from_numpy(img_final).permute(2, 0, 1).float() / 255.0
            mask_tensor = torch.from_numpy(mask_final).float() / 255.0
            mask_tensor = mask_tensor.unsqueeze(0).repeat(3, 1, 1) 
            
            return {
                "image_src": image_tensor,
                "mask": mask_tensor,
                "filename": os.path.basename(img_path),
                "mask_count": 1 
            }
            
        except Exception as e:
            return self.__getitem__(random.randint(0, self.total_len - 1))
