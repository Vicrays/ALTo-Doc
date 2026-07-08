#!/usr/bin/env python3
"""
ALTo Stage 2 多数据集增强版训练脚本
(结合了 TamperTok Enhanced 的多文件处理能力 + ALTo 的自适应训练逻辑)

功能：
1. 支持多个训练集 (带权重)。
2. 支持多个验证集 (支持合并或独立)。
3. 强制添加 "by adaptive length" 提示词和 <TOK_1> 占位符。
4. 自动生成并执行训练命令。
"""

import os
import sys
import subprocess
import json
import random
from pathlib import Path
from PIL import Image

# ==========================================
# 1. 配置区域
# ==========================================
DEFAULT_CONFIG = {
    # --- 核心路径 ---
    "model_path": "/path/to/private_resource", 
    "alto_decoder_path": "/path/to/private_resource", 
    
    # --- 多训练集配置 ---
    "train_json_paths": [
        "/path/to/private_resource"
        # "/path/to/private_resource"
        # 可以在这里添加更多训练集，例如:
        # "/path/to/Another-Train.json"
    ],
    # 对应上面数据集的采样权重 (1.0 表示正常采样，2.0 表示由 dataloader 重复采样2倍)
    "train_weights": [1.0],  
    
    # --- 多验证集配置 ---
    "val_json_paths": [
        "/path/to/private_resource",
        "/path/to/private_resource",
        "/path/to/private_resource"
        # "/path/to/private_resource"
    ],
    # 是否将所有验证集等量抽样合并成一个 val.jsonl? 
    # True: 合并 (适合验证总体性能)
    # False: 不合并 (InternVL 训练脚本通常只接受一个 meta 文件，但 meta 里可以配多个 val set，不过通常建议 False 以保留原始结构或 True 合并)
    # 注意：InternVL 官方微调脚本通常对 'val' 数据的处理比较简单，建议 False，让脚本生成多个 entry 但通常只测第一个，或者 True 合并成一个文件。
    "val_balanced": False,  
    "val_samples_per_dataset": 500, # 如果合并，每个数据集取多少张
    "val_random_seed": 42,
    

    # InternVL finetune builds the train dataset from every entry in --meta_path.
    # Keep validation/test JSONs out of the training meta by default.
    "include_val_in_train_meta": False,
    # --- 输出目录 ---
    "output_dir": "./runs/stage2_alto_adaptive_multi",
    
    # --- 训练参数 ---
    "gpus": 4,
    "batch_size": 2,        # 单卡 Batch Size
    "grad_accumulation_steps": 2,
    "epochs": 1,
    "learning_rate": "4e-5",
    
    # --- 控制开关 ---
    "auto_start": False,     # 生成数据后是否自动开始训练
    "use_nohup": False,     # 是否使用 nohup 后台运行
}

# ==========================================
# 2. 数据转换逻辑 (ALTo 核心逻辑保持不变)
# ==========================================

def convert_json_to_jsonl(json_path, output_path, dataset_name):
    """
    将 DocTamper JSON 转换为 ALTo 自适应模式 JSONL
    """
    
    questions = [
        "Segment the tampered regions in the image and provide their mask",
        "Identify and segment the manipulated areas; output the binary mask",
        "Locate tampered regions and return the corresponding mask tokens",
    ]

    TAMper_ANS = [
        "This image is tampered; I will provide the tampered-region mask.",
        "Tampering detected. Returning the segmentation mask for altered areas.",
        "The image contains manipulated regions. Here is the corresponding mask.",
    ]

    # ALTo 自适应模式: <TOK_1>
    mask_tokens = "<TOK_1>" * 32
    mask_placeholder = f"<ALTo_Start>{mask_tokens}<ALTo_End>"

    print(f"处理数据集: {Path(json_path).name}")

    def ensure_valid_mask(mask_path, image_path):
        if not mask_path or not os.path.exists(mask_path):
            if os.path.exists("/" + mask_path.lstrip("/")): 
                 return "/" + mask_path.lstrip("/")
            raise ValueError(f"Invalid mask path: {mask_path}")
        return mask_path

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"错误: 无法加载JSON文件 {json_path}: {e}")
        return 0

    samples = []
    
    for image_path, info in data.items():
        if isinstance(info, dict):
            category = info.get('category', 'fake').lower()
            mask_path = info.get('mask_path')
        else:
            continue 

        if category != 'fake':
            continue

        try:
            mask_path = ensure_valid_mask(mask_path, image_path)
        except Exception:
            continue

        # --- 构造对话 ---
        base_q = random.choice(questions)
        # 强制追加 " by adaptive length."
        if base_q.endswith('.'):
            final_question = base_q[:-1] + " by adaptive length."
        else:
            final_question = base_q + " by adaptive length."

        answer_text = random.choice(TAMper_ANS)
        gpt_value = f"{answer_text} {mask_placeholder}"
        
        sample = {
            "image": image_path,
            "mask": mask_path,
            "category": category,
            "conversations": [
                {"from": "human", "value": f"<image>\n{final_question}"},
                {"from": "gpt", "value": gpt_value}
            ]
        }
        samples.append(sample)

    # 写入
    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"  -> 转换完成: {len(samples)} 个样本")
    return len(samples)

# ==========================================
# 3. 数据准备主逻辑 (增强版)
# ==========================================

def prepare_data(config):
    """
    准备数据：支持多文件、权重配置和验证集处理
    """
    output_dir = Path('./data/alto_multi_dataset')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # meta 文件路径
    meta_path = output_dir / "data_seg_multi.json"
    

    val_meta_path = output_dir / "data_seg_val_multi.json"
    # 如果配置不对齐，报错
    if len(config['train_json_paths']) != len(config['train_weights']):
        print(f"错误: 训练文件数量 ({len(config['train_json_paths'])}) 与 权重数量 ({len(config['train_weights'])}) 不一致!")
        return None
    meta_data = {}
    val_meta_data = {}
    total_train_samples = 0
    total_val_samples = 0
    include_val_in_train_meta = bool(config.get('include_val_in_train_meta', False))
    print("\n=== 1. 处理训练数据集 ===")
    for i, (json_path, weight) in enumerate(zip(config['train_json_paths'], config['train_weights'])):
        if not os.path.exists(json_path):
            print(f"警告: 文件不存在 {json_path}")
            continue
            
        ds_name = f"train_{Path(json_path).stem}_{i}"
        jsonl_output = output_dir / f"{ds_name}.jsonl"
        
        count = convert_json_to_jsonl(json_path, jsonl_output, ds_name)
        
        if count > 0:
            # 这里的结构要符合 InternVL dataset loader 的要求
            # 通常它读取 data_aug, repeat_time, length 等
            # 我们把 weight 映射到 repeat_time 或者由 sampler 处理
            # 注: InternVL 的 Finetune 脚本通常不直接支持 "weight" 字段，而是通过 repeat_time 来近似，
            # 或者需要在 dataset loader 里改。
            # 这里我们简单地把 jsonl 注册进去。
            
            meta_data[ds_name] = {
                "root": "",
                "annotation": str(jsonl_output.absolute()),
                "data_augment": True,
                "repeat_time": 1, # 这里先设为1，如果支持 weight 参数可以加
                "length": count,

                "split": "train",
                "include_in_train": True,
                # 我们可以把 weight 写在额外字段里，如果您的 dataloader 魔改过支持它
                "_weight_hint": weight 
            }
            total_train_samples += count

    print("\n=== 2. 处理验证数据集 ===")
    val_paths = config.get('val_json_paths', [])
    converted_val_files = []
    
    for vp in val_paths:
        if not os.path.exists(vp):
            print(f"警告: 验证文件不存在 {vp}")
            continue
        ds_name = f"val_{Path(vp).stem}"
        out_path = output_dir / f"{ds_name}.jsonl"
        cnt = convert_json_to_jsonl(vp, out_path, ds_name)
        if cnt > 0:
            converted_val_files.append((ds_name, out_path, cnt))

    if config.get('val_balanced', False) and converted_val_files:
        # --- 合并模式 ---
        print("  正在执行验证集平衡合并...")
        k = config.get('val_samples_per_dataset', 500)
        rng = random.Random(config.get('val_random_seed', 42))
        
        balanced_val_path = output_dir / "val_merged.jsonl"
        total_written = 0
        
        with open(balanced_val_path, 'w', encoding='utf-8') as fout:
            for ds_name, out_path, cnt in converted_val_files:
                # 读取并采样
                with open(out_path, 'r', encoding='utf-8') as fin:
                    lines = fin.readlines()
                
                if cnt > k:
                    selected = rng.sample(lines, k)
                else:
                    selected = lines
                
                for line in selected:
                    fout.write(line)
                total_written += len(selected)
                print(f"    - {ds_name}: 采样 {len(selected)}/{cnt}")

        if total_written > 0:
            val_entry = {
                "root": "",
                "annotation": str(balanced_val_path.absolute()),
                "data_augment": False,
                "repeat_time": 1,
                "length": total_written,
                "split": "val",
                "include_in_train": include_val_in_train_meta
            }
            val_meta_data["val"] = val_entry
            total_val_samples += total_written
            if include_val_in_train_meta:
                meta_data["val"] = val_entry
    else:
        # --- 独立模式 ---
        # InternVL 官方代码通常只认 'val' 这种 key 或者在脚本里指定 test_file
        # 这里我们将它们全部写入 meta，您可以根据需要让脚本读取
        for i, (ds_name, out_path, cnt) in enumerate(converted_val_files):
            # 为了让脚本能读到，如果只有一个，命名为 val
            # 如果有多个，可能脚本只取第一个，或者需要修改脚本
            key_name = "val" if i == 0 else f"val_{i}"
            val_entry = {
                "root": "",
                "annotation": str(out_path.absolute()),
                "data_augment": False,
                "repeat_time": 1,
                "length": cnt,
                "split": "val",
                "include_in_train": include_val_in_train_meta
            }
            val_meta_data[key_name] = val_entry
            total_val_samples += cnt
            if include_val_in_train_meta:
                meta_data[key_name] = val_entry
            print(f"  已注册验证集: {key_name} ({cnt} 样本)")

    # 保存 Meta JSON
    with open(meta_path, 'w') as f:
        json.dump(meta_data, f, indent=2)
        

    if val_meta_data:
        with open(val_meta_path, 'w') as f:
            json.dump(val_meta_data, f, indent=2)
    print(f"\nMeta 数据已保存: {meta_path}")

    if val_meta_data:
        print(f"Val/Test meta saved separately: {val_meta_path}")
    print(f"总训练样本: {total_train_samples}")

    print(f"Val/Test samples not used for training: {total_val_samples}")
    if include_val_in_train_meta:
        print("WARNING: include_val_in_train_meta=True, validation/test data is included in the training meta.")
    return str(meta_path.absolute())

def create_training_command(config, meta_path):
    """构造 torchrun 命令"""
    
    cmd = [
        "torchrun",
        "--nnodes=1",
        "--node_rank=0",
        "--master_addr=127.0.0.1",
        f"--nproc_per_node={config['gpus']}",
        "--master_port=29505", # 端口换一下防止冲突
        
        "internvl/train/internvl_chat_finetune.py",
        
        f"--model_name_or_path \"{config['model_path']}\"",
        "--conv_style \"internvl2_5\"",
        "--use_fast_tokenizer False",
        f"--output_dir \"{config['output_dir']}\"",
        f"--meta_path \"{meta_path}\"", 
        
        "--overwrite_output_dir True",
        "--force_image_size 448",
        "--max_dynamic_patch 1",
        "--down_sample_ratio 0.5",
        "--drop_path_rate 0.1",
        "--freeze_llm False",
        "--freeze_mlp False",
        "--freeze_backbone False",
        "--vision_select_layer -1",
        "--dataloader_num_workers 4",
        "--bf16 True",
        
        f"--num_train_epochs {config['epochs']}",
        f"--per_device_train_batch_size {config['batch_size']}",
        f"--gradient_accumulation_steps {config['grad_accumulation_steps']}",
        
        "--evaluation_strategy \"no\"",
        "--save_strategy \"steps\"",
        "--save_steps 200",
        "--save_total_limit 2",
        
        f"--learning_rate {config['learning_rate']}",
        "--weight_decay 0.05",
        "--warmup_ratio 0.03",
        "--lr_scheduler_type \"cosine\"",
        "--logging_steps 1",
        "--max_seq_length 1024",
        
        "--do_train True",
        "--grad_checkpoint True",
        "--group_by_length True",
        "--dynamic_image_size True",
        "--use_thumbnail True",
        "--ps_version 'v2'",
        "--deepspeed \"config/zero_stage2_config.json\"",
        "--report_to \"tensorboard\"",
        
        # --- ALTo 关键参数 ---
        f"--decoder_weights \"{config['alto_decoder_path']}\"", 
        "--freeze_decoder True",
        "--num_token_trained 32",
        "--mask_loss_weight 1.0"
    ]
    
    full_cmd = " ".join(cmd)
    env_prefix = (
        "unset CUDA_VISIBLE_DEVICES && "  # 强制清空隐藏的显卡限制
        "export PYTHONPATH=\"${PYTHONPATH}:$(pwd)\" && "
        "export TF_CPP_MIN_LOG_LEVEL=3 && "
        "export LAUNCHER=pytorch && "     # 对应 sh 脚本的设定
    )
    
    return env_prefix + full_cmd

def main():
    print("=== ALTo Stage 2 自动化训练 (Multi-Dataset Enhanced) ===\n")
    
    # 打印简要配置
    print(f"Mask 模式: 自适应 (<TOK_1>)")
    print(f"训练集数量: {len(DEFAULT_CONFIG['train_json_paths'])}")
    print(f"验证集数量: {len(DEFAULT_CONFIG['val_json_paths'])}")
    
    # 1. 准备数据
    print("\n>>> 步骤 1/3: 数据预处理...")
    meta_path = prepare_data(DEFAULT_CONFIG)
    if not meta_path:
        print("错误: 数据准备失败")
        return

    # 2. 生成命令
    print("\n>>> 步骤 2/3: 生成训练命令...")
    train_cmd = create_training_command(DEFAULT_CONFIG, meta_path)
    print(f"命令预览:\n{train_cmd}\n")
    
    # 3. 执行训练
    print(">>> 步骤 3/3: 开始训练...")
    if DEFAULT_CONFIG['auto_start']:
        if DEFAULT_CONFIG['use_nohup']:
            log_file = f"{DEFAULT_CONFIG['output_dir']}/train.log"
            os.makedirs(DEFAULT_CONFIG['output_dir'], exist_ok=True)
            print(f"后台运行中... 日志: {log_file}")
            subprocess.Popen(f"nohup {train_cmd} > {log_file} 2>&1 &", shell=True)
        else:
            print("前台运行中 (按 Ctrl+C 停止)...")
            try:
                subprocess.run(train_cmd, shell=True, check=True)
            except subprocess.CalledProcessError as e:
                print(f"\n训练异常退出: {e}")
            except KeyboardInterrupt:
                print("\n训练已手动停止")
    else:
        print("已生成数据和命令，请手动运行上述命令。")

if __name__ == "__main__":
    main()
