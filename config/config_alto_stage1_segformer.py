tag = 'stage1.1-SegFormer'

train_script_name = 'train_alto'
run_dir = 'runs'

###############Train#########################
dtype = "bf16"  # float32 fp16 bf16 fp8
enable_amp = dtype!="float32"

num_gpus = 4
batch_size_per_gpu = 24
total_batch_size = batch_size_per_gpu * num_gpus

# world_size = num_gpus
print_freq = 50  # don't print too often
test_freq = print_freq * 40  # also the model-saving frequency
seed = 3613
compile = False
num_max_save_models = 5
test_distributed = True
test_before_train = True

# set to true if model is differ than original
use_gradient_ckpt = True  # unet_requires_grad
find_unused_parameters = True

###############Model EMA#####################
use_ema = False
ema_beta = 0.97  # ema_update_every=20
ema_update_every = 2 * print_freq  # every update cost about 7sec

###############Optimizer#####################
gradient_accumulation_steps = 1
warm_steps = 1000
total_steps = 80000
max_epochs = 2
learning_rate = 1e-5
min_lr = 1e-6  # learning_rate / 10 usually
weight_decay = 0.1
beta1 = 0.99
beta2 = 0.999  # make a bit bigger when batch size per iter is small
lr_schedule = 'cosine'
max_grad_norm = 1
vis_all = True # 
experiment = {
    'project': "alto_stage1",
    'name': "alto_stage1", 
    'init_weight':  "/path/to/private_resource", # "/path/to/private_resource"
    
    'segformer_config': "/path/to/private_resource",
    'segformer_checkpoint': "/path/to/private_resource",
    
    'swin_checkpoint': "",
    'sam_checkpoint': "" #308M 
}
model = {
    'vq_model': {
        'codebook_size': 1024,
        'token_size': 12,
        'use_l2_norm': True,
        'commitment_cost': 0.01,   # 0
        
        # 关键改动
        'condition_type': 'segformer',
        'use_swin_condition': False,
        'use_segformer_condition': True,
        'vae_in_channels': 256,
        
        # vit arch
        'vit_enc_model_size': "large",
        'vit_dec_model_size': "large",
        'vit_enc_patch_size': 16,
        'vit_dec_patch_size': 16,
        'num_latent_tokens': 32,
        'finetune_decoder': True,
        'finetune_encoder': True,
        'finetune_length': False,
        'pretrained_tokenizer_weight': "/path/to/private_resource"
    },
    'use_random_morphology_augment': False,
    'use_random_length': False,
    'test_length': 32,
    'use_heat_guidance': True,
    'use_tlp_guided_length': False,
    'tlp_guided_left': 12,
    'tlp_guided_right': 4,
    'use_expert_condition': True,
    # 新增
    'finetune_segformer_backbone': False,
    'finetune_segformer_adapter': True,
    # 旧 Swin 关闭
    'finetune_swin': False,
    
    'use_vae': True,
    'length_exp': 0.1,
    'use_random_not_adaptive': True,
}

dataset = {
    'params': {
        'train_sam1b_path': "/path/to/private_resource",
        'eval_sam1b_path': "/path/to/private_resource",
        'num_workers_per_gpu': 14
    },
    'preprocessing': {
        'resize_shorter_edge': 256,
        'crop_size': 256,
        'random_crop': True,
        'random_flip': True,
        'use_foreground_augmentation': True,
        'foreground_aug_ratio': 0.375,
    }
}
losses = {
    'reconstruction_weight': 1,   #1
    'bce_weight': 0.5, #2.0,
    'dice_weight': 2.0, #0.5,
    'quantizer_weight': 1.0,
    'length_weight': 0.01,
    'use_foreground_adaptive_loss': True,
}

