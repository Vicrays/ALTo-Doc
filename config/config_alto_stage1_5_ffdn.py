tag = 'stage1.4-FFDN-0624'

train_script_name = 'train_alto'
run_dir = 'runs'

dtype = "bf16"
enable_amp = dtype != "float32"

num_gpus = 2
batch_size_per_gpu = 20
total_batch_size = batch_size_per_gpu * num_gpus

print_freq = 50
test_freq = print_freq * 40
seed = 3613
compile = False
num_max_save_models = 5
test_distributed = True
test_before_train = False

use_gradient_ckpt = True
find_unused_parameters = False

use_ema = False
ema_beta = 0.97
ema_update_every = 2 * print_freq

gradient_accumulation_steps = 1
warm_steps = 1_000
total_steps = 300_000
max_epochs = 2
learning_rate = 1e-5
min_lr = 5e-6
weight_decay = 0.1
beta1 = 0.99
beta2 = 0.999
lr_schedule = 'cosine'
max_grad_norm = 1
vis_all = False
max_save_images = 32
trim_cpu_memory_freq = 50

experiment = {
    'project': "alto_stage1.5_ffdn",
    'name': "alto_stage1.5_ffdn",
    'init_weight': "/path/to/private_resource",

    'ffdn_config': "/path/to/private_resource",
    'ffdn_checkpoint': "/path/to/private_resource",
    'ffdn_jpeg_quality': 75,
    'ffdn_jpeg_quality_min': 75,
    'ffdn_jpeg_quality_max': 100,
    'ffdn_random_quality_train': True,
    'ffdn_resize_to': 512,
    'ffdn_mimic_mmseg_bgr': True,

    'segformer_config': "",
    'segformer_checkpoint': "",
    'swin_checkpoint': "",
    'sam_checkpoint': "",
}

model = {
    'vq_model': {
        'codebook_size': 1024,
        'token_size': 12,
        'use_l2_norm': True,
        'commitment_cost': 0.01,
        'condition_type': 'ffdn',
        'use_swin_condition': False,
        'use_segformer_condition': False,
        'use_ffdn_condition': True,
        'vae_in_channels': 256,

        'vit_enc_model_size': "large",
        'vit_dec_model_size': "large",
        'vit_enc_patch_size': 16,
        'vit_dec_patch_size': 16,
        'num_latent_tokens': 32,
        'finetune_decoder': False,
        'finetune_encoder': False,
        'finetune_length': True,
        'pretrained_tokenizer_weight': "/path/to/private_resource",
    },
    'use_random_morphology_augment': False,
    'use_random_length': False,
    'test_length': 32,
    'use_heat_guidance': True,
    'use_tlp_guided_length': False,
    'tlp_guided_left': 12,
    'tlp_guided_right': 4,
    'use_expert_condition': True,
    'finetune_ffdn_backbone': False,
    'finetune_ffdn_adapter': False,
    'finetune_segformer_backbone': False,
    'finetune_segformer_adapter': False,
    'finetune_swin': False,

    'use_vae': True,
    'length_exp': 0.1,
    'use_random_not_adaptive': False,
}

dataset = {
    'params': {
        'train_sam1b_path': "/path/to/private_resource",
        'eval_sam1b_path': "/path/to/private_resource",
        'num_workers_per_gpu': 4,
        'persistent_workers': False,
        'prefetch_factor': 1,
    },
    'preprocessing': {
        'resize_shorter_edge': 256,
        'crop_size': 256,
        'random_crop': True,
        'random_flip': True,
        'use_foreground_augmentation': True,
        'foreground_aug_ratio': 0.375,
    },
}

losses = {
    'reconstruction_weight': 1.0,
    'bce_weight': 2.0,
    'dice_weight': 0.5,
    'quantizer_weight': 1.0,
    'length_weight': 0.07,
    'use_foreground_adaptive_loss': True,
}

