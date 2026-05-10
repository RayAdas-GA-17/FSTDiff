from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from src.ldm.util import instantiate_from_config
from src.modules.scr import SCR


def build_unet(config):
    unet = instantiate_from_config(config.model.unet_config)
    print("Get UNet model for Font Generation!")

    return unet


def build_style_transfer_encoder(config):
    style_image_encoder = instantiate_from_config(config.model.fste_config)
    print("Get Half UNet model for Style Transfer Encoder!")
    return style_image_encoder


def build_content_encoder(config):
    feature_encoder = instantiate_from_config(config.model.content_encoder_config)
    print("Get CG-GAN Style Encoder for Content Encoder!")
    return feature_encoder


def build_style_encoder(config):
    feature_encoder = instantiate_from_config(config.model.style_encoder_config)
    print("Get CG-GAN Style Encoder for Style Encoder!")
    return feature_encoder


def build_ddpm_scheduler(args):
    ddpm_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule=args.beta_scheduler,
        trained_betas=None,
        variance_type="fixed_small",
        clip_sample=True,
    )
    return ddpm_scheduler


def build_scr(args):
    scr = SCR(
        temperature=args.temperature,
        mode=args.mode,
        image_size=args.scr_image_size)
    print("Loaded SCR module for supervision successfully!")
    return scr
