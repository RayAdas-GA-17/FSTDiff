import logging
import math
import os
import time
from pathlib import Path

import ipdb
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from configs.fstdiffuser import get_parser
from dataset.collate_fn import CollateFN
from dataset.font_dataset import FontDataset
from diffusers.optimization import get_scheduler
from omegaconf import OmegaConf
from src import (
    ContentPerceptualLoss,
    DiagonalGaussianDistribution,
    FSTDiffuserDPMPipeline,
    FSTDiffuserModel,
    FSTDiffuserModelDPM,
    build_content_encoder,
    build_ddpm_scheduler,
    build_scr,
    build_style_encoder,
    build_style_transfer_encoder,
    build_unet,
)
from torchvision import transforms
from tqdm.auto import tqdm
from utils import (
    TrainState,
    normalize_mean_std,
    reNormalize_img,
    save_args_to_yaml,
    save_sample_images,
    x0_from_epsilon,
)

logger = get_logger(__name__)


def get_args():
    parser = get_parser()
    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    style_image_size = args.style_image_size
    args.style_image_size = (style_image_size, style_image_size)

    return args


def main():

    args = get_args()
    args.output_dir = Path(args.output_dir)

    logging_dir = args.output_dir / args.logging_dir
    model_save_dir = args.output_dir / "model"

    # logging_dir.mkdir(parents=True, exist_ok=True)

    # kwargs = InitProcessGroupKwargs(init_method="env://?use_libuv=False")

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_dir=logging_dir,
        # kwargs_handlers=[kwargs],
    )
    # config for resume
    accelerator.project_configuration.automatic_checkpoint_naming = True
    accelerator.project_configuration.total_limit = 3

    accelerator.print(f"run mode: {args.run_mode}")

    if accelerator.is_main_process:
        args.output_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        filename=args.output_dir / "fontdiffuser_training.log",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    # Ser training seed
    if args.seed is not None:
        set_seed(args.seed)

    # Load model and noise_scheduler
    config = OmegaConf.load(args.model_config_path)
    unet = build_unet(config=config)
    style_transfer_encoder = build_style_transfer_encoder(config=config)
    content_encoder = build_content_encoder(config=config)
    style_encoder = build_style_encoder(config=config)
    noise_scheduler = build_ddpm_scheduler(args)

    model = FSTDiffuserModel(
        unet=unet,
        style_transfer_encoder=style_transfer_encoder,
        style_encoder=style_encoder,
        content_encoder=content_encoder,
    )

    if args.init_model_path is not None and args.init_model_path.exists():
        model.init_weights(args.init_model_path)
        logging.info(f"Inital model from {args.init_model_path}")

    # Build content perceptaual Loss
    perceptual_loss = ContentPerceptualLoss()

    # Load SCR module for supervision
    if args.phase_2:
        scr = build_scr(args=args)
        scr.load_state_dict(torch.load(args.scr_ckpt_path))
        scr.requires_grad_(False)

    # Load the datasets
    style_transforms = transforms.Compose(
        [
            transforms.Resize(args.style_image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    target_transforms = transforms.Compose(
        [
            transforms.Resize(
                (args.resolution, args.resolution), interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    train_font_dataset = FontDataset(
        args=args,
        transforms={"style_image": style_transforms, "target_image": target_transforms},
        is_train=True,
        scr=args.phase_2,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_font_dataset,
        shuffle=True,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        collate_fn=CollateFN(),
        pin_memory=True,
    )

    # Build optimizer and learning rate
    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate
            * args.gradient_accumulation_steps
            * args.train_batch_size
            * accelerator.num_processes
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        # trained_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
        num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
    )

    # Accelerate preparation
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )

    if args.phase_2:
        scr = scr.to(accelerator.device)

    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers(args.experience_name)
        save_args_to_yaml(args=args, output_file=args.output_dir / f"{args.experience_name}_config.yaml")

    # Only show the progress bar once on each machine.
    progress_bar = tqdm(
        range(args.max_train_steps),
        disable=not accelerator.is_local_main_process,
        dynamic_ncols=True,
        ascii=True,
    )
    progress_bar.set_description("Steps")

    # Convert to the training epoch
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)
    accelerator.print(
        f"num_train_epochs {num_train_epochs}  num_update_steps_per_epoch {num_update_steps_per_epoch}"
    )

    trainstate = TrainState()
    accelerator.register_for_checkpointing(trainstate)

    # debug
    if accelerator.is_main_process and args.debug:
        ipdb.set_trace()
    # Potentially load in the weights and states from a previous save
    # 尝试恢复上次训练 设置 accelerator.project_configuration.automatic_checkpoint_naming = True 自动获取最新检查点
    if args.resume_from_checkpoint:
        # accelerator.save_state  output_dir = os.path.join(output_dir, f"checkpoint_{self.save_iteration}")
        input_dir = Path(accelerator.project_dir) / "checkpoints"
        if input_dir.exists() and len(list(input_dir.iterdir())) > 0:
            folders = list(input_dir.iterdir())
            folders.sort(key=lambda folder: int(folder.name.rsplit("_")[-1]))
            input_dir = folders[-1]

            accelerator.print(f"Resumed from checkpoint {str(input_dir)} !!!!!!!!")
            accelerator.load_state()

            # Extract global step and current epoch
            resume_step = trainstate.global_step or 0
            progress_bar.n = resume_step  # 设置当前进度
            starting_epoch = trainstate.current_epoch or 0
            resume_step -= starting_epoch * num_update_steps_per_epoch
            if resume_step == num_update_steps_per_epoch:
                starting_epoch += 1
                resume_step = 0

            save_iteration = int(input_dir.name.rsplit("_")[-1])
            accelerator.project_configuration.iteration = save_iteration + 1
        else:
            accelerator.print("No checkpoint found, start training from scratch")
            args.resume_from_checkpoint = False

    starting_epoch = trainstate.current_epoch or 0
    global_step = trainstate.global_step or 0
    for epoch in range(starting_epoch, num_train_epochs):
        train_loss = 0.0

        # resume training
        if args.resume_from_checkpoint and epoch == starting_epoch and resume_step > 0:
            # We need to skip steps until we reach the resumed step
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        else:
            # After the first iteration though, we need to go back to the original dataloader
            active_dataloader = train_dataloader

        try:
            if "train" not in args.run_mode:
                active_dataloader = []
            # Train
            for step, samples in enumerate(active_dataloader):
                model.train()
                content_image = samples["content_image"]
                ref_content_image = samples["ref_content_image"]
                ref_style_image = samples["ref_style_image"]
                target_image = samples["target_image"]
                nonorm_target_image = samples["nonorm_target_image"]

                with accelerator.accumulate(model):
                    # Sample noise that we'll add to the samples
                    noise = torch.randn_like(target_image)
                    bsz = target_image.shape[0]
                    # Sample a random timestep for each image
                    timesteps = torch.randint(
                        0, noise_scheduler.num_train_timesteps, (bsz // 2 + 1,), device=target_image.device
                    )
                    timesteps = torch.cat(
                        [timesteps, noise_scheduler.num_train_timesteps - 1 - timesteps], dim=0
                    )
                    timesteps = timesteps[:bsz]

                    # timesteps = timesteps.long()

                    # Add noise to the target_images according to the noise magnitude at each timestep
                    # (this is the forward diffusion process)
                    noisy_target_images = noise_scheduler.add_noise(target_image, noise, timesteps)

                    # Classifier-free training strategy
                    context_mask = torch.bernoulli(torch.zeros(bsz) + args.drop_prob)
                    for i, mask_value in enumerate(context_mask):
                        if mask_value == 1:
                            content_image[i, :, :, :] = 1
                            ref_style_image[i, :, :, :] = 1
                            ref_content_image[i, :, :, :] = 1

                    noise_pred1, offset_out_sum1, style_transfer_feature1 = model(
                        x_t=noisy_target_images,
                        timesteps=timesteps,
                        content_image=content_image,
                        ref_style_image=ref_style_image,
                        ref_content_image=ref_content_image,
                        content_encoder_downsample_size=args.content_encoder_downsample_size,
                    )

                    diff_loss = F.mse_loss(noise_pred1.float(), noise.float(), reduction="mean")
                    offset_loss = offset_out_sum1 / 2

                    noise_pred, offset_out_sum, style_transfer_feature = model(
                        x_t=noisy_target_images,
                        timesteps=timesteps,
                        content_image=content_image,
                        ref_style_image=target_image,
                        ref_content_image=content_image,
                        content_encoder_downsample_size=args.content_encoder_downsample_size,
                    )
                    diff_loss = (
                        diff_loss + F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                    ) / 2
                    offset_loss = (offset_loss + offset_out_sum / 2) / 2
                    st_loss = F.mse_loss(style_transfer_feature1, style_transfer_feature, reduction="mean")

                    percep_loss_t = 0
                    for noise_pred_t in [noise_pred, noise_pred1]:
                        # output processing for content perceptual loss
                        pred_original_sample_norm = x0_from_epsilon(
                            scheduler=noise_scheduler,
                            noise_pred=noise_pred_t,
                            x_t=noisy_target_images,
                            timesteps=timesteps,
                        )
                        # reNormalize_img [-1,1] -> [0,1]
                        # normalize_mean_std  mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                        pred_original_sample = reNormalize_img(pred_original_sample_norm)
                        norm_pred_ori = normalize_mean_std(pred_original_sample)
                        norm_target_ori = normalize_mean_std(nonorm_target_image)
                        percep_loss = perceptual_loss.calculate_loss(
                            generated_images=norm_pred_ori,
                            target_images=norm_target_ori,
                            device=target_image.device,
                        )
                        percep_loss_t += percep_loss
                    percep_loss = percep_loss_t / 2

                    loss = (
                        diff_loss
                        + args.perceptual_coefficient * percep_loss
                        # + args.kl_coefficient * kl_loss
                        # + args.none_transfer_loss_coefficient * none_transfer_loss
                        + args.offset_coefficient * offset_loss
                        + args.kl_coefficient * st_loss
                    )

                    if args.phase_2:
                        neg_images = samples["neg_images"]
                        # sc loss
                        sample_style_embeddings, pos_style_embeddings, neg_style_embeddings = scr(
                            pred_original_sample_norm, target_image, neg_images, nce_layers=args.nce_layers
                        )
                        sc_loss = scr.calculate_nce_loss(
                            sample_s=sample_style_embeddings,
                            pos_s=pos_style_embeddings,
                            neg_s=neg_style_embeddings,
                        )
                        loss += args.sc_coefficient * sc_loss

                    # Gather the losses across all processes for logging (if we use distributed training).
                    avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                    train_loss += avg_loss.item() / args.gradient_accumulation_steps

                    # Backpropagate
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                # Checks if the accelerator has performed an optimization step behind the scenes
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    accelerator.log({"train_loss": train_loss}, step=global_step)
                    log_dict = {
                        "train/diff": diff_loss.detach().cpu(),
                        "train/percep": percep_loss.detach().cpu(),
                        "train/st_loss": st_loss.detach().cpu(),
                        "train/offset_loss": offset_loss.detach().cpu(),
                        "lr": lr_scheduler.get_last_lr()[0],
                    }
                    if args.phase_2:
                        log_dict["train/sc_loss"] = sc_loss.detach().cpu()
                    accelerator.log(log_dict, step=global_step)
                    logs = {"step_loss": train_loss, "lr": lr_scheduler.get_last_lr()[0]}
                    if global_step % args.log_interval == 0 and accelerator.is_main_process:
                        logging.info(
                            f"[{time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()))}] Global Step {global_step} => train_loss = {train_loss}"
                        )
                    progress_bar.set_postfix(**logs)

                    train_loss = 0.0

                    trainstate.set_state(current_epoch=epoch, global_step=global_step)
                    # if global_step % args.ckpt_interval == 0:
                    if global_step % 500 == 0:
                        accelerator.save_state()

                    if accelerator.is_main_process:
                        if global_step % args.ckpt_interval == 0:
                            save_dir = model_save_dir / f"global_step_{global_step}"
                            save_dir.mkdir(parents=True, exist_ok=True)
                            unwrap_model = accelerator.unwrap_model(model)
                            torch.save(unwrap_model.unet.state_dict(), save_dir / "unet.pth")
                            torch.save(
                                unwrap_model.style_transfer_encoder.state_dict(),
                                save_dir / "style_transfer_encoder.pth",
                            )
                            torch.save(
                                unwrap_model.style_encoder.state_dict(),
                                save_dir / "style_encoder.pth",
                            )
                            torch.save(
                                unwrap_model.content_encoder.state_dict(),
                                save_dir / "content_encoder.pth",
                            )
                            # torch.save(unwrap_model, save_dir / "total_model.pth")
                            logging.info(
                                f"[{time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()))}] Save the checkpoint on global step {global_step}"
                            )

                # Quit
                if global_step >= args.max_train_steps:
                    return
        except KeyboardInterrupt:
            accelerator.save_state()
            break

    accelerator.end_training()


def sample(
    args,
    accelerator: Accelerator,
    unet,
    style_transfer_encoder,
    train_scheduler,
    val_dataloader,
    save_dir,
    epoch,
):
    samples = next(iter(val_dataloader))
    content_image = samples["content_image"]
    ref_content_image = samples["ref_content_image"]
    ref_style_image = samples["ref_style_image"]
    nonorm_target_image = samples["nonorm_target_image"]
    batch_size = content_image.shape[0]

    model = FSTDiffuserModelDPM(unet=unet, style_transfer_encoder=style_transfer_encoder)
    model.eval()
    pipe = FSTDiffuserDPMPipeline(
        model=model,
        ddpm_train_scheduler=train_scheduler,
        model_type=args.model_type,
        guidance_type=args.guidance_type,
        guidance_scale=args.guidance_scale,
    )
    accelerator.print("Create dpm_solver pipeline sucessfully!")
    with torch.no_grad():
        accelerator.print(f"Sampling by DPM-Solver++ ......")
        start = time.time()
        # ipdb.set_trace()
        images = pipe.generate(
            content_image=content_image,
            ref_style_image=ref_style_image,
            ref_content_image=ref_content_image,
            batch_size=batch_size,
            order=args.order,
            num_inference_step=args.num_inference_steps,
            t_start=args.t_start,
            t_end=args.t_end,
            dm_size=(args.resolution, args.resolution),
            algorithm_type=args.algorithm_type,
            skip_type=args.skip_type,
            method=args.method,
            correcting_x0_fn=args.correcting_x0_fn,
        )
        end = time.time()

        content_image = reNormalize_img(content_image)
        ref_style_image = reNormalize_img(ref_style_image)

        save_sample_images(
            pred_images=images,
            content_image=content_image,
            ref_style_image=ref_style_image,
            target_iamge=nonorm_target_image,
            resolution=args.resolution,
            save_dir=save_dir,
            save_name=f"sample_epoch_{epoch}",
        )
        accelerator.print(f"Finish the sampling process, costing time {end - start}s")


if __name__ == "__main__":
    main()
