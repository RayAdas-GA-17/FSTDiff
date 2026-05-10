import time
import warnings
from pathlib import Path

import ipdb
import torch
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torchvision import transforms

from configs.fstdiffuser import get_parser
from dataset.collate_fn import CollateFN
from dataset.font_dataset import FontDataset
from src import (
    FSTDiffuserDPMPipeline,
    FSTDiffuserModelDPM,
    build_content_encoder,
    build_ddpm_scheduler,
    build_style_encoder,
    build_style_transfer_encoder,
    build_unet,
)
from utils import reNormalize_img, save_sample_images

warnings.filterwarnings("ignore")


@torch.inference_mode()
def sample(
    args,
    unet,
    style_transfer_encoder,
    style_encoder,
    content_encoder,
    train_scheduler,
    val_dataloader,
    save_dir,
    save_name,
    device,
):
    samples = next(iter(val_dataloader))
    content_image = samples["content_image"].to(device)
    ref_content_image = samples["ref_content_image"].to(device)
    ref_style_image = samples["ref_style_image"].to(device)
    nonorm_target_image = samples["nonorm_target_image"].to(device)
    batch_size = content_image.shape[0]

    model = FSTDiffuserModelDPM(
        unet=unet,
        style_transfer_encoder=style_transfer_encoder,
        content_encoder=content_encoder,
        style_encoder=style_encoder,
    )
    model.eval()
    pipe = FSTDiffuserDPMPipeline(
        model=model,
        ddpm_train_scheduler=train_scheduler,
        model_type=args.model_type,
        guidance_type=args.guidance_type,
        guidance_scale=args.guidance_scale,
    )
    print("Create dpm_solver pipeline sucessfully!")
    with torch.no_grad():
        print(f"Sampling by DPM-Solver++ ......")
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
        ref_content_image = reNormalize_img(ref_content_image)

        save_sample_images(
            pred_images=images,
            content_image=content_image,
            ref_content_image=ref_content_image,
            ref_style_image=ref_style_image,
            target_iamge=nonorm_target_image,
            resolution=args.resolution,
            save_dir=save_dir,
            save_name=save_name,
        )
        print(f"Finish the sampling process, costing time {end - start}s")


def main():
    parser = get_parser()
    args = parser.parse_args()
    config = OmegaConf.load(args.model_config_path)
    unet = build_unet(config=config)
    style_transfer_encoder = build_style_transfer_encoder(config=config)
    content_encoder = build_content_encoder(config=config)
    style_encoder = build_style_encoder(config=config)
    noise_scheduler = build_ddpm_scheduler(args)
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
        k_shot=args.k_shot,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_font_dataset,
        shuffle=True,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
        collate_fn=CollateFN(),
        pin_memory=True,
    )

    val_font_dataset = FontDataset(
        args=args,
        transforms={"style_image": style_transforms, "target_image": target_transforms},
        is_train=False,
        k_shot=args.k_shot,
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_font_dataset,
        shuffle=False,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        collate_fn=CollateFN(),
        pin_memory=True,
    )

    model_path = Path(args.output_dir) / "model"
    save_dir = Path(args.output_dir) / "visualize"
    save_dir.mkdir(exist_ok=True)
    device = torch.device("cuda:1")
    # args.guidance_scale = 1
    for p in model_path.iterdir():
        img_name = f"demo_val_k{args.k_shot}_{args.guidance_scale}_{p.name.split('_')[-1]}"
        if (save_dir / f"{img_name}.jpg").exists():
            continue
        unet.load_state_dict(torch.load(p / "unet.pth"))
        unet.to(device)
        style_transfer_encoder.load_state_dict(torch.load(p / "style_transfer_encoder.pth"))
        style_transfer_encoder.to(device)
        content_encoder.load_state_dict(torch.load(p / "content_encoder.pth"))
        content_encoder.to(device)
        style_encoder.load_state_dict(torch.load(p / "style_encoder.pth"))
        style_encoder.to(device)
        for split in ["train", "val"]:
            img_name = f"demo_{split}_k{args.k_shot}_{args.guidance_scale}_{p.name.split('_')[-1]}"
            dataloader = train_dataloader if split == "train" else val_dataloader
            print(p.name, split)
            if args.seed is not None:
                set_seed(args.seed)
            sample(
                args=args,
                unet=unet,
                style_transfer_encoder=style_transfer_encoder,
                content_encoder=content_encoder,
                style_encoder=style_encoder,
                train_scheduler=noise_scheduler,
                val_dataloader=dataloader,
                save_dir=save_dir,
                save_name=img_name,
                device=device,
            )


if __name__ == "__main__":
    # ipdb.set_trace()
    main()
