import json
import os
import random
import sys
import time
from collections import ChainMap
from pathlib import Path

import cv2
import numpy as np
import pygame
import torch
import torchvision.transforms as transforms
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

from src import (
    FSTDiffuserDPMPipeline,
    FSTDiffuserModelDPM,
    build_content_encoder,
    build_ddpm_scheduler,
    build_style_encoder,
    build_style_transfer_encoder,
    build_unet,
)
from utils import (
    is_char_in_font,
    load_ttf,
    reNormalize_img,
    save_args_to_yaml,
    save_image_with_content_style,
    save_sample_images,
    save_single_image,
    ttf2im,
)


def arg_parse():
    from configs.fstdiffuser import get_parser

    parser = get_parser()
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument(
        "--controlnet", type=bool, default=False, help="If in demo mode, the controlnet can be added."
    )
    parser.add_argument("--character_input", action="store_true")
    parser.add_argument("--content_character", type=str, default=None)
    parser.add_argument("--ref_character", type=str, default=None)
    parser.add_argument("--content_image_path", type=str, default=None)
    parser.add_argument("--style_image_path", type=str, default=None)
    parser.add_argument("--ref_content_path", type=str, default=None)
    parser.add_argument("--target_image_path", type=str, default=None)
    parser.add_argument("--save_image", action="store_true")
    parser.add_argument("--save_image_dir", type=str, default=None, help="The saving directory.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--ttf_path", type=str, default="ttf/KaiXinSongA.ttf")
    parser.add_argument("--x_ttf_path", type=str, default="")
    parser.add_argument("--y_ttf_path", type=str, default="")
    parser.add_argument("--content_ttf_name", type=str, default="SIMSUN")
    parser.add_argument("--ref_ttf_name", type=str, default="FZBWKSJW")
    args = parser.parse_args()
    style_image_size = args.style_image_size
    content_image_size = args.resolution
    args.style_image_size = (style_image_size, style_image_size)
    args.content_image_size = (content_image_size, content_image_size)

    return args


def image_process(args, content_image=None, ref_style_image=None, ref_content_image=None):
    if not args.demo:
        # Read content image and style image
        if args.character_input:
            assert args.content_character is not None, "The content_character should not be None."
            if not is_char_in_font(font_path=args.ttf_path, char=args.content_character):
                return None, None
            font = load_ttf(ttf_path=args.ttf_path)
            content_image = ttf2im(font=font, char=args.content_character)
            content_image_pil = content_image.copy()
            ref_content_image = ttf2im(font=font, char=args.ref_content_character)
            ref_content_image_pil = ref_content_image.copy()
        else:
            content_image = Image.open(args.content_image_path).convert("RGB")
            content_image_pil = None
            ref_content_image = Image.open(args.ref_content_image_path).convert("RGB")
        ref_style_image = Image.open(args.ref_style_image_path).convert("RGB")
    else:
        assert ref_style_image is not None, "The reference style image should not be None."
        assert ref_content_image is not None, "The reference content image should not be None."
        if args.character_input:
            assert args.content_character is not None, "The content_character should not be None."
            if not is_char_in_font(font_path=args.ttf_path, char=args.content_character):
                return None, None
            font = load_ttf(ttf_path=args.ttf_path)
            content_image = ttf2im(font=font, char=args.content_character)
        else:
            assert content_image is not None, "The content image should not be None."
        content_image_pil = None

    ## Dataset transform
    content_inference_transforms = transforms.Compose(
        [
            transforms.Resize(args.content_image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    style_inference_transforms = transforms.Compose(
        [
            transforms.Resize(args.style_image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    content_image = content_inference_transforms(content_image)[None, :]
    ref_style_image = style_inference_transforms(ref_style_image)[None, :]
    ref_content_image = style_inference_transforms(ref_content_image)[None, :]

    return content_image, (ref_style_image, ref_content_image), content_image_pil


def image_process_kshot(args, xn_img, xr_imgs, yr_imgs, yn_img):
    ## Dataset transform
    content_inference_transforms = transforms.Compose(
        [
            transforms.Resize(args.content_image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    none_transforms = transforms.Compose(
        [
            transforms.Resize(args.content_image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ]
    )
    style_inference_transforms = transforms.Compose(
        [
            transforms.Resize(args.style_image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    content_image = content_inference_transforms(xn_img)[None, :]
    target_image = none_transforms(yn_img)[None, :]

    if len(xr_imgs) == 1:
        ref_content_image = style_inference_transforms(xr_imgs[0])[None, :]
        ref_style_image = style_inference_transforms(yr_imgs[0])[None, :]
    else:
        ref_content_image = torch.stack([style_inference_transforms(img) for img in xr_imgs])[None, ...]
        ref_style_image = torch.stack([style_inference_transforms(img) for img in yr_imgs])[None, ...]

    return content_image, ref_content_image, ref_style_image, target_image


def load_fstdiffuer_pipeline(args):
    # Load the model state_dict
    config = OmegaConf.load(args.model_config_path)
    ckpt_p = Path(args.ckpt_dir)
    unet = build_unet(config=config)
    unet.load_state_dict(torch.load(ckpt_p / "unet.pth", map_location=args.device))
    style_transfer_encoder = build_style_transfer_encoder(config=config)
    style_transfer_encoder.load_state_dict(
        torch.load(ckpt_p / "style_transfer_encoder.pth", map_location=args.device)
    )
    content_encoder = build_content_encoder(config=config)
    content_encoder.load_state_dict(torch.load(ckpt_p / "content_encoder.pth", map_location=args.device))
    style_encoder = build_style_encoder(config=config)
    style_encoder.load_state_dict(torch.load(ckpt_p / "style_encoder.pth", map_location=args.device))
    model = FSTDiffuserModelDPM(
        unet=unet,
        style_transfer_encoder=style_transfer_encoder,
        style_encoder=style_encoder,
        content_encoder=content_encoder,
    )
    model.to(args.device)
    model.eval()
    print("Loaded the model state_dict successfully!")

    # Load the training ddpm_scheduler.
    train_scheduler = build_ddpm_scheduler(args=args)
    print("Loaded training DDPM scheduler sucessfully!")

    # Load the DPM_Solver to generate the sample.
    pipe = FSTDiffuserDPMPipeline(
        model=model,
        ddpm_train_scheduler=train_scheduler,
        model_type=args.model_type,
        guidance_type=args.guidance_type,
        guidance_scale=args.guidance_scale,
    )
    print("Loaded dpm_solver pipeline sucessfully!")

    return pipe


def sampling(args, pipe, content_image=None, ref_style_image=None, ref_content_image=None):
    if not args.demo:
        os.makedirs(args.save_image_dir, exist_ok=True)
        # saving sampling config
        save_args_to_yaml(args=args, output_file=f"{args.save_image_dir}/sampling_config.yaml")

    if args.seed:
        set_seed(seed=args.seed)

    content_image, (ref_style_image, ref_content_image), content_image_pil = image_process(
        args=args,
        content_image=content_image,
        ref_style_image=ref_style_image,
        ref_content_image=ref_content_image,
    )
    if content_image == None:
        print(
            f"The content_character you provided is not in the ttf. \
                Please change the content_character or you can change the ttf."
        )
        return None

    with torch.no_grad():
        content_image = content_image.to(args.device)
        ref_style_image = ref_style_image.to(args.device)
        print(f"Sampling by DPM-Solver++ ......")
        start = time.time()
        images = pipe.generate(
            content_images=content_image,
            ref_style_image=ref_style_image,
            ref_content_image=ref_content_image,
            batch_size=1,
            order=args.order,
            num_inference_step=args.num_inference_steps,
            t_start=args.t_start,
            t_end=args.t_end,
            dm_size=args.content_image_size,
            algorithm_type=args.algorithm_type,
            skip_type=args.skip_type,
            method=args.method,
            correcting_x0_fn=args.correcting_x0_fn,
        )
        end = time.time()

        if args.save_image:
            print(f"Saving the image ......")
            save_single_image(save_dir=args.save_image_dir, image=images[0])
            if args.character_input:
                save_image_with_content_style(
                    save_dir=args.save_image_dir,
                    image=images[0],
                    content_image_pil=content_image_pil,
                    content_image_path=None,
                    style_image_path=args.style_image_path,
                    resolution=args.resolution,
                )
            else:
                save_image_with_content_style(
                    save_dir=args.save_image_dir,
                    image=images[0],
                    content_image_pil=None,
                    content_image_path=args.content_image_path,
                    style_image_path=args.style_image_path,
                    resolution=args.resolution,
                )
            print(f"Finish the sampling process, costing time {end - start}s")
        return images[0]


def sampling_kshot(args, pipe, xn_img, xr_imgs, yr_imgs, yn_img):
    if args.seed:
        set_seed(seed=args.seed)

    content_image, ref_content_image, ref_style_image, target_image = image_process_kshot(
        args=args, xn_img=xn_img, xr_imgs=xr_imgs, yr_imgs=yr_imgs, yn_img=yn_img
    )

    with torch.no_grad():
        content_image = content_image.to(args.device)
        ref_content_image = ref_content_image.to(args.device)
        ref_style_image = ref_style_image.to(args.device)
        target_image = target_image.to(args.device)
        # print(f"Sampling by DPM-Solver++ ......")
        start = time.time()
        images = pipe.generate(
            content_image=content_image,
            ref_style_image=ref_style_image,
            ref_content_image=ref_content_image,
            batch_size=1,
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

        if args.save_image:
            print(f"Saving the image ......")
            step = Path(args.ckpt_dir).stem.rsplit("_", maxsplit=1)[-1]
            if args.save_image_dir is None:
                p = Path(args.ckpt_dir).parent.parent / "output"
            else:
                p = Path(args.save_image_dir)
            p.mkdir(exist_ok=True)
            save_single_image(save_dir=args.save_image_dir, image=images[0])
            save_sample_images(
                pred_images=images,
                content_image=content_image,
                ref_content_image=ref_content_image,
                ref_style_image=ref_style_image,
                target_iamge=target_image,
                resolution=args.resolution,
                save_dir=args.save_image_dir,
                save_name=f"{step}_{args.content_ttf_name}_{args.content_character}_{args.ref_ttf_name}_{args.ref_character}",
            )
            print(f"Finish the sampling process, costing time {end - start}s")
            print(
                f"Saving at {args.save_image_dir}/{step}_{args.content_ttf_name}_{args.content_character}_{args.ref_ttf_name}_{args.ref_character}.jpg"
            )
        return images


def load_controlnet_pipeline(
    args, config_path="lllyasviel/sd-controlnet-canny", ckpt_path="runwayml/stable-diffusion-v1-5"
):
    # load controlnet model and pipeline
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        StableDiffusionControlNetPipeline,
        UniPCMultistepScheduler,
    )

    controlnet = ControlNetModel.from_pretrained(
        config_path, torch_dtype=torch.float16, cache_dir=f"{args.ckpt_dir}/controlnet"
    )
    print(f"Loaded ControlNet Model Successfully!")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        ckpt_path,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        cache_dir=f"{args.ckpt_dir}/controlnet_pipeline",
    )
    # faster
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    print(f"Loaded ControlNet Pipeline Successfully!")

    return pipe


def controlnet(text_prompt, pil_image, pipe):
    image = np.array(pil_image)
    # get canny image
    image = cv2.Canny(image=image, threshold1=100, threshold2=200)
    image = image[:, :, None]
    image = np.concatenate([image, image, image], axis=2)
    canny_image = Image.fromarray(image)

    seed = random.randint(0, 10000)
    generator = torch.manual_seed(seed)
    image = pipe(
        text_prompt, num_inference_steps=50, generator=generator, image=canny_image, output_type="pil"
    ).images[0]
    return image


def load_instructpix2pix_pipeline(args, ckpt_path="timbrooks/instruct-pix2pix"):
    from diffusers import (
        EulerAncestralDiscreteScheduler,
        StableDiffusionInstructPix2PixPipeline,
    )

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(ckpt_path, torch_dtype=torch.float16)
    pipe.to(args.device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    return pipe


def instructpix2pix(pil_image, text_prompt, pipe):
    image = pil_image.resize((512, 512))
    seed = random.randint(0, 10000)
    generator = torch.manual_seed(seed)
    image = pipe(
        prompt=text_prompt, image=image, generator=generator, num_inference_steps=20, image_guidance_scale=1.1
    ).images[0]

    return image


def parser_data(args):
    data_root = Path(args.data_root)
    with open(data_root / "meta" / "train_unis.json") as f:
        train_chars = json.load(f)[:800]
    with open(data_root / "meta" / "train_val_all_characters.json") as f:
        train_val_chars = json.load(f)

    # for char in args.ref_character + args.content_character:
    #     assert hex(ord(char))[2:].upper() in train_val_chars, f"{char} not in train_val_chars"

    img_p = data_root / "image"
    sf = {font.stem: font for split in ("content", "train") for font in (img_p / split).iterdir()}
    uf = {font.stem: font for font in (data_root / "image" / "val").iterdir()}

    all_f = ChainMap(sf, uf)
    xn = hex(ord(args.content_character))[2:].upper()
    xr = [hex(ord(char))[2:].upper() for char in args.ref_character]
    print(f"content_character: {args.content_character}, ref_character: {args.ref_character}")
    print(
        f"{'Seen' if args.ref_ttf_name in sf else 'Unseen'} font for ref_character"
        + "     "
        + f"{'Seen' if xn in train_chars else 'Unseen'} character for content_character"
    )
    xn_img = Image.open(all_f[args.content_ttf_name] / f"{xn}.png").convert("RGB")
    xr_imgs = [Image.open(all_f[args.content_ttf_name] / f"{char}.png").convert("RGB") for char in xr]
    yr_imgs = [Image.open(all_f[args.ref_ttf_name] / f"{char}.png").convert("RGB") for char in xr]
    yn_img = Image.open(all_f[args.ref_ttf_name] / f"{xn}.png").convert("RGB")
    return xn_img, xr_imgs, yr_imgs, yn_img


# def process_image(path, size):
#     files = os.listdir(path)
#     for file in files:
#         file_path = os.path.join(path, file)
#         image = load_image(file_path)
#         image = cut_image(image)
#         image = resize_image(image, size)
#         image = pad_image(image, size)
#         image.save(file_path)

pygame.init()


def font2image(font_p, word, size=128):
    img_p = Path(args.save_image_dir) / "char_img" / f"{font_p.stem}_{word}.png"
    if img_p.exists():
        return Image.open(img_p).convert("RGB")
    else:
        img_p.parent.mkdir(parents=True, exist_ok=True)
    AZ = [chr(i) for i in range(0x0041, 0x005A + 1)]
    font = pygame.font.Font(font_p, size)
    rtext = font.render(word, True, (0, 0, 0), (255, 255, 255))

    if word in AZ:  # for uppercase letter
        word = word + "+"
    pygame.image.save(rtext, img_p)
    return Image.open(img_p).convert("RGB")

    # remove_duplicated_images(output_path)
    # process_image(output_path, size)


def parser_data_ttf(args):
    xn = args.content_character
    xr = args.ref_character
    x_ttf = Path(args.x_ttf_path)
    y_ttf = Path(args.y_ttf_path)

    # x_ttf = load_ttf(x_ttf)
    # y_ttf = load_ttf(y_ttf)

    # xn_img = ttf2im(x_ttf, xn)
    # xr_imgs = [ttf2im(x_ttf, char) for char in xr]
    # yr_imgs = [ttf2im(y_ttf, char) for char in xr]
    # yn_img = ttf2im(y_ttf, xn)
    xn_img = font2image(x_ttf, xn)
    xr_imgs = [font2image(x_ttf, char) for char in xr]
    yr_imgs = [font2image(y_ttf, char) for char in xr]
    yn_img = font2image(y_ttf, xn)

    return xn_img, xr_imgs, yr_imgs, yn_img


def parser_data_test(args):
    if not args.character_input:
        xn_img = Image.open(args.content_image_path).convert("RGB")
        xr_imgs = Image.open(args.ref_image_path).convert("RGB")
        yr_imgs = Image.open(args.style_image_path).convert("RGB")
        yn_img = Image.open(args.target_image_path).convert("RGB")
        return xn_img, xr_imgs, yr_imgs, yn_img
    else:
        return parser_data_ttf(args)


def get_char_img(xn, xr, x_ttf_p, y_ttf_p):
    x_ttf = Path(x_ttf_p)
    y_ttf = Path(y_ttf_p)

    xn_img = font2image(x_ttf, xn)
    xr_imgs = [font2image(x_ttf, char) for char in xr]
    yr_imgs = [font2image(y_ttf, char) for char in xr]
    yn_img = font2image(y_ttf, xn)

    return xn_img, xr_imgs, yr_imgs, yn_img


# if __name__ == "__main__":
#     args = arg_parse()

#     # xn_img, xr_imgs, yr_imgs, yn_img = parser_data(args)
#     xn_img, xr_imgs, yr_imgs, yn_img = parser_data_test(args)

#     # load fontdiffuser pipeline
#     pipe = load_fstdiffuer_pipeline(args=args)
#     out_image = sampling_kshot(
#         args=args, pipe=pipe, xn_img=xn_img, xr_imgs=xr_imgs, yr_imgs=yr_imgs, yn_img=yn_img
#     )

if __name__ == "__main__":
    args = arg_parse()
    args.save_image = False
    # load fontdiffuser pipeline
    pipe = load_fstdiffuer_pipeline(args=args)

    poems = [
        "菩提本无树",
        "明镜亦非台",
        "本来无一物",
        "何处惹尘埃",
        "大漠孤烟直",
        "长河落日圆",
        "红豆生南国",
        "春来发几枝",
        "愿君多采撷",
        "此物最相思",
        "空山新雨后",
        "天气晚来秋",
        "明月松间照",
        "清泉石上流",
        "独坐幽篁里",
        "弹琴复长啸",
        "深林人不知",
        "明月来相照",
        "晚知清净理",
        "日与人群疏",
        "将候远山僧",
        "先期扫弊庐",
        "果从云峰里",
        "顾我蓬蒿居",
        "藉草饭松屑",
        "焚香看道书",
        "燃灯昼欲尽",
        "鸣磬夜方初",
        "一悟寂为乐",
        "此生闲有余",
        "思归何必深",
        "身世犹空虚",
        "采菊东篱下",
        "悠然见南山",
        "人生到处知何似",
        "应似飞鸿踏雪泥",
        "泥上偶然留指爪",
        "鸿飞那复计东西",
        "老僧已死成新塔",
        "坏壁无由见旧题",
        "往日崎岖还记否",
        "路长人困蹇驴嘶",
    ]
    ttf_root = Path("/home/xl/disk/dataset/FontGeneration/ttf")
    ttf = [p for p in (ttf_root / "train").iterdir()] + [p for p in (ttf_root / "val").iterdir()]
    x_ttf = ttf_root / "content" / "SIMSUN.TTC"

    np.random.seed(42)
    np.random.shuffle(ttf)

    for i, poem in enumerate(tqdm(poems[6:10])):
        # y_ttf = ttf[(i + 2 * len(poems)) % len(ttf)]
        y_ttf = ttf[(i + 3 * 42) % len(ttf)]
        for j, char in enumerate(poem):
            xn = char
            xr = poem[(j + 1) % len(poem)]
            xn_img, xr_imgs, yr_imgs, yn_img = get_char_img(xn=xn, xr=xr, x_ttf_p=x_ttf, y_ttf_p=y_ttf)
            out_image = sampling_kshot(
                args=args, pipe=pipe, xn_img=xn_img, xr_imgs=xr_imgs, yr_imgs=yr_imgs, yn_img=yn_img
            )
            save_dir = Path(args.save_image_dir) / "res3" / f"{y_ttf.stem}_{xn}.png"
            save_dir.parent.mkdir(parents=True, exist_ok=True)
            out_image[0].save(save_dir)
