import copy
import os

import cv2
import numpy as np

try:
    import pygame
    import pygame.freetype
except:
    print("No pygame installed")
    pass
from pathlib import Path

import torch
import torchvision.transforms as transforms
import yaml
from fontTools.ttLib import TTFont
from PIL import Image


def save_args_to_yaml(args, output_file):
    # Convert args namespace to a dictionary
    args_dict = vars(args)

    # Write the dictionary to a YAML file
    with open(output_file, "w") as yaml_file:
        yaml.dump(args_dict, yaml_file, default_flow_style=False)


def save_single_image(save_dir, image):

    save_path = f"{save_dir}/out_single.png"
    image.save(save_path)


def save_image_with_content_style(
    save_dir, image, content_image_pil, content_image_path, style_image_path, resolution
):

    new_image = Image.new("RGB", (resolution * 3, resolution))
    if content_image_pil is not None:
        content_image = content_image_pil
    else:
        content_image = (
            Image.open(content_image_path).convert("RGB").resize((resolution, resolution), Image.BILINEAR)
        )
    style_image = Image.open(style_image_path).convert("RGB").resize((resolution, resolution), Image.BILINEAR)

    new_image.paste(content_image, (0, 0))
    new_image.paste(style_image, (resolution, 0))
    new_image.paste(image, (resolution * 2, 0))

    save_path = f"{save_dir}/out_with_cs.jpg"
    new_image.save(save_path)


def x0_from_epsilon(scheduler, noise_pred, x_t, timesteps):
    """Return the x_0 from epsilon"""
    batch_size = noise_pred.shape[0]
    for i in range(batch_size):
        noise_pred_i = noise_pred[i]
        noise_pred_i = noise_pred_i[None, :]
        t = timesteps[i]
        x_t_i = x_t[i]
        x_t_i = x_t_i[None, :]

        pred_original_sample_i = scheduler.step(
            model_output=noise_pred_i,
            timestep=t,
            sample=x_t_i,
            # predict_epsilon=True,
            generator=None,
            return_dict=True,
        ).pred_original_sample
        if i == 0:
            pred_original_sample = pred_original_sample_i
        else:
            pred_original_sample = torch.cat((pred_original_sample, pred_original_sample_i), dim=0)

    return pred_original_sample


def reNormalize_img(pred_original_sample):
    pred_original_sample = (pred_original_sample / 2 + 0.5).clamp(0, 1)

    return pred_original_sample


def normalize_mean_std(image):
    transforms_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    image = transforms_norm(image)

    return image


def is_char_in_font(font_path, char):
    TTFont_font = TTFont(font_path)
    cmap = TTFont_font["cmap"]
    for subtable in cmap.tables:
        if ord(char) in subtable.cmap:
            return True
    return False


def load_ttf(ttf_path, fsize=128):
    pygame.init()

    font = pygame.freetype.Font(ttf_path, size=fsize)
    return font


def ttf2im(font, char, fsize=128):

    try:
        surface, _ = font.render(char)
    except:
        print("No glyph for char {}".format(char))
        return
    bg = np.full((fsize, fsize), 255)
    imo = pygame.surfarray.pixels_alpha(surface).transpose(1, 0)
    imo = 255 - np.array(Image.fromarray(imo))
    im = copy.deepcopy(bg)
    h, w = imo.shape[:2]
    if h > fsize:
        h, w = fsize, round(w * fsize / h)
        imo = cv2.resize(imo, (w, h))
    if w > fsize:
        h, w = round(h * fsize / w), fsize
        imo = cv2.resize(imo, (w, h))
    x, y = round((fsize - w) / 2), round((fsize - h) / 2)
    im[y : h + y, x : x + w] = imo
    pil_im = Image.fromarray(im.astype("uint8")).convert("RGB")

    return pil_im


class TrainState:
    def __init__(self):
        self.state = {}

    def __getattr__(self, name):
        return self.state.get(name)

    def __setattr__(self, name, value):
        if name == "state":
            super().__setattr__(name, value)
        else:
            self.state[name] = value

    def set_state(self, **kwargs):
        self.state.update(kwargs)

    def state_dict(self):
        return self.state

    def load_state_dict(self, state_dict):
        self.state = {k: v for k, v in state_dict.items()}


def save_sample_images(
    pred_images,
    content_image,
    ref_content_image,
    ref_style_image,
    target_iamge,
    resolution,
    save_dir,
    save_name="sample",
):
    if ref_style_image.dim() == 4:
        # B C H W -> B K C H W
        ref_style_image = ref_style_image.unsqueeze(1)
        ref_content_image = ref_content_image.unsqueeze(1)
        B, K = ref_style_image.shape[:2]
    else:
        B, K = ref_style_image.shape[:2]
    # B K C H W -> B K H W C
    ref_style_image = ref_style_image.permute(0, 1, 3, 4, 2).cpu().numpy()
    ref_content_image = ref_content_image.permute(0, 1, 3, 4, 2).cpu().numpy()
    # B C H W -> B H W C
    content_image = content_image.permute(0, 2, 3, 1).cpu().numpy()
    target_iamge = target_iamge.permute(0, 2, 3, 1).cpu().numpy()
    content_image = (content_image * 255).round().astype("uint8")
    target_iamge = (target_iamge * 255).round().astype("uint8")
    ref_content_image = (ref_content_image * 255).round().astype("uint8")
    ref_style_image = (ref_style_image * 255).round().astype("uint8")

    new_image = Image.new("RGB", (resolution * (3 + K * 2), resolution * B))
    for i in range(B):
        yn_p = pred_images[i].resize((resolution, resolution), Image.BILINEAR)
        xn = Image.fromarray(content_image[i]).convert("RGB").resize((resolution, resolution), Image.BILINEAR)
        xr = [
            Image.fromarray(ref_content_image[i][k])
            .convert("RGB")
            .resize((resolution, resolution), Image.BILINEAR)
            for k in range(K)
        ]
        yr = [
            Image.fromarray(ref_style_image[i][k])
            .convert("RGB")
            .resize((resolution, resolution), Image.BILINEAR)
            for k in range(K)
        ]
        yn = Image.fromarray(target_iamge[i]).convert("RGB").resize((resolution, resolution), Image.BILINEAR)
        new_image.paste(xn, (0, resolution * i))
        for k in range(K):
            new_image.paste(xr[k], (resolution * (k * 2 + 1), resolution * i))
            new_image.paste(yr[k], (resolution * (k * 2 + 1 + 1), resolution * i))
        new_image.paste(yn, (resolution * (K * 2 + 1), resolution * i))
        new_image.paste(yn_p, (resolution * (K * 2 + 2), resolution * i))

    save_path = Path(save_dir) / f"{save_name}.jpg"
    new_image.save(save_path)


def save_checkpoint(trainstate: TrainState, accelerator, **kwargs):
    trainstate.set_state(**kwargs)
    accelerator.save_state()
