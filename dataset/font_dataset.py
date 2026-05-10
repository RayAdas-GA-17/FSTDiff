import json
from pathlib import Path

import numpy as np
import torch as th
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset


def get_nonorm_transform(resolution):
    nonorm_transform = transforms.Compose(
        [
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ]
    )
    return nonorm_transform


class FontDataset(Dataset):
    """
    The dataset of font generation
    data root
    ├── Chinese_characters_3755.txt
    ├── image
    │   ├── content
    │   │   ├── *
    |   |       ├── *.png
    │   ├── train
    │   │   ├── *
    │   │       ├── *.png
    │   └── val
    │       ├── *
    |           ├── *.png
    ├── meta
    │   ├── train_unis.json
    │   ├── train_val_all_characters.json
    │   └── val_unis.json
    └── ttf
        ├── content
        │   ├── *.TTF
        ├── train
        │   ├── *.TTF
        └── val
            ├── *.TTF

    """

    def __init__(self, args, transforms=None, is_train=False, k_shot=1, scr=False):
        super().__init__()
        self.root = Path(args.data_root)
        self.scr = scr
        if self.scr:
            self.num_neg = args.num_neg

        # Get Data path
        self.transforms = transforms
        self.nonorm_transforms = get_nonorm_transform(args.resolution)
        self.is_train = is_train
        self.k_shot = k_shot
        split = "train" if is_train else "val"
        with open(self.root / "meta" / f"{split}_unis.json") as f:
            self.char_list = json.load(f)
        if split == "train":
            self.char_list = self.char_list[:800]
        else:
            self.char_list = self.char_list[:100]
        font_path = self.root / "image" / split
        # self.font2path = {font.stem: font for font in font_path.iterdir()}
        # self.font_name = list(self.font2path.keys())
        self.font_path = list(font_path.iterdir())
        self.content_font_path = list((self.root / "image" / "content").iterdir())
        # self.content_font_path = [self.root / "image" / "content" / "SIMSUN"]
        self.content_font_path += self.font_path
        self.font_num = len(self.font_path)
        self.char_num = len(self.char_list)
        self.font_ids = np.arange(self.font_num)

    def __getitem__(self, index):
        # font_id, char_id = index // self.char_num, index % self.char_num
        font_id, char_id = index % self.font_num, index // self.font_num
        # font_name = self.font_name[font_id]
        font_path = self.font_path[font_id]
        char = self.char_list[char_id]
        # size + 1 为了除掉目标字符
        ref_char = np.random.choice(self.char_list, size=self.k_shot + 1, replace=False).tolist()
        if char in ref_char:
            ref_char.remove(char)
        else:
            ref_char = ref_char[:-1]

        # 0.5 的概率使用内容字体 0.5 的概率使用风格字体
        # if np.random.rand() < 0.5:
        #     content_path = np.random.choice(self.font_path)
        # else:
        #     content_path = np.random.choice(self.content_font_path)
        # content_path = self.content_font_path[0]
        content_path = np.random.choice(self.content_font_path)

        yn_p = font_path / f"{char}.png"  # target image
        yr_p = [font_path / f"{char}.png" for char in ref_char]  # reference image
        xn_p = content_path / f"{char}.png"  # content image
        xr_p = [content_path / f"{char}.png" for char in ref_char]  # content of reference image

        yn = Image.open(yn_p).convert("RGB")
        yr = [Image.open(p).convert("RGB") for p in yr_p]
        xn = Image.open(xn_p).convert("RGB")
        xr = [Image.open(p).convert("RGB") for p in xr_p]

        nonorm_target_image = self.nonorm_transforms(yn)

        if self.transforms is not None:
            xn = self.transforms["target_image"](xn)
            xr = [self.transforms["style_image"](i) for i in xr]
            xr = th.stack(xr) if self.k_shot > 1 else xr[0]
            yr = [self.transforms["style_image"](i) for i in yr]
            yr = th.stack(yr) if self.k_shot > 1 else yr[0]
            yn = self.transforms["target_image"](yn)

        sample = {
            "content_image": xn,
            "ref_content_image": xr,
            "ref_style_image": yr,
            "target_image": yn,
            "target_image_path": yn_p,
            "nonorm_target_image": nonorm_target_image,
        }

        if self.scr:
            # Get neg image from the different style of the same content
            neg_font_ids = np.random.choice(self.font_ids, size=self.num_neg + 1, replace=False).tolist()
            if font_id in neg_font_ids:
                neg_font_ids.remove(font_id)
            else:
                neg_font_ids = neg_font_ids[:-1]
            neg_imgs = [Image.open(self.font_path[i] / f"{char}.png").convert("RGB") for i in neg_font_ids]
            neg_imgs = [self.transforms["target_image"](i) for i in neg_imgs]
            neg_imgs = th.stack(neg_imgs)
            sample["neg_images"] = neg_imgs

        return sample

    def __len__(self):
        return self.font_num * len(self.char_list)
