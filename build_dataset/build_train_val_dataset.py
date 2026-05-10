import argparse
import json
from pathlib import Path

import header

from utils import TTFont, load_ttf, ttf2im


def is_char_all_in_font(font_path, char_list):
    if font_path.suffix.lower() == ".ttf":
        TTFont_font = TTFont(font_path)
    elif font_path.suffix.lower() == ".ttc":
        TTFont_font = TTFont(font_path, fontNumber=0)
    else:
        raise ValueError("font_path must be .ttf or .ttc")
    cmap = TTFont_font["cmap"]

    unicode_map = cmap.tables[0].ttFont.getBestCmap()
    glyf_map = TTFont_font["glyf"]

    all_has = True
    not_has = []
    for char in char_list:
        has = False
        for subtable in cmap.tables:
            if ord(char) in subtable.cmap:
                if len(glyf_map[subtable.cmap[ord(char)]].getCoordinates(0)[0]) > 0:
                    has = True
        if not has:
            not_has.append(char)
            all_has = False

    # for char in char_list:
    #     if ord(char) not in unicode_map or not len(glyf_map[unicode_map[ord(char)]].getCoordinates(0)[0]) > 0:
    #         not_has.append(char)
    #         all_has = False
    if not all_has:
        print(f"font {font_path} doesn't have: ", not_has)
        return False
    else:
        print(f"font {font_path} has all of these characters.")
        return True


def build_font_folder(font_path, char_list, save_path):
    if not save_path.exists():
        save_path.mkdir(parents=True)
    font = load_ttf(font_path)
    for char in char_list:
        img = ttf2im(font=font, char=char)
        img.save(save_path / f"{hex(ord(char))[2:].upper()}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=Path, default=Path(f"/home/xl/disk/dataset/FontGeneration"))
    parser.add_argument("--check", type=bool, default=False)
    args = parser.parse_args()
    # split = "train"
    # split = "val"
    # split = "content"
    # meta_path = Path(f"/home/xl/disk/dataset/FontGeneration/meta")
    root_dir: Path = args.root_dir
    char_path = root_dir / "meta" / "train_val_all_characters.json"
    with open(char_path) as f:
        char_list = json.load(f)
        char_list = [chr(int(uni, 16)) for uni in char_list]
    for split in ["train", "val", "content"]:
        font_dir = root_dir / "ttf" / f"{split}"
        save_dir = root_dir / "image" / f"{split}"
        save_dir.mkdir(exist_ok=True, parents=True)

        for font_path in font_dir.iterdir():
            font_name = font_path.stem
            if (save_dir / font_name).exists():
                continue
            if args.check:
                all_in_font = is_char_all_in_font(font_path, char_list)
            else:
                all_in_font = True
            if all_in_font:
                build_font_folder(font_path, char_list, save_dir / font_name)
