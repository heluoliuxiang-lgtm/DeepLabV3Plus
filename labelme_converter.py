import base64
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
from labelme import utils


def get_voc_palette(num_cls=256):
    palette = [0] * (num_cls * 3)
    for j in range(num_cls):
        lab = j
        for i in range(8):
            palette[j * 3 + 0] |= (((lab >> 0) & 1) << (7 - i))
            palette[j * 3 + 1] |= (((lab >> 1) & 1) << (7 - i))
            palette[j * 3 + 2] |= (((lab >> 2) & 1) << (7 - i))
            lab >>= 3
    return palette


# Label ids. 0 is background.
LABEL_NAMES = [
    "_background_",
    "spalling",
]

LABEL_NAME_TO_VALUE = {name: idx for idx, name in enumerate(LABEL_NAMES)}

VOC_ROOT = Path("VOCdevkit-1/VOC2012")
JSON_DIR = VOC_ROOT / "JPEGImages"
OUTPUT_DIR = VOC_ROOT / "SegmentationClass"
IMAGE_SETS_DIR = VOC_ROOT / "ImageSets" / "Segmentation"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
TRAIN_RATIO = 0.8
VAL_RATIO = 0.2
TEST_RATIO = 0.0


def normalize_image_path(raw_path):
    if not raw_path:
        return None
    return Path(str(raw_path).replace("\\", "/"))


def candidate_image_paths(json_path, image_path_value):
    """Return likely image paths for a LabelMe json file."""
    candidates = []
    raw_path = normalize_image_path(image_path_value)

    if raw_path is not None:
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.append(json_path.parent / raw_path)
            # Some json files store ../xx.png even though the image is beside the json.
            candidates.append(json_path.parent / raw_path.name)
            candidates.append(VOC_ROOT / raw_path)
            candidates.append(VOC_ROOT / raw_path.name)

    for ext in IMAGE_EXTS:
        candidates.append(json_path.with_suffix(ext))
        candidates.append(json_path.with_suffix(ext.upper()))

    seen = set()
    unique = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def find_image_path(json_path, image_path_value):
    for path in candidate_image_paths(json_path, image_path_value):
        if path.is_file():
            return path
    return None


def load_image_array(data, json_path):
    """Load image array from embedded imageData or from the image file."""
    image_data = data.get("imageData")
    if image_data:
        return utils.img_b64_to_arr(image_data)

    image_path = find_image_path(json_path, data.get("imagePath"))
    if image_path is None:
        tried = "\n".join(f"  - {p}" for p in candidate_image_paths(json_path, data.get("imagePath")))
        raise FileNotFoundError(
            f"Cannot find image for {json_path}. imagePath={data.get('imagePath')!r}\n"
            f"Tried:\n{tried}"
        )

    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"))


def convert_one_json(json_path, palette):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img = load_image_array(data, json_path)
    label_img, _ = utils.shapes_to_label(img.shape, data["shapes"], LABEL_NAME_TO_VALUE)

    label_pil = Image.fromarray(label_img.astype(np.uint8), mode="P")
    label_pil.putpalette(palette)

    out_path = OUTPUT_DIR / f"{json_path.stem}.png"
    label_pil.save(out_path)
    return out_path


def write_split_files(stems):
    random.shuffle(stems)

    train_size = int(len(stems) * TRAIN_RATIO)
    val_size = int(len(stems) * VAL_RATIO)

    train_stems = stems[:train_size]
    val_stems = stems[train_size:train_size + val_size]
    test_stems = stems[train_size + val_size:]

    splits = {
        "train.txt": train_stems,
        "val.txt": val_stems,
        "test.txt": test_stems,
    }

    for filename, split_stems in splits.items():
        with open(IMAGE_SETS_DIR / filename, "w", encoding="utf-8") as f:
            for stem in split_stems:
                f.write(f"{stem}\n")

    print(
        f"[OK] split files generated: "
        f"train={len(train_stems)}, val={len(val_stems)}, test={len(test_stems)}"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_SETS_DIR.mkdir(parents=True, exist_ok=True)

    palette = get_voc_palette(256)
    json_files = sorted(JSON_DIR.glob("*.json"))

    if not json_files:
        raise RuntimeError(f"No json files found in: {JSON_DIR}")

    success_stems = []
    failed = 0

    for json_path in json_files:
        try:
            out_path = convert_one_json(json_path, palette)
            success_stems.append(json_path.stem)
            print(f"[OK] Converted: {json_path} -> {out_path}")
        except Exception as e:
            failed += 1
            print(f"[ERR] Error processing {json_path}: {e}")

    if not success_stems:
        raise RuntimeError("No masks were converted successfully; split files were not updated.")

    write_split_files(success_stems)

    print(f"[DONE] converted={len(success_stems)}, failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
