"""Extract features for the recyclable-waste classifier.

Usage:
  python features.py --trashnet /path/to/dataset-resized --out feats/trashnet.npz
  python features.py --photos   /path/to/my_photos      --out feats/myphotos.npz

Each output .npz holds, for every image:
  raw     : 32x32 RGB pixels, flattened (3072-d), scaled to [0,1]
  resnet  : ResNet50 (ImageNet) global-average-pooled features (2048-d)
  mobile  : MobileNetV2 (ImageNet) global-average-pooled features (1280-d)
  y       : integer label (index into CLASSES)
  paths   : file paths, so predictions can be traced back to photos
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageOps

CLASSES = ["glass", "metal", "paper", "plastic"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".webp")


def map_label(folder_name):
    """Map a source folder name to one of our 4 classes, or None to skip it.

    TrashNet has 6 folders: cardboard, glass, metal, paper, plastic, trash.
    Our app predicts the bin an item goes into, so cardboard goes with paper
    (same recycling stream) and the mixed 'trash' folder is dropped because it
    is not one material.
    """
    name = folder_name.lower()
    if name == "cardboard":
        return CLASSES.index("paper")
    if name in CLASSES:
        return CLASSES.index(name)
    return None


def list_images(root):
    items = []
    for folder in sorted(os.listdir(root)):
        d = os.path.join(root, folder)
        if not os.path.isdir(d):
            continue
        y = map_label(folder)
        if y is None:
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXTS) and not f.startswith("."):
                items.append((os.path.join(d, f), y))
    return items


def load_rgb(path):
    if path.lower().endswith(".heic"):
        import pillow_heif  # iPhone photos

        pillow_heif.register_heif_opener()
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)  # phone photos store rotation in EXIF
    return im.convert("RGB")


def center_square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--trashnet")
    g.add_argument("--photos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2, resnet50

    root = args.trashnet or args.photos
    items = list_images(root)
    print(f"{len(items)} images from {root}")

    nets = {
        "resnet": (resnet50.ResNet50(weights="imagenet", include_top=False, pooling="avg"),
                   resnet50.preprocess_input),
        "mobile": (mobilenet_v2.MobileNetV2(weights="imagenet", include_top=False, pooling="avg"),
                   mobilenet_v2.preprocess_input),
    }

    raw, feats = [], {k: [] for k in nets}
    for i in range(0, len(items), args.batch):
        batch = [center_square(load_rgb(p)) for p, _ in items[i:i + args.batch]]
        raw += [np.asarray(im.resize((32, 32)), dtype=np.float32).ravel() / 255.0 for im in batch]
        x224 = np.stack([np.asarray(im.resize((224, 224)), dtype=np.float32) for im in batch])
        for k, (net, prep) in nets.items():
            feats[k].append(net.predict(prep(x224.copy()), verbose=0))
        print(f"  {min(i + args.batch, len(items))}/{len(items)}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        raw=np.stack(raw),
        resnet=np.concatenate(feats["resnet"]),
        mobile=np.concatenate(feats["mobile"]),
        y=np.array([y for _, y in items]),
        paths=np.array([p for p, _ in items]),
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
