import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from anomalib.data.utils import read_image

from .config import backbones, classes, data_path, runs_path, seed, std_k, get_folder
from .data import get_files, load_msk
from .inference import predict_map
from .metrics import PixelHist, to_bits
from .model import make_model, get_normalize, set_seed


class ImgDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = read_image(row.image_path, as_tensor=True)
        return i, img, load_msk(row.mask_path, img.shape[-2:])


def run_images(model, df, args, dev):
    crop = backbones[args.backbone]["crop"]
    norm = get_normalize()
    start = time.time()
    loader = DataLoader(ImgDataset(df), batch_size=None, num_workers=args.workers)
    for k, (i, img, msk) in enumerate(loader, 1):
        amap, score = predict_map(model, img, crop, norm, dev, args.tile_batch)
        yield df.iloc[i], amap, score, msk.numpy()
        if k % 20 == 0 or k == len(df):
            per_img = (time.time() - start) / k
            print(f"[predict] {args.backbone}/{args.category} {k}/{len(df)}  {per_img:.2f} s/img  "
                  f"eta {per_img * (len(df) - k) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=sorted(backbones), required=True)
    parser.add_argument("--category", choices=classes, required=True)
    parser.add_argument("--splits", default="validation,test_public", help="validation,test_public,private")
    parser.add_argument("--tile-batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--data-root", default=str(data_path))
    parser.add_argument("--runs", default=str(runs_path))
    args = parser.parse_args()

    save_dir = get_folder(args.backbone, args.category, args.runs)
    splits = args.splits.replace("private", "test_private,test_private_mixed").split(",")
    if any(s.startswith("test_private") for s in splits) and not (save_dir / "validation.json").exists():
        splits.insert(0, "validation")
    todo = [s for s in splits if not (save_dir / (s + ".json")).exists()]
    if len(todo) == 0:
        return

    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(args.backbone).to(dev).eval().model
    model.load_state_dict(torch.load(save_dir / "students.pt", map_location="cpu")["students"], strict=False)

    for split in todo:
        df = get_files(Path(args.data_root), args.category, split)
        rows = []
        hist = PixelHist()
        s1 = 0.0
        s2 = 0.0
        n = 0.0
        if split.startswith("test_private"):
            thr = json.loads((save_dir / "validation.json").read_text())["threshold"]
            map_dir = save_dir.parent / "submission" / "anomaly_images" / args.category / split
            png_dir = save_dir.parent / "submission" / "anomaly_images_thresholded" / args.category / split
            map_dir.mkdir(parents=True, exist_ok=True)
            png_dir.mkdir(parents=True, exist_ok=True)

        for row, amap, score, msk in run_images(model, df, args, dev):
            bits = to_bits(amap)
            rows.append({"image": Path(row.image_path).name, "label": int(row.label_index), "score": score,
                         "map_max": float(bits.max().view(np.float16))})
            if split == "validation":
                v = bits.view(np.float16).astype(np.float64)
                s1 = s1 + v.sum()
                s2 = s2 + np.square(v).sum()
                n = n + v.size
            elif split == "test_public":
                hist.add(bits, msk)
            else:
                f16 = bits.view(np.float16)
                name = Path(row.image_path).stem
                tifffile.imwrite(map_dir / (name + ".tiff"), f16)
                Image.fromarray(np.where(f16 > thr, 255, 0).astype(np.uint8)).save(png_dir / (name + ".png"))

        pd.DataFrame(rows).to_csv(save_dir / (split + "_scores.csv"), index=False)
        info = {"images": len(rows)}
        if split == "validation":
            mean = s1 / n
            std = float(np.sqrt(max(s2 / n - (s1 / n) ** 2, 0.0)))
            info.update(mean=mean, std=std, k=std_k, threshold=mean + std_k * std)
            print(f"[predict] segmentation threshold = {info['threshold']:.5f}")
        elif split == "test_public":
            np.savez_compressed(save_dir / "test_public_counts.npz", **hist.save_dict())
        (save_dir / (split + ".json")).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
