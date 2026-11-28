import json

import numpy as np
import pandas as pd

from .config import backbones, classes, columns, limits, runs_path, get_folder
from .metrics import PixelHist, get_class_f1, get_image_scores, get_pixel_scores, get_seg_f1

nice_names = {"can": "Can", "fabric": "Fabric", "fruit_jelly": "Fruit Jelly", "rice": "Rice",
              "sheet_metal": "Sheet Metal", "vial": "Vial", "wallplugs": "Wallplugs", "walnuts": "Walnuts"}
titles = {"dinov2": "DINOv2 ViT-B/14", "dinov3": "DINOv3 ViT-B/16"}
all_cols = columns + ["SegF1", "ClassF1"]


def eval_class(folder):
    hist = PixelHist(dict(np.load(folder / "test_public_counts.npz")))
    df = pd.read_csv(folder / "test_public_scores.csv")
    res = get_pixel_scores(hist, limits)
    res.update(get_image_scores(df.score, df.label))
    thr = json.loads((folder / "validation.json").read_text())["threshold"]
    res["threshold"] = thr
    res["SegF1"] = get_seg_f1(hist, thr)
    res["ClassF1"] = get_class_f1(df.map_max, df.label, thr)
    (folder / "results.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    parts = []
    for backbone in backbones:
        results = {c: eval_class(get_folder(backbone, c)) for c in classes
                   if (get_folder(backbone, c) / "test_public.json").exists()}
        if len(results) == 0:
            continue
        lines = [f"### L2BT, {titles[backbone]} — MVTec AD 2 test_public ({len(results)}/8 classes)", "",
                 "| Class | " + " | ".join(all_cols) + " |", "|---" * (len(all_cols) + 1) + "|"]
        for c in results:
            lines.append(f"| {nice_names[c]} | " + " | ".join(f"{results[c][col]:.3f}" for col in all_cols) + " |")
        lines.append("| **Average** | " + " | ".join(f"**{np.mean([results[c][col] for c in results]):.3f}**" for col in all_cols) + " |")
        parts.append("\n".join(lines))
    text = "# Results\n\nSegF1/ClassF1: threshold = validation mean + 3 std (MVTec AD 2 protocol).\n\n" + "\n\n".join(parts)
    runs_path.mkdir(parents=True, exist_ok=True)
    (runs_path / "RESULTS.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
