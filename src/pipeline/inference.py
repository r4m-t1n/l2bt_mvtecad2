import itertools
import math

import torch

from .data import pad_img


def get_offsets(total, tile):
    n = math.ceil(total / tile)
    if n == 1:
        return [0]
    return sorted({round(i * (total - tile) / (n - 1)) for i in range(n)})


def get_ranges(offsets, tile, total):
    cuts = [0] + [(offsets[i + 1] + offsets[i] + tile) // 2 for i in range(len(offsets) - 1)] + [total]
    return list(zip(cuts[:-1], cuts[1:]))


@torch.no_grad()
def predict_map(model, img, crop, norm, device, tile_batch=2):
    patch = int(model.teacher.patch_size)
    h, w = img.shape[-2], img.shape[-1]
    new_h = max(math.ceil(h / patch) * patch, crop)
    new_w = max(math.ceil(w / patch) * patch, crop)
    x = norm(pad_img(img, new_h, new_w))

    grid_h, grid_w = new_h // patch, new_w // patch
    t = crop // patch
    rows = get_offsets(grid_h, t)
    cols = get_offsets(grid_w, t)
    row_ranges = get_ranges(rows, t, grid_h)
    col_ranges = get_ranges(cols, t, grid_w)
    tiles = list(itertools.product(range(len(rows)), range(len(cols))))

    full = None
    for start in range(0, len(tiles), tile_batch):
        batch_tiles = tiles[start:start + tile_batch]
        batch = torch.stack([x[:, rows[i] * patch:(rows[i] + t) * patch, cols[j] * patch:(cols[j] + t) * patch]
                             for i, j in batch_tiles])
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            mid, last = model.extract_teacher_features(batch.to(device))
            pred_mid, pred_last = model.predict_student_features(mid, last)
        outs = [o.float().view(len(batch_tiles), t, t, -1) for o in [mid, last, pred_mid, pred_last]]
        if full is None:
            full = [torch.empty(grid_h, grid_w, o.shape[-1], device=device) for o in outs]
        for b, (i, j) in enumerate(batch_tiles):
            r0, r1 = row_ranges[i]
            c0, c1 = col_ranges[j]
            for n in range(4):
                full[n][r0:r1, c0:c1] = outs[n][b, r0 - rows[i]:r1 - rows[i], c0 - cols[j]:c1 - cols[j]]

    full = [f.reshape(1, grid_h * grid_w, -1) for f in full]
    gen = model.anomaly_map_generator
    amap, _ = gen(*full, output_size=(new_h, new_w))
    amap = amap[..., :h, :w].contiguous()
    return amap[0, 0].cpu(), float(gen._score_topk_mean(amap)[0])
