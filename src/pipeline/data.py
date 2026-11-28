from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from anomalib.data.datasets.image.mvtecad2 import TestType, make_mvtec2_dataset
from anomalib.data.utils import read_image, read_mask

from .model import get_normalize

splits = {"train": ("train", TestType.PUBLIC), "validation": ("val", TestType.PUBLIC),
          "test_public": ("test", TestType.PUBLIC), "test_private": ("test", TestType.PRIVATE),
          "test_private_mixed": ("test", TestType.PRIVATE_MIXED)}


def get_files(data_folder, cls, split):
    df = make_mvtec2_dataset(Path(data_folder) / cls, split=splits[split][0], test_type=splits[split][1])
    return df.sort_values("image_path").reset_index(drop=True)


def load_msk(path, size):
    if not isinstance(path, str) or path == "":
        return torch.zeros(size, dtype=torch.bool)
    return read_mask(path, as_tensor=True).bool()


def pad_img(img, h, w):
    pad_h = max(0, h - img.shape[-2])
    pad_w = max(0, w - img.shape[-1])
    if pad_h > 0 or pad_w > 0:
        img = F.pad(img[None], (0, pad_w, 0, pad_h), mode="replicate")[0]
    return img


class CropDataset(Dataset):
    def __init__(self, files, crop):
        self.files = list(files)
        self.crop = crop
        self.norm = get_normalize()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = pad_img(read_image(self.files[i], as_tensor=True), self.crop, self.crop)
        top = int(torch.randint(0, img.shape[-2] - self.crop + 1, ()))
        left = int(torch.randint(0, img.shape[-1] - self.crop + 1, ()))
        return self.norm(img[:, top:top + self.crop, left:left + self.crop])
