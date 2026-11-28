import os
from pathlib import Path

folder = Path(__file__).resolve().parents[1]
data_path = Path(os.environ.get("MVTEC_AD2_ROOT", folder.parent / "src" / "data" / "mvtec_ad_2"))
runs_path = Path(os.environ.get("L2BT_RUNS", folder / "runs"))

classes = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]

backbones = {
    "dinov2": {"name": None, "crop": 1036},
    "dinov3": {"name": "vit_base_patch16_dinov3.lvd1689m", "crop": 1024},
}

epochs = 50
batch_size = 4
lr = 1e-4
seed = 42
std_k = 3.0

limits = [0.30, 0.10, 0.05, 0.01]
columns = ["AUPRO@30%", "AUPRO@10%", "AUPRO@5%", "AUPRO@1%",
           "P-AUROC", "I-AUROC", "P-AUPR", "I-AUPR", "P-F1max", "I-F1max"]

def get_folder(backbone, cls, root=None):
    return Path(root or runs_path) / backbone / cls
