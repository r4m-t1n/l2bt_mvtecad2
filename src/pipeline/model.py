import os

import torch
from torchvision.transforms.v2 import Normalize
from anomalib.models.components.feature_extractors import TimmFeatureExtractor
from anomalib.models.image import L2BT

from .config import backbones, lr


def set_seed(s):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(s)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_model(backbone, learning_rate=lr):
    l2bt = L2BT(lr=learning_rate, pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
    name = backbones[backbone]["name"]
    teacher = l2bt.model.teacher
    if name != None:
        fe = TimmFeatureExtractor(backbone=name, layers=["blocks." + str(i) for i in teacher.layers], pre_trained=True,
                                  requires_grad=False, output_fmt="NLC", return_class_token=False, norm=True,
                                  dynamic_img_size=True)
        teacher.fe = fe
        teacher.patch_size = fe.patch_size
        l2bt.model.anomaly_map_generator.patch_size = int(fe.patch_size)
    teacher.requires_grad_(False)
    return l2bt


def get_normalize():
    return [t for t in L2BT.configure_pre_processor().transform.transforms if isinstance(t, Normalize)][0]


def get_students(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(("backward_net.", "forward_net."))}
