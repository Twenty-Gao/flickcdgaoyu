import io
import os
import pickle
import tarfile
import urllib
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm
from transformers import AutoModel


class DINOv3_Encoder_Adapter(nn.Module):
    def __init__(self, model_path, out_dim=80):
        super().__init__()
        # 1. 实例化标准的 ViT-Large (不使用 features_only)
        self.vit = timm.create_model(
            'vit_large_patch16_224',
            pretrained=False,
            img_size=256
        )

        # 2. 加载权重并处理前缀
        state_dict = load_file(model_path)
        new_state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
        self.vit.load_state_dict(new_state_dict, strict=False)
        print(f"Loaded DINOv3 weights from {model_path}")

        # 3. 投影层将 1024 维映射到 FlickCD 的 80 维
        self.proj1 = nn.Conv2d(1024, out_dim, 1)
        self.proj2 = nn.Conv2d(1024, out_dim, 1)
        self.proj3 = nn.Conv2d(1024, out_dim, 1)

    def forward(self, x):
        # 1. 基础嵌入层
        x = self.vit.patch_embed(x)  # 得到形状 [B, 256, 1024]

        # 修复位置编码不匹配：pos_embed 通常是 [1, 257, 1024]
        # 我们只需要后 256 个位置的编码
        if self.vit.pos_embed is not None:
            # 这里的切片 [:, 1:, :] 是关键，跳过第一个 [CLS] 位置
            x = x + self.vit.pos_embed[:, 1:, :]

        x = self.vit.norm_pre(x)

        # 2. 遍历 Blocks 并捕获指定层 (保持不变)
        layers_out = []
        for i, block in enumerate(self.vit.blocks):
            x = block(x)
            if i in [7, 15, 23]:
                layers_out.append(x)

        # 3. 特征处理与尺度对齐
        features = []
        for i, f in enumerate(layers_out):
            # 注意：因为我们上面没加 [CLS] token，
            # 这里的 f 形状已经是 [B, 256, 1024]，不需要再执行 f[:, 1:, :]
            b, l, c = f.shape
            h = w = int(l ** 0.5)
            f = f.permute(0, 2, 1).reshape(b, c, h, w)

            # 保持原有的 interpolate 逻辑
            if i == 0:
                features.append(F.interpolate(self.proj1(f), size=(64, 64), mode='bilinear'))
            elif i == 1:
                features.append(F.interpolate(self.proj2(f), size=(32, 32), mode='bilinear'))
            elif i == 2:
                features.append(F.interpolate(self.proj3(f), size=(16, 16), mode='bilinear'))

        return features