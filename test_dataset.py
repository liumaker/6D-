# -*- coding: utf-8 -*-
from src.datasets.linemod_dataset import LinemodDataset

# 实例化数据集，读取 obj_01 (duck)
dataset = LinemodDataset(root_dir="dataset/linemod", obj_id=1)

# 获取第一张图像的数据
sample = dataset[0]

print("图像形状 (CHW):", sample["image"].shape)
print("掩码形状 (HW):", sample["mask"].shape)
print("相机内参:\n", sample["cam_K"])
print("旋转矩阵:\n", sample["R"])
print("平移向量:", sample["t"])