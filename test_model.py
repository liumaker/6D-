# -*- coding: utf-8 -*-
import torch
from models.pvnet.pvnet_model import PVNet

# Initialize model (predict 8 keypoints)
model = PVNet(num_keypoints=8)

# Create dummy input: Batch=2, Channels=3, Height=480, Width=640
dummy_input = torch.randn(2, 3, 480, 640)

# Forward pass
model.eval()
with torch.no_grad():
    outputs = model(dummy_input)

print("Vertex map shape:", outputs["vertex_map"].shape)
print("Mask pred shape:", outputs["mask_pred"].shape)
