# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torchvision.models as models

class PVNet(nn.Module):
    def __init__(self, num_keypoints, num_classes=1):
        """
        Args:
            num_keypoints: number of 2D keypoints to predict
            num_classes: number of object classes (set to 1 for single object)
        """
        super(PVNet, self).__init__()
        self.num_keypoints = num_keypoints
        
        # 1. Use ResNet18 as backbone to extract features
        resnet = models.resnet18(pretrained=True)
        # Remove the final classification and pooling layers
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # 2. Vertex map prediction head
        # Each keypoint needs x and y directions, so channels = num_keypoints * 2
        self.vertex_head = nn.Conv2d(512, num_keypoints * 2, kernel_size=1)
        
        # 3. Mask prediction head
        # Used to segment foreground (object) and background
        self.mask_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, x):
        # x shape: [Batch, 3, H, W]
        features = self.backbone(x)  # [Batch, 512, H/32, W/32]
        
        # Predict keypoint voting field
        vertex_map = self.vertex_head(features)  # [Batch, num_keypoints*2, H/32, W/32]
        
        # Predict mask
        mask_pred = self.mask_head(features)     # [Batch, 1, H/32, W/32]
        
        return {
            "vertex_map": vertex_map,
            "mask_pred": mask_pred
        }
