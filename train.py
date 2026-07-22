# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.datasets.linemod_dataset import LinemodDataset
from models.pvnet.pvnet_model import PVNet

def train():
    # 1. Configuration
    root_dir = "dataset/linemod"
    obj_id = 1
    epochs = 10
    batch_size = 4
    lr = 0.001
    
    # 2. Load Dataset and Model
    dataset = LinemodDataset(root_dir=root_dir, obj_id=obj_id)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = PVNet(num_keypoints=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 3. Define Loss and Optimizer
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    print(f"Starting training on {device} for {epochs} epochs...")
    
    # 4. Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, samples in enumerate(dataloader):
            images = samples["image"].to(device)
            target_masks = samples["mask"].unsqueeze(1).to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Calculate Loss (Vertex map + Mask)
            # Resize target mask to match the model's output size (15x20)
            target_masks_resized = torch.nn.functional.interpolate(
                target_masks.float(), 
                size=outputs["mask_pred"].shape[2:],  # 动态获取输出的尺寸 [15, 20]
                mode='bilinear', 
                align_corners=False
            )
            
            loss_mask = criterion(outputs["mask_pred"], target_masks_resized)
            loss = loss_mask
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        avg_loss = running_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
    # 5. Save the model
    torch.save(model.state_dict(), "pvnet_linemod_obj01.pth")
    print("Training finished! Model saved as pvnet_linemod_obj01.pth")

if __name__ == "__main__":
    train()
