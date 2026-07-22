# -*- coding: utf-8 -*-
import torch
import cv2
import numpy as np
import trimesh
import os

from src.datasets.linemod_dataset import LinemodDataset
from models.pvnet.pvnet_model import PVNet
from ransac_voting import _batch_ransac_vote

def get_3d_keypoints_from_ply(ply_path):
    """
    从 .ply 文件中提取 8 个关键点 (AABB 包围盒角点)
    注意：这里返回的点是相对于 mesh.bounds 中心的相对坐标
    """
    mesh = trimesh.load(ply_path)
    
    # 获取包围盒边界
    bbox_min = mesh.bounds[0]
    bbox_max = mesh.bounds[1]
    
    # 计算 8 个角点
    points_3d = np.array([
        [bbox_min[0], bbox_min[1], bbox_max[2]], 
        [bbox_max[0], bbox_min[1], bbox_max[2]], 
        [bbox_max[0], bbox_max[1], bbox_max[2]], 
        [bbox_min[0], bbox_max[1], bbox_max[2]], 
        
        [bbox_min[0], bbox_min[1], bbox_min[2]], 
        [bbox_max[0], bbox_min[1], bbox_min[2]], 
        [bbox_max[0], bbox_max[1], bbox_min[2]], 
        [bbox_min[0], bbox_max[1], bbox_min[2]]  
    ], dtype=np.float64)
    
    # 【关键】PVNet 训练时通常会将模型中心化
    # 我们需要确保这里的 3D 点也是以 (0,0,0) 为中心的，否则 PnP 会出错
    center = (bbox_min + bbox_max) / 2.0
    points_3d -= center 
    
    return points_3d, center

def visualize_vertex():
    obj_id = 1 
    dataset = LinemodDataset(root_dir="dataset/linemod", obj_id=obj_id)
    model = PVNet(num_keypoints=8)
    
    model.load_state_dict(torch.load("pvnet_linemod_obj01.pth"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    sample = dataset[10]
    image_tensor = torch.from_numpy(sample["image"]).unsqueeze(0).to(device)
    gt_mask = sample["mask"]
    
    with torch.no_grad():
        outputs = model(image_tensor)
        
    h, w = gt_mask.shape[0], gt_mask.shape[1]
    
    # === RANSAC Voting ===
    mask_up = torch.nn.functional.interpolate(outputs["mask_pred"], size=(h, w), mode='bilinear')
    mask_up = (mask_up > 0.5).float().squeeze(1)
    
    vertex_up = torch.nn.functional.interpolate(outputs["vertex_map"], size=(h, w), mode='bilinear')
    vertex_up = vertex_up.view(1, 8, 2, h, w)
    
    pred_keypoints = _batch_ransac_vote(mask_up, vertex_up, k_num=100, inlier_thresh=0.99)
    
    img_vis = sample["image"].transpose(1, 2, 0) * 255.0
    img_vis = cv2.cvtColor(img_vis.astype(np.uint8), cv2.COLOR_RGB2BGR)
    
    kp_2d_pred = pred_keypoints[0].cpu().numpy() 
    for i in range(8):
        pt_y, pt_x = int(kp_2d_pred[i][0]), int(kp_2d_pred[i][1])
        cv2.circle(img_vis, (pt_x, pt_y), 5, (0, 255, 0), -1)
        cv2.putText(img_vis, str(i), (pt_x + 5, pt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
    # === PnP Pose Estimation ===
    ply_file_path = f"dataset/models/obj_{obj_id:06d}.ply" 
    
    if not os.path.exists(ply_file_path):
        print(f"❌ Error: PLY file not found at {ply_file_path}")
        return
        
    # 获取去中心化的 3D 点
    points_3d, mesh_center = get_3d_keypoints_from_ply(ply_file_path)
    
    if "cam_K" in sample:
        K = np.array(sample["cam_K"], dtype=np.float64)
    else:
        K = np.array([[572.4114, 0, 325.2611], [0, 573.5704, 242.0489], [0, 0, 1]], dtype=np.float64)
    
    points_2d = kp_2d_pred.astype(np.float64)
    
    success, rvec, tvec = cv2.solvePnP(points_3d, points_2d, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    
    if success:
        print("✅ PnP Success!")
        
        # 1. 绘制 3D 边界框 (使用青色以示区别)
        projected_points, _ = cv2.projectPoints(points_3d, rvec, tvec, K, None)
        projected_points = projected_points.reshape(-1, 2).astype(int)
        
        edges = [(0,1), (1,3), (3,2), (2,0), (4,5), (5,7), (7,6), (6,4), (0,4), (1,5), (2,6), (3,7)]
        for start, end in edges:
            p1 = tuple(projected_points[start])
            p2 = tuple(projected_points[end])
            cv2.line(img_vis, p1, p2, (255, 150, 0), 2) 
        
        # 2. 绘制坐标轴
        # 动态计算轴长：取物体直径的 1/3，避免轴太长或太短
        mesh = trimesh.load(ply_file_path)
        diameter = np.linalg.norm(mesh.extents) 
        axis_length = diameter / 3.0
        
        # 定义坐标轴：原点在 (0,0,0)，即物体的几何中心
        axis_points = np.float64([
            [0, 0, 0], 
            [axis_length, 0, 0], 
            [0, axis_length, 0], 
            [0, 0, axis_length]
        ])
        
        imgpts, _ = cv2.projectPoints(axis_points, rvec, tvec, K, None)
        
        origin = tuple(imgpts[0].ravel().astype(int))
        x_end = tuple(imgpts[1].ravel().astype(int))
        y_end = tuple(imgpts[2].ravel().astype(int))
        z_end = tuple(imgpts[3].ravel().astype(int))
        
        # X: 红, Y: 绿, Z: 蓝
        cv2.line(img_vis, origin, x_end, (0, 0, 255), 3) 
        cv2.line(img_vis, origin, y_end, (0, 255, 0), 3) 
        cv2.line(img_vis, origin, z_end, (255, 0, 0), 3) 
        
        cv2.imwrite("pose_result_final.png", img_vis)
        print("Saved final pose visualization as 'pose_result_final.png'")
        
    else:
        print("❌ PnP Failed.")

if __name__ == "__main__":
    visualize_vertex()