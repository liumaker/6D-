# -*- coding: utf-8 -*-
import torch
import cv2
import numpy as np
from src.datasets.linemod_dataset import LinemodDataset
from models.pvnet.pvnet_model import PVNet
from ransac_voting import _batch_ransac_vote

def visualize_vertex():
    # 1. Load dataset and model
    # 注意：确保 root_dir 路径正确，且 obj_id=1 对应的是 'ape'
    dataset = LinemodDataset(root_dir="dataset/linemod", obj_id=1)
    model = PVNet(num_keypoints=8)
    
    # Load the trained weights
    model.load_state_dict(torch.load("pvnet_linemod_obj01.pth"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # 2. Get a test sample
    sample = dataset[10]
    image_tensor = torch.from_numpy(sample["image"]).unsqueeze(0).to(device)
    gt_mask = sample["mask"]
    
    # === DEBUG: Check dataset keys ===
    print("=== Dataset Sample Keys ===")
    for key in sample.keys():
        val = sample[key]
        if isinstance(val, np.ndarray):
            print(f"Key: {key}, Shape: {val.shape}, Dtype: {val.dtype}")
        else:
            print(f"Key: {key}, Value: {val}")
            
    # 3. Model prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        
    # 4. Post-processing & Visualization
    h, w = gt_mask.shape[0], gt_mask.shape[1]
    
    # === RANSAC Voting to find all 8 keypoints ===
    print("Running RANSAC Voting to find 8 keypoints...")
    
    mask_up = torch.nn.functional.interpolate(
        outputs["mask_pred"], size=(h, w), mode='bilinear'
    )
    mask_up = (mask_up > 0.5).float().squeeze(1)
    
    vertex_up = torch.nn.functional.interpolate(
        outputs["vertex_map"], size=(h, w), mode='bilinear'
    )
    vertex_up = vertex_up.view(1, 8, 2, h, w)
    
    # Execute RANSAC
    pred_keypoints = _batch_ransac_vote(mask_up, vertex_up, k_num=100, inlier_thresh=0.99)
    # pred_keypoints shape: [1, 8, 2] (y, x format)
    
    # Convert image to OpenCV BGR format
    img_vis = sample["image"].transpose(1, 2, 0) * 255.0
    img_vis = cv2.cvtColor(img_vis.astype(np.uint8), cv2.COLOR_RGB2BGR)
    
    # Draw all 8 keypoints on the image
    kp_2d_pred = pred_keypoints[0].cpu().numpy() # Shape: [8, 2]
    for i in range(8):
        pt_y, pt_x = int(kp_2d_pred[i][0]), int(kp_2d_pred[i][1])
        # Draw green circle and index text
        cv2.circle(img_vis, (pt_x, pt_y), 8, (0, 255, 0), -1)
        cv2.putText(img_vis, str(i), (pt_x + 10, pt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
    cv2.imwrite("vis_all_8_keypoints.png", img_vis)
    print("Saved all 8 keypoints visualization as 'vis_all_8_keypoints.png'")

    # === 5. PnP Pose Estimation ===
    
    # 【修正】获取 2D 关键点，之前代码里缺少这一步
    points_2d = kp_2d_pred.astype(np.float64) # Shape: [8, 2]
    
    # 【修正】LINEMOD 标准内参 (单位: mm)
    # 如果你的数据集是预处理过的，内参可能是这个；如果是原始数据，请检查 dataset 类里的 fx, fy, cx, cy
    K = np.array([
        [572.4114, 0,      325.2611],
        [0,       573.5704, 242.0489],
        [0,       0,      1]
    ], dtype=np.float64)
    
    # 定义 LINEMOD 物体的标准 3D 边界框 (单位: mm)
    LINEMOD_BBOXES = {
        'ape':      [-69.75, -75.48, -45.00, 73.44, 69.00, 52.25],
        'benchvise':[-115.20, -101.40, -94.20, 113.25, 103.05, 96.00],
        'cam':      [-65.25, -70.50, -45.00, 67.50, 67.50, 48.75],
        'can':      [-49.50, -67.50, -67.50, 49.50, 67.50, 67.50],
        'cat':      [-94.50, -85.50, -75.00, 94.50, 85.50, 75.00],
        'duck':     [-75.00, -75.00, -45.00, 75.00, 75.00, 45.00],
        'driller':  [-115.20, -101.40, -94.20, 113.25, 103.05, 96.00], 
        'eggbox':   [-75.00, -75.00, -45.00, 75.00, 75.00, 45.00],
        'glue':     [-75.00, -75.00, -45.00, 75.00, 75.00, 45.00],
        'holepuncher':[-75.00, -75.00, -45.00, 75.00, 75.00, 45.00],
        'iron':     [-115.20, -101.40, -94.20, 113.25, 103.05, 96.00],
        'lamp':     [-75.00, -75.00, -45.00, 75.00, 75.00, 45.00],
        'phone':    [-75.00, -75.00, -45.00, 75.00, 75.00, 45.00]
    }
    
    # 获取物体类别名称
    object_class = sample.get('class', 'ape') 
    
    if object_class in LINEMOD_BBOXES:
        bbox = LINEMOD_BBOXES[object_class]
        
        w, h, d = 143.19, 144.55, 97.25  # x_max-x_min, y_max-y_min, z_max-z_min
        
        # === 2. 修正后的 3D 关键点定义 (适配 PVNet) ===
        # PVNet 通常使用这种顺序：
        # 0:左下前, 1:右下前, 2:右上前, 3:左上前
        # 4:左下后, 5:右下后, 6:右上后, 7:左上后
        half_w, half_h, half_d = w/2, h/2, d/2
        
        points_3d = np.array([
            [-half_w, -half_h,  half_d], # 0
            [ half_w, -half_h,  half_d], # 1
            [ half_w,  half_h,  half_d], # 2
            [-half_w,  half_h,  half_d], # 3
            [-half_w, -half_h, -half_d], # 4
            [ half_w, -half_h, -half_d], # 5
            [ half_w,  half_h, -half_d], # 6
            [-half_w,  half_h, -half_d]  # 7
        ], dtype=np.float64)
        # 执行 PnP
        success, rvec, tvec = cv2.solvePnP(
            points_3d, 
            points_2d, 
            K, 
            None, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if success:
            print("? PnP Success! Pose calculated using standard bounding box.")
            R_pred, _ = cv2.Rodrigues(rvec)
            
            # --- 可视化重投影结果 ---
            # 将 3D 点投影回图像
            projected_points, _ = cv2.projectPoints(points_3d, rvec, tvec, K, None)
            projected_points = projected_points.reshape(-1, 2).astype(int)
            
            # 画出 3D 边界框的边
            edges = [(0,1), (1,3), (3,2), (2,0), (4,5), (5,7), (7,6), (6,4), (0,4), (1,5), (2,6), (3,7)]
            for start, end in edges:
                p1 = tuple(projected_points[start])
                p2 = tuple(projected_points[end])
                cv2.line(img_vis, p1, p2, (255, 0, 0), 2) # 蓝色线框
            
            cv2.imwrite("vis_pnp_result.png", img_vis)
            print("Saved PnP result as 'vis_pnp_result.png'")
            
        else:
            print("? PnP Failed.")
    else:
        print(f"?? Object class '{object_class}' not found in standard LINEMOD list.")
        
    if success:
        # 1. 获取旋转矩阵和平移向量
        R_pred, _ = cv2.Rodrigues(rvec)
        
        # 2. 定义 3D 坐标轴 (X红, Y绿, Z蓝)
        axis_points = np.float64([[0,0,0], [50,0,0], [0,50,0], [0,0,50]]) 
        
        # 3. 投影到 2D 图像
        imgpts, _ = cv2.projectPoints(axis_points, rvec, tvec, K, None)
        
        # 4. 画图
        origin = tuple(imgpts[0].ravel().astype(int))
        x_end = tuple(imgpts[1].ravel().astype(int))
        y_end = tuple(imgpts[2].ravel().astype(int))
        z_end = tuple(imgpts[3].ravel().astype(int))
        
        cv2.line(img_vis, origin, x_end, (0,0,255), 3) # X轴 红
        cv2.line(img_vis, origin, y_end, (0,255,0), 3) # Y轴 绿
        cv2.line(img_vis, origin, z_end, (255,0,0), 3) # Z轴 蓝
        
        # 5. 保存结果
        cv2.imwrite("pose_result.png", img_vis)
        print("Saved pose visualization.")

if __name__ == "__main__":
    visualize_vertex()