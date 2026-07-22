# -*- coding: utf-8 -*-
import torch

def _batch_ransac_vote(mask, vertex, k_num=100, inlier_thresh=0.99):
    """
    Batch RANSAC Voting
    :param mask: [B, H, W]
    :param vertex: [B, K, 2, H, W]
    :return: [B, K, 2]
    """
    batch_size, kp_num, _, h, w = vertex.shape
    device = vertex.device
    
    mask_flat = mask.view(batch_size, -1)
    vertex_flat = vertex.view(batch_size, kp_num, 2, -1)
    
    # 【关键修复】直接初始化一个 [B, K, 2] 的张量来存放结果
    final_results = torch.zeros(batch_size, kp_num, 2, device=device)
    
    for b in range(batch_size):
        valid_idx = torch.where(mask_flat[b] > 0.5)[0]
        if len(valid_idx) < 10:
            # 如果没有前景，保持为 0
            continue
            
        cur_v = vertex_flat[b, :, :, valid_idx] # [K, 2, N]
        cur_coords = torch.stack([valid_idx // w, valid_idx % w], dim=1).float() # [N, 2]
        
        # 【核心修复】必须在这里加上对 K 个关键点的循环！
        for k in range(kp_num):
            m = min(10, len(valid_idx))
            sample_idx = torch.randperm(len(valid_idx))[:m].to(device)
            
            sampled_coords = cur_coords[sample_idx]
            sampled_vecs = cur_v[k, :, sample_idx].t() # [M, 2]
            
            norms = torch.norm(sampled_vecs, dim=1, keepdim=True)
            norms[norms < 1e-6] = 1.0
            sampled_vecs_norm = sampled_vecs / norms
            
            # 最小二乘法求解交点
            A = torch.zeros(m, 2, device=device)
            b_vec = torch.zeros(m, device=device)
            
            A[:, 0] = -sampled_vecs_norm[:, 1]
            A[:, 1] = sampled_vecs_norm[:, 0]
            b_vec = sampled_vecs_norm[:, 0] * sampled_coords[:, 1] - sampled_vecs_norm[:, 1] * sampled_coords[:, 0]
            
            try:
                ATA = torch.mm(A.t(), A)
                ATb = torch.mv(A.t(), b_vec)
                solution = torch.linalg.solve(ATA, ATb)
                final_results[b, k] = solution
            except:
                final_results[b, k] = torch.mean(sampled_coords, dim=0)
                
    return final_results

if __name__ == "__main__":
    print("Testing RANSAC Voting...")
    B, K, H, W = 1, 8, 480, 640
    mask = torch.zeros(B, H, W).cuda()
    mask[0, 100:200, 100:200] = 1
    
    vertex = torch.zeros(B, K, 2, H, W).cuda()
    center = torch.tensor([150.0, 150.0]).cuda()
    
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    coords = torch.stack([yy, xx], dim=0).float().cuda()
    
    vec = center.unsqueeze(1).unsqueeze(2) - coords
    vertex[0, :, :, :, :] = vec.unsqueeze(0).expand(K, -1, -1, -1)
    
    result = _batch_ransac_vote(mask, vertex, k_num=50)
    print(f"Predicted Keypoints Shape: {result.shape}")
    print(f"Expected Shape: torch.Size([1, 8, 2])")
