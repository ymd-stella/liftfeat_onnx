import torch
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import time
import onnxruntime as ort

def decode_liftfeat_outputs_gpu(out_score_map, out_desc_map, conf_thresh=0.015, nms_dist=4, device='cuda'):
    scores = torch.from_numpy(out_score_map).to(device)
    descriptors = torch.from_numpy(out_desc_map).to(device)
    
    B, _, Hc, Wc = scores.shape
    H, W = Hc * 8, Wc * 8
    
    prob = F.softmax(scores, dim=1)
    prob = prob[:, :-1, :, :]
    prob = prob.view(B, 8, 8, Hc, Wc)
    prob = prob.permute(0, 3, 1, 4, 2).contiguous()
    heatmap = prob.view(H, W)
    
    heatmap_unsqueeze = heatmap.unsqueeze(0).unsqueeze(0)
    max_pooled = F.max_pool2d(
        heatmap_unsqueeze, kernel_size=nms_dist*2+1, stride=1, padding=nms_dist
    )
    
    mask = (heatmap_unsqueeze == max_pooled) & (heatmap_unsqueeze > conf_thresh)
    mask = mask.squeeze()
    
    pts_y, pts_x = torch.where(mask)
    keypoints = torch.stack((pts_x, pts_y), dim=-1).float()
    kpt_scores = heatmap[pts_y, pts_x]
    
    if len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 64), dtype=np.float32), np.zeros(0, dtype=np.float32)

    grid_x = (keypoints[:, 0] / (W - 1)) * 2.0 - 1.0
    grid_y = (keypoints[:, 1] / (H - 1)) * 2.0 - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).unsqueeze(0)
    
    sampled_desc = F.grid_sample(descriptors, grid, mode='bilinear', align_corners=True)
    sampled_desc = sampled_desc.squeeze(0).squeeze(1).transpose(0, 1) # [N, 64]
    sampled_desc = F.normalize(sampled_desc, p=2, dim=1)

    return keypoints.cpu().numpy(), sampled_desc.cpu().numpy(), kpt_scores.cpu().numpy()


def extract_liftfeat_onnx_gpu(img_rgb, session, conf_thresh=0.015, nms_dist=4):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    H, W = img_rgb.shape[:2]
    new_H, new_W = (H // 32) * 32, (W // 32) * 32
    
    if H != new_H or W != new_W:
        img_resized = cv2.resize(img_rgb, (new_W, new_H))
    else:
        img_resized = img_rgb
        
    input_tensor = (img_resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
    input_tensor = np.expand_dims(input_tensor, axis=0)
    
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    
    out_score_map, out_desc_map = None, None
    for out in outputs:
        if len(out.shape) == 4 and out.shape[1] == 65: out_score_map = out
        elif len(out.shape) == 4 and out.shape[1] == 64: out_desc_map = out

    decode_liftfeat_outputs = decode_liftfeat_outputs_gpu if torch.cuda.is_available() else decode_liftfeat_outputs
    kp, desc, scores = decode_liftfeat_outputs(out_score_map, out_desc_map, conf_thresh, nms_dist, device)
    
    if H != new_H or W != new_W:
        if len(kp) > 0:
            kp[:, 0] *= (W / new_W)
            kp[:, 1] *= (H / new_H)
            
    return kp, desc, scores

def decode_liftfeat_outputs(out_score_map, out_desc_map, conf_thresh=0.015, nms_dist=4):
    scores = torch.from_numpy(out_score_map)
    descriptors = torch.from_numpy(out_desc_map)
    
    B, _, Hc, Wc = scores.shape
    H, W = Hc * 8, Wc * 8
    
    prob = F.softmax(scores, dim=1)
    prob = prob[:, :-1, :, :]
    prob = prob.view(B, 8, 8, Hc, Wc)
    prob = prob.permute(0, 3, 1, 4, 2).contiguous()
    heatmap = prob.view(H, W)
    
    heatmap_unsqueeze = heatmap.unsqueeze(0).unsqueeze(0)
    max_pooled = F.max_pool2d(
        heatmap_unsqueeze, kernel_size=nms_dist*2+1, stride=1, padding=nms_dist
    )
    
    mask = (heatmap_unsqueeze == max_pooled) & (heatmap_unsqueeze > conf_thresh)
    mask = mask.squeeze()
    
    pts_y, pts_x = torch.where(mask)
    keypoints = torch.stack((pts_x, pts_y), dim=-1).float()
    kpt_scores = heatmap[pts_y, pts_x]
    
    if len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 64), dtype=np.float32), np.zeros(0, dtype=np.float32)

    grid_x = (keypoints[:, 0] / (W - 1)) * 2.0 - 1.0
    grid_y = (keypoints[:, 1] / (H - 1)) * 2.0 - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).unsqueeze(0)
    
    sampled_desc = F.grid_sample(descriptors, grid, mode='bilinear', align_corners=True)
    sampled_desc = sampled_desc.squeeze(0).squeeze(1).transpose(0, 1) # [N, 64]
    sampled_desc = F.normalize(sampled_desc, p=2, dim=1)
    
    return keypoints.numpy(), sampled_desc.numpy(), kpt_scores.numpy()


def extract_liftfeat_onnx(img_rgb, session, conf_thresh=0.015, nms_dist=4):
    H, W = img_rgb.shape[:2]
    new_H, new_W = (H // 32) * 32, (W // 32) * 32

    if H != new_H or W != new_W:
        img_resized = cv2.resize(img_rgb, (new_W, new_H))
    else:
        img_resized = img_rgb
        
    input_tensor = (img_resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
    input_tensor = np.expand_dims(input_tensor, axis=0)
    
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    
    out_score_map, out_desc_map = None, None
    for out in outputs:
        if len(out.shape) == 4 and out.shape[1] == 65: out_score_map = out
        elif len(out.shape) == 4 and out.shape[1] == 64: out_desc_map = out
        
    kp, desc, scores = decode_liftfeat_outputs(out_score_map, out_desc_map, conf_thresh, nms_dist)

    if H != new_H or W != new_W:
        if len(kp) > 0:
            kp[:, 0] *= (W / new_W)
            kp[:, 1] *= (H / new_H)
            
    return kp, desc, scores


def draw_matches_side_by_side(ax, img1, img2, pts1, pts2, mask, title, max_lines=1000):
    h1, w1 = img1.shape[:2]; h2, w2 = img2.shape[:2]
    max_h = max(h1, h2)
    img1_padded = np.zeros((max_h, w1, 3), dtype=np.uint8); img1_padded[:h1, :w1] = img1
    img2_padded = np.zeros((max_h, w2, 3), dtype=np.uint8); img2_padded[:h2, :w2] = img2
    vis_img = np.concatenate([img1_padded, img2_padded], axis=1)
    ax.imshow(vis_img)
    ax.set_title(title, fontsize=14); ax.axis('off')
    
    if mask is None or len(pts1) == 0: return
    mask = mask.ravel().astype(bool)
    pts2_offset = pts2.copy(); pts2_offset[:, 0] += w1
    
    inlier_indices = np.where(mask)[0]
    outlier_indices = np.where(~mask)[0]
    
    ax.scatter(pts1[outlier_indices, 0], pts1[outlier_indices, 1], color='red', s=3, alpha=0.4)
    ax.scatter(pts2_offset[outlier_indices, 0], pts2_offset[outlier_indices, 1], color='red', s=3, alpha=0.4)
    
    sample_size = min(max_lines, len(inlier_indices))
    if sample_size > 0:
        sampled_indices = np.random.choice(inlier_indices, sample_size, replace=False)
        for idx in sampled_indices:
            p1 = pts1[idx]; p2 = pts2_offset[idx]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='lime', linewidth=1.0, alpha=0.7)
            ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], color='lime', s=10)

def save_matching_patches(img1, img2, pts1, pts2, scores=None, mask=None, output_dir="patches", num_patches=500, patch_size=128):
    os.makedirs(output_dir, exist_ok=True)
    h, w = patch_size // 2, patch_size // 2
    for i in range(min(num_patches, len(pts1))):
        p1 = pts1[i].astype(int); p2 = pts2[i].astype(int)
        patch1 = img1[max(0, p1[1]-h):min(img1.shape[0], p1[1]+h), max(0, p1[0]-w):min(img1.shape[1], p1[0]+w)]
        patch2 = img2[max(0, p2[1]-h):min(img2.shape[0], p2[1]+h), max(0, p2[0]-w):min(img2.shape[1], p2[0]+w)]
        
        if patch1.shape == patch2.shape and patch1.shape[0] > 0 and patch1.shape[1] > 0:
            vis = np.concatenate([patch1, patch2], axis=1)
            is_inlier = False
            if mask is not None and i < len(mask):
                is_inlier = bool(mask[i])
            marker_color = (0, 255, 0) if is_inlier or mask is None else (0, 0, 255) 
            
            text = ""
            if scores is not None and i < len(scores):
                score_val = scores[i]
                if isinstance(score_val, (float, np.floating)): text = f"Dist: {score_val:.3f}"
                else: text = f"Dist: {score_val}"
            if mask is not None: text += " [IN]" if is_inlier else " [OUT]"
                
            if text:
                cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, marker_color, 2, cv2.LINE_AA)
            cv2.drawMarker(vis, (w, h), marker_color, cv2.MARKER_CROSS, 10, 1)
            cv2.drawMarker(vis, (w + patch_size, h), marker_color, cv2.MARKER_CROSS, 10, 1)
            cv2.imwrite(os.path.join(output_dir, f"patch_{i:03d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def evaluate_liftfeat_onnx(img1_path, img2_path, onnx_path):
    print(f"\n--- Loading Images ---")
    img1, img2 = cv2.imread(img1_path), cv2.imread(img2_path)
    if img1 is None or img2 is None:
        print("Error: Could not read one or both images.")
        return
        
    img1_rgb, img2_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    print(f"\n--- Running LiftFeat (ONNX: {onnx_path}) ---")
    if not os.path.exists(onnx_path):
        print(f"[Error] ONNX model not found at {onnx_path}.")
        return

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    
    extract_liftfeat_onnx = extract_liftfeat_onnx_gpu if torch.cuda.is_available() else extract_liftfeat_onnx
    _ = extract_liftfeat_onnx(img1_rgb, session)
    
    start_time = time.perf_counter()
    kp0, desc0, scores0 = extract_liftfeat_onnx(img1_rgb, session)
    infer_time_ms = (time.perf_counter() - start_time) * 1000
    
    kp1, desc1, scores1 = extract_liftfeat_onnx(img2_rgb, session)
    
    print(f"[Feature Extraction] Time: {infer_time_ms:.2f} ms (per image)")

    # filter Top-K
    max_keypoints = 4096
    if len(scores0) > max_keypoints:
        top_indices0 = np.argsort(scores0)[::-1][:max_keypoints]
        kp0, desc0, scores0 = kp0[top_indices0], desc0[top_indices0], scores0[top_indices0]
    if len(scores1) > max_keypoints:
        top_indices1 = np.argsort(scores1)[::-1][:max_keypoints]
        kp1, desc1, scores1 = kp1[top_indices1], desc1[top_indices1], scores1[top_indices1]
        
    print(f"[Filtering] Points after Top-{max_keypoints}: img1={len(kp0)}, img2={len(kp1)}")

    start_match = time.perf_counter()
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    raw_matches = bf.match(desc0, desc1)
    
    raw_distances_lift = [m.distance for m in raw_matches]
    mkpts0_lift = np.float32([kp0[m.queryIdx] for m in raw_matches]).reshape(-1, 2)
    mkpts1_lift = np.float32([kp1[m.trainIdx] for m in raw_matches]).reshape(-1, 2)
    
    if len(mkpts0_lift) >= 8:
        F_mat, mask = cv2.findFundamentalMat(mkpts0_lift, mkpts1_lift, cv2.USAC_MAGSAC, 3.0, 0.999, 1000000)
    else:
        mask = np.zeros(len(mkpts0_lift), dtype=bool)

    match_time_ms = (time.perf_counter() - start_match) * 1000
    inlier_count = mask.sum() if mask is not None else 0
    
    print(f"[Matching] Time: {match_time_ms:.2f} ms")
    print(f"[Result] Inliers: {inlier_count} / Raw Matches: {len(raw_matches)}")

    save_matching_patches(img1_rgb, img2_rgb, mkpts0_lift, mkpts1_lift, scores=raw_distances_lift, mask=mask,
                          num_patches=len(mkpts0_lift), output_dir="output/lift_patches")

    print("\n--- Generating Visualization ---")
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    
    draw_matches_side_by_side(ax, img1_rgb, img2_rgb, mkpts0_lift, mkpts1_lift, mask, 
                              f"LiftFeat ONNX (Inliers: {inlier_count} / Raw Matches: {len(raw_matches)})")
        
    plt.tight_layout()
    output_path = "matching_result_onnx.png"
    plt.savefig(output_path, bbox_inches='tight', dpi=150)
    print(f"=> save: {output_path}")
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LiftFeat ONNX Matching Evaluator")
    parser.add_argument("taught_img", help="Path to the taught (reference) image")
    parser.add_argument("live_img", help="Path to the live (query) image")
    parser.add_argument("--onnx", type=str, default="model/liftfeat_core.onnx", help="Path to the LiftFeat ONNX model")
    args = parser.parse_args()
    
    evaluate_liftfeat_onnx(args.taught_img, args.live_img, args.onnx)
