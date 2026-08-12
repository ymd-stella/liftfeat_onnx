import argparse
import onnxruntime as ort
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import os

def decode_liftfeat_outputs(out_score_map, out_desc_map, conf_thresh=0.015, nms_dist=4):
    scores = torch.from_numpy(out_score_map)
    descriptors = torch.from_numpy(out_desc_map)

    print(scores.shape, descriptors.shape)
    B, _, Hc, Wc = scores.shape
    H, W = Hc * 8, Wc * 8
    
    prob = F.softmax(scores, dim=1)
    prob = prob[:, :-1, :, :]
    prob = prob.view(B, 8, 8, Hc, Wc)
    prob = prob.permute(0, 3, 1, 4, 2).contiguous()
    heatmap = prob.view(H, W)

    heatmap_unsqueeze = heatmap.unsqueeze(0).unsqueeze(0)
    max_pooled = F.max_pool2d(
        heatmap_unsqueeze, 
        kernel_size=nms_dist*2+1, 
        stride=1, 
        padding=nms_dist
    )
    
    mask = (heatmap_unsqueeze == max_pooled) & (heatmap_unsqueeze > conf_thresh)
    mask = mask.squeeze()
    
    pts_y, pts_x = torch.where(mask)
    keypoints = torch.stack((pts_x, pts_y), dim=-1).float()
    kpt_scores = heatmap[pts_y, pts_x]
    
    if len(keypoints) == 0:
        return np.zeros((0, 2)), np.zeros((0, 64)), np.zeros(0)

    grid_x = (keypoints[:, 0] / (W - 1)) * 2.0 - 1.0
    grid_y = (keypoints[:, 1] / (H - 1)) * 2.0 - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).unsqueeze(0)
    
    sampled_desc = F.grid_sample(descriptors, grid, mode='bilinear', align_corners=True)
    sampled_desc = sampled_desc.squeeze().transpose(0, 1)
    sampled_desc = F.normalize(sampled_desc, p=2, dim=1)
    
    return keypoints.numpy(), sampled_desc.numpy(), kpt_scores.numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LiftFeat ONNX Inference Test")
    parser.add_argument("image_path", type=str)
    parser.add_argument("--onnx", type=str, default="model/liftfeat_core.onnx", help="Path to the LiftFeat ONNX model")
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Not found: {args.image_path}")

    print(f"Loading image: {args.image_path}")
    img = cv2.imread(args.image_path)
    
    H, W = img.shape[:2]
    new_H = (H // 32) * 32
    new_W = (W // 32) * 32
    if H != new_H or W != new_W:
        print(f" Resizing image from {W}x{H} to {new_W}x{new_H} (multiple of 32)")
        img = cv2.resize(img, (new_W, new_H))

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    input_tensor = (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
    input_tensor = np.expand_dims(input_tensor, axis=0) # [1, C, H, W]

    print(f"Loading ONNX model from {args.onnx}...")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
    session = ort.InferenceSession(args.onnx, providers=providers)
    input_name = session.get_inputs()[0].name

    print("Running inference...")
    outputs = session.run(None, {input_name: input_tensor})
    
    out_score_map = None
    out_desc_map = None
    
    for out in outputs:
        if len(out.shape) == 4 and out.shape[1] == 65:
            out_score_map = out
        elif len(out.shape) == 4 and out.shape[1] == 64:
            out_desc_map = out

    if out_score_map is None or out_desc_map is None:
        raise ValueError("out_score_map is None or out_desc_map is None")

    keypoints, descriptors, scores = decode_liftfeat_outputs(
        out_score_map, 
        out_desc_map, 
        conf_thresh=0.015,
        nms_dist=4
    )

    max_keypoints = 4096
    if len(scores) > max_keypoints:
        top_indices = np.argsort(scores)[::-1][:max_keypoints]
        keypoints, descriptors, scores = keypoints[top_indices], descriptors[top_indices], scores[top_indices]

    print("\n--- result ---")
    print(f" features: {len(keypoints)}")
    if len(keypoints) > 0:
        out_img = img.copy()
        for pt in keypoints:
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(out_img, (x, y), 2, (0, 255, 0), -1)
        
        out_filename = "onnx_output.jpg"
        cv2.imwrite(out_filename, out_img)
