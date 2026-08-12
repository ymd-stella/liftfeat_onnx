import os
import glob
import struct
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort

def get_cv_type(arr: np.ndarray) -> int:
    if arr.dtype == np.uint8:
        return 0  # CV_8UC1
    elif arr.dtype == np.float32:
        return 5  # CV_32FC1
    else:
        raise ValueError(f"Unsupported dtype: {arr.dtype}. Expected uint8 or float32.")

def save_features_to_file(filename: str, features: list, desc_name: str, rewrite: bool = True):
    if not rewrite and os.path.exists(filename):
        raise RuntimeError(f"output file {filename} already exists")

    with open(filename, 'wb') as f:
        desc_bytes = desc_name.encode('utf-8')[:19]
        f.write(struct.pack('20s', desc_bytes))
        f.write(struct.pack('<I', len(features)))

        for mat in features:
            if mat is None or len(mat) == 0:
                f.write(struct.pack('<I', 0)) # cols
                f.write(struct.pack('<I', 0)) # rows
                f.write(struct.pack('<I', 5)) # type
                continue
                
            mat = np.ascontiguousarray(mat)
            rows, cols = mat.shape
            cv_type = get_cv_type(mat)

            f.write(struct.pack('<I', cols))
            f.write(struct.pack('<I', rows))
            f.write(struct.pack('<I', cv_type))
            f.write(mat.tobytes())

def decode_liftfeat_outputs(out_score_map, out_desc_map, conf_thresh=0.015, nms_dist=4, device='cuda'):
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
    sampled_desc = sampled_desc.squeeze(0).squeeze(1).transpose(0, 1)
    sampled_desc = F.normalize(sampled_desc, p=2, dim=1)
    
    return keypoints.cpu().numpy(), sampled_desc.cpu().numpy(), kpt_scores.cpu().numpy()

def extract_liftfeat_onnx(img_rgb, session, conf_thresh=0.015, nms_dist=4, max_keypoints=4096):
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
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    kp, desc, scores = decode_liftfeat_outputs(out_score_map, out_desc_map, conf_thresh, nms_dist, device)
    
    if len(scores) > max_keypoints:
        top_indices = np.argsort(scores)[::-1][:max_keypoints]
        kp, desc, scores = kp[top_indices], desc[top_indices], scores[top_indices]
        
    return kp, desc

def load_features(image_paths: list, descriptor: str, onnx_path: str = None) -> list:
    print("extracting features ...")
    
    if descriptor == "orb":
        feat_detector = cv2.ORB_create(2000)
    elif descriptor == "brisk":
        feat_detector = cv2.BRISK_create()
    elif descriptor == "akaze":
        feat_detector = cv2.AKAZE_create(
            descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB, 
            descriptor_size=0, descriptor_channels=3, threshold=1e-4
        )
    elif descriptor == "liftfeat":
        if not onnx_path or not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        print(f"Loading LiftFeat ONNX model from {onnx_path}...")
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
    else:
        raise ValueError(f"invalid descriptor: {descriptor}")

    features = []
    
    for path in image_paths:
        print(f"reading image: {path}")
        if descriptor == "liftfeat":
            img = cv2.imread(path)
            if img is None:
                print(f"could not open image: {path}")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            keypoints, descriptors = extract_liftfeat_onnx(img_rgb, session)
        else:
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"could not open image: {path}")
                continue
            keypoints, descriptors = feat_detector.detectAndCompute(image, None)

        num_kpts = len(keypoints) if keypoints is not None else 0
        print(f"extracted features: total = {num_kpts}")
        features.append(descriptors)
        
    print("done detecting features")
    return features

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create FBoW feature dump from images")
    parser.add_argument("descriptor", type=str, help="orb, brisk, akaze, liftfeat")
    parser.add_argument("output", type=str, help="Output binary file (e.g., features.bin)")
    parser.add_argument("images_dir", type=str, help="Directory containing images")
    parser.add_argument("--onnx", type=str, default="model/liftfeat_core.onnx", help="Path to the LiftFeat ONNX model (required if descriptor is liftfeat)")
    args = parser.parse_args()

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(glob.glob(os.path.join(args.images_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(args.images_dir, ext.upper())))
    
    image_paths = sorted(image_paths)

    if not image_paths:
        print(f"No images found in {args.images_dir}")
        exit(1)

    features = load_features(image_paths, args.descriptor, args.onnx)
    
    print(f"saving the features: {args.output}")
    save_features_to_file(args.output, features, args.descriptor)
    print("Success!")
