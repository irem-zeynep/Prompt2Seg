import argparse
import gc
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel
from PIL import Image, ImageEnhance, ImageOps
from pycocotools.coco import COCO
from tqdm import tqdm

from paths import annotation_path, image_directory, image_path
from prompt2seg_pipeline import Prompt2SegSDPipeline


pipe = None
g_images_zip = None
g_images_zip_members = None


def load_coco_api(annotations_path, annotations_member=None):
    """Load COCO annotations from JSON or directly from a ZIP archive."""
    if not str(annotations_path).lower().endswith(".zip"):
        return COCO(annotations_path)

    with zipfile.ZipFile(annotations_path, "r") as archive:
        json_members = [
            name for name in archive.namelist()
            if name.lower().endswith(".json") and not name.endswith("/")
        ]
        if annotations_member is None:
            preferred = [
                name for name in json_members
                if name.endswith("instances_val2017.json")
            ]
            if len(preferred) == 1:
                annotations_member = preferred[0]
            elif len(json_members) == 1:
                annotations_member = json_members[0]
            else:
                raise ValueError(
                    "Could not uniquely select an annotation JSON from "
                    f"{annotations_path}. Pass --annotations_member. Candidates: "
                    + ", ".join(json_members)
                )
        try:
            dataset_dict = json.loads(archive.read(annotations_member))
        except KeyError as exc:
            raise FileNotFoundError(
                f"{annotations_member!r} is not present in {annotations_path}"
            ) from exc

    coco = COCO()
    coco.dataset = dataset_dict
    coco.createIndex()
    return coco


def _get_images_zip():
    """Lazily open one read-only ZIP handle per process."""
    global g_images_zip, g_images_zip_members
    images_zip_path = getattr(g_args, "images_zip", None)
    if not images_zip_path:
        return None
    if g_images_zip is None or g_images_zip.filename != images_zip_path:
        if g_images_zip is not None:
            g_images_zip.close()
        g_images_zip = zipfile.ZipFile(images_zip_path, "r")
        g_images_zip_members = set(g_images_zip.namelist())
    return g_images_zip


def open_dataset_image(img_info):
    """Open a dataset image from --images_zip or the existing filesystem path."""
    archive = _get_images_zip()
    if archive is None:
        return Image.open(get_image_path_from_img_info(img_info)).convert("RGB")

    file_name = img_info["file_name"].replace("\\", "/").lstrip("/")
    candidates = [
        file_name,
        f"val2017/{file_name}",
        f"train2017/{file_name}",
        f"test2017/{file_name}",
    ]
    member = next(
        (name for name in candidates if name in g_images_zip_members),
        None,
    )
    if member is None:
        suffix = "/" + file_name
        matches = [
            name for name in g_images_zip_members
            if name == file_name or name.endswith(suffix)
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Could not uniquely locate {file_name!r} in "
                f"{archive.filename}; matches={matches[:10]}"
            )
        member = matches[0]

    with archive.open(member, "r") as image_file:
        # Load eagerly so PIL no longer depends on the temporary ZipExtFile.
        image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
        image.load()
    return image


def _sync_device(device):
    """Make wall-clock CUDA timings accurate without changing model execution."""
    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _start_timer(device):
    _sync_device(device)
    return time.perf_counter()


def _stop_timer(start, device):
    _sync_device(device)
    return time.perf_counter() - start


def _new_speed_record(method):
    return {
        "method": method,
        "end_to_end_s": 0.0,
        "model_inference_s": 0.0,
        "image_encoder_s": 0.0,
        "prompt_s": [],
        "num_prompts": 0,
        "peak_cuda_memory_bytes": 0,
    }


def _reset_peak_memory(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _record_peak_memory(record, device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        _sync_device(device)
        record["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))


def _flush_file_from_page_cache(path):
    """
    Write a completed cache file to storage and ask Linux to evict its pages.

    Large multi-click cache runs can otherwise fill a Slurm memory cgroup with
    dirty filesystem pages even when the Python process RSS remains small.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            # Some network/FUSE filesystems do not implement these hints.
            pass
    finally:
        os.close(fd)


mag_thres = 0
dataset = "COCO"


def adjust_hue_pil(img, hue_factor):
    """
    Approximate torchvision.transforms.functional.adjust_hue for PIL RGB images.

    hue_factor should be in [-0.5, 0.5].
    +0.3 and -0.3 match the table-style hue shifts.
    """
    if not (-0.5 <= hue_factor <= 0.5):
        raise ValueError(f"hue_factor must be in [-0.5, 0.5], got {hue_factor}")

    img = img.convert("RGB")
    hsv = np.array(img.convert("HSV"), dtype=np.uint8)

    # PIL hue channel is [0, 255].
    shift = int(round(hue_factor * 255))
    hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + shift) % 256).astype(np.uint8)

    return Image.fromarray(hsv, mode="HSV").convert("RGB")


def apply_eval_augmentation(img, aug_name):
    """
    Apply the image augmentation before Gen2Seg inference.
    """
    img = img.convert("RGB")

    if aug_name in [None, "", "original"]:
        return img

    if aug_name == "solarize":
        return ImageOps.solarize(img, threshold=128)

    if aug_name == "contrast_2":
        return ImageEnhance.Contrast(img).enhance(2.0)

    if aug_name == "contrast_0_5":
        return ImageEnhance.Contrast(img).enhance(0.5)

    if aug_name == "grayscale":
        return ImageOps.grayscale(img).convert("RGB")

    if aug_name == "hue_pos_0_3":
        return adjust_hue_pil(img, +0.3)

    if aug_name == "hue_neg_0_3":
        return adjust_hue_pil(img, -0.3)

    raise ValueError(f"Unknown augmentation: {aug_name}")


BASE_MODEL = "reachomk/gen2seg-sd"


def load_gen2seg_pipe_for_mode(args, device):
    dtype_name = getattr(args, "gen2seg_eval_dtype", "float32")
    eval_dtype = {
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[dtype_name]
    pipe = Prompt2SegSDPipeline.from_pretrained(
        BASE_MODEL,
        use_safetensors=True,
        default_processing_resolution=768,
        torch_dtype=eval_dtype,
    ).to(device)

    pipe.unet.to(device=device, dtype=eval_dtype)
    pipe.vae.to(device=device, dtype=eval_dtype)
    pipe.text_encoder.to(device=device, dtype=eval_dtype)

    ckpt_root = args.checkpoint_root

    if args.conditioning_mode == "ControlNet":
        controlnet_dir = (
            args.controlnet_path
            if args.controlnet_path is not None
            else os.path.join(ckpt_root, "controlnet")
        )

        pipe.controlnet = ControlNetModel.from_pretrained(
            controlnet_dir,
            torch_dtype=eval_dtype,
        ).to(device)

        pipe.controlnet.eval()


    pipe.set_progress_bar_config(disable=True)
    return pipe


def get_image_path_from_img_info(img_info):
    return image_path(
        dataset, img_info["file_name"],
        getattr(g_args, "orig_images_dir", None),
        getattr(g_args, "dataset_root", None),
    )


def get_cache_path(cache_dir, ann):
    image_id = ann["image_id"]
    ann_id = ann["id"]
    return os.path.join(cache_dir, f"img_{image_id}_ann_{ann_id}.npz")


def infer_controlnet_score_map(image, gt_mask, device):
    """
    Runs ControlNet once and returns continuous score map before thresholding.
    This is what we cache for later threshold sweeps.
    """
    cond = build_3c_controlnet_condition_from_multi_masks(
        masks=torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0),
        device=device,
    )

    with torch.no_grad():
        out = pipe(image, cond).prediction

    pred = out[0] if out.ndim == 4 else out
    pred = pred.astype(np.float32)

    if pred.ndim == 3:
        score_map = np.linalg.norm(pred, axis=-1)
    else:
        score_map = pred

    target_w, target_h = image.size
    if score_map.shape[:2] != (target_h, target_w):
        score_map = cv2.resize(score_map, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    return score_map.astype(np.float32), cond

def replace_base_path(original_path, new_base, old_base_indicator="val-img"):
    """
    Constructs a new file path by combining new_base with the subdirectory structure
    following the old_base_indicator in original_path, and changes the file extension to .png.
    """
    parts = original_path.split(os.sep)
    if old_base_indicator in parts:
        index = parts.index(old_base_indicator)
        relative_parts = parts[index+1:]
    else:
        relative_parts = [os.path.basename(original_path)]
    relative_parts[-1] = os.path.splitext(relative_parts[-1])[0] + ".png"
    return os.path.join(new_base, *relative_parts)

#############################################
# Gaussian Heatmap Generator
#############################################
def create_gaussian_heatmap(H, W, point, sigma, device='cpu'):
    """
    Creates a Gaussian heatmap of size (H, W) centered at the given normalized point.
    The heatmap is scaled from [0,1] to [-1,1] and returned with an extra channel.
    """
    ys = torch.linspace(0, 1, H, device=device)
    xs = torch.linspace(0, 1, W, device=device)
    y_grid, x_grid = torch.meshgrid(ys, xs, indexing='ij')
    dist_sq = (x_grid - point[1])**2 + (y_grid - point[0])**2
    heatmap = torch.exp(-dist_sq / (2 * sigma**2))
    heatmap = heatmap * 2 - 1  # scale from [0,1] -> [-1,1]
    return heatmap.unsqueeze(0)  # shape: (1, H, W)

#############################################
# Bilateral Solver (Refinement) Function
#############################################
def refine_with_bilateral_solver(sim_map, guidance_img, d=9, sigmaColor=75, sigmaSpace=75):
    """
    Refines a similarity map using cv2.ximgproc.jointBilateralFilter with the guidance image.
    """
    if not (hasattr(cv2, 'ximgproc') and hasattr(cv2.ximgproc, 'jointBilateralFilter')):
        raise AttributeError("cv2.ximgproc.jointBilateralFilter is not available.")

    sim_map_8u = np.clip(sim_map * 255, 0, 255).astype(np.uint8)
    refined = cv2.ximgproc.jointBilateralFilter(guidance_img, sim_map_8u, d, sigmaColor, sigmaSpace)
    refined_float = refined.astype(np.float32) / 255.0
    return refined_float

#############################################
# Process a Single Prompt Point
#############################################
def process_prompt_point(point, features_tensor, H, W, gaussian_sigma, epsilon, device, guidance_img):
    """
    Given a prompt (pixel) coordinate, compute the refined similarity map.
    """
    norm_y = point[1] / (H - 1)
    norm_x = point[0] / (W - 1)
    norm_point = (norm_y, norm_x)
    prompt_heatmap = create_gaussian_heatmap(H, W, norm_point, sigma=gaussian_sigma, device=device)
    prompt_weights = (prompt_heatmap + 1) / 2  # Convert from [-1,1] to [0,1].
    weighted_sum_rgb = torch.sum(features_tensor * prompt_weights, dim=(1, 2))
    total_weight = torch.sum(prompt_weights)
    query_color_rgb = weighted_sum_rgb / (total_weight + epsilon)
    diff_rgb = features_tensor - query_color_rgb[:, None, None]
    distance_map_rgb = torch.norm(diff_rgb, dim=0)
    similarity_map_rgb = 1.0 / (distance_map_rgb + epsilon)
    min_val_rgb = similarity_map_rgb.min()
    max_val_rgb = similarity_map_rgb.max()
    normalized_similarity_rgb = (similarity_map_rgb - min_val_rgb) / (max_val_rgb - min_val_rgb + epsilon)
    normalized_similarity_rgb = normalized_similarity_rgb.view(H, W)
    refined_sim = refine_with_bilateral_solver(
        normalized_similarity_rgb.cpu().numpy().astype(np.float32), guidance_img
    )
    return refined_sim

#############################################
# Compute Predicted Mask from Prompt Points
#############################################
def compute_predicted_mask(prompt_points, features_tensor, H, W, gaussian_sigma, manual_threshold, epsilon, device, guidance_img):
    """
    For a given list of prompt points, compute the refined similarity maps,
    take their maximum (union), and threshold to produce a binary mask.
    """
    union_positive = None
    for pt in prompt_points:
        refined_sim = process_prompt_point(pt, features_tensor, H, W, gaussian_sigma, epsilon, device, guidance_img)
        if union_positive is None:
            union_positive = refined_sim
        else:
            union_positive = np.maximum(union_positive, refined_sim)
    predicted_mask = ((union_positive * 255) > manual_threshold).astype(np.uint8) * 255
    return predicted_mask

#############################################
# Select Next Prompt Point (Iterative Sampling)
#############################################
def select_prompt_point(gt_mask, pred_mask):
    """
    Selects a prompt point as the pixel (x, y) farthest from the boundary.
    For the first prompt, sample from the GT mask.
    For subsequent prompts, sample from the region where GT is positive and the current prediction is zero.
    """
    if pred_mask is None:
        candidate = (gt_mask > 0).astype(np.uint8)
    else:
        candidate = ((gt_mask > 0) & (pred_mask == 0)).astype(np.uint8)

    if np.sum(candidate) == 0:
        return None  # No candidate region remains.

    # If the ground-truth mask touches an edge, treat that edge as a boundary.
    if np.any(gt_mask[0, :] > 0):
        candidate[0, :] = 0
    if np.any(gt_mask[-1, :] > 0):
        candidate[-1, :] = 0
    if np.any(gt_mask[:, 0] > 0):
        candidate[:, 0] = 0
    if np.any(gt_mask[:, -1] > 0):
        candidate[:, -1] = 0

    candidate_dt = candidate * 255
    dist = cv2.distanceTransform(candidate_dt, cv2.DIST_L2, 5)
    max_idx = np.unravel_index(np.argmax(dist), dist.shape)
    return (int(max_idx[1]), int(max_idx[0]))  # (x, y)


def select_evaluation_prompt(gt_mask, pred_mask, ann_id, click_index):
    """
    Standard corrective-click policy with optional first-click-only jitter.

    The noisy first click is sampled around the ideal distance-transform
    center, but is always constrained to a positive ground-truth pixel.
    Later clicks use the unchanged deterministic false-negative policy.
    """
    ideal_point = select_prompt_point(gt_mask, pred_mask)
    if ideal_point is None or click_index != 1:
        return ideal_point

    std_px = float(getattr(g_args, "first_click_jitter_std_px", 0.0))
    if std_px <= 0:
        return ideal_point

    ys, xs = np.where(gt_mask > 0)
    if len(xs) == 0:
        return None

    ideal_x, ideal_y = ideal_point
    squared_distance = (
        (xs.astype(np.float64) - ideal_x) ** 2
        + (ys.astype(np.float64) - ideal_y) ** 2
    )
    weights = np.exp(-squared_distance / (2.0 * std_px ** 2))
    weight_sum = weights.sum()
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        return ideal_point
    weights /= weight_sum

    base_seed = int(getattr(g_args, "first_click_jitter_seed", 0))
    # Annotation-local seeding gives all evaluated methods identical clicks and
    # remains deterministic regardless of multiprocessing worker assignment.
    rng = np.random.default_rng(base_seed + int(ann_id) * 1009)
    index = int(rng.choice(len(xs), p=weights))
    return int(xs[index]), int(ys[index])


def select_prompt_point_opt(
    gt_mask,
    pred_mask=None,
    mode="uniform",          # "center" | "topk" | "weighted" | "uniform"
    topk=200,               # used for mode="topk"
    temperature=1.0,        # used for mode="weighted" (lower = more center-peaked)
    rng=None,               # np.random.Generator or None
):
    """
    Select a prompt point (x,y).

    candidate region:
      - first click: gt_mask > 0
      - later clicks: (gt_mask > 0) & (pred_mask == 0)

    modes:
      - "center": deterministic argmax(distanceTransform)
      - "topk": random choice among top-k distance pixels (more central set)
      - "weighted": sample with probability proportional to exp(dist/temperature)
      - "uniform": uniform random among candidate pixels
    """
    if rng is None:
        rng = np.random.default_rng()

    if pred_mask is None:
        candidate = (gt_mask > 0).astype(np.uint8)
    else:
        candidate = ((gt_mask > 0) & (pred_mask == 0)).astype(np.uint8)

    if candidate.sum() == 0:
        return None

    # Treat touching edges as boundary: remove candidate pixels on touched edges
    if np.any(gt_mask[0, :] > 0):
        candidate[0, :] = 0
    if np.any(gt_mask[-1, :] > 0):
        candidate[-1, :] = 0
    if np.any(gt_mask[:, 0] > 0):
        candidate[:, 0] = 0
    if np.any(gt_mask[:, -1] > 0):
        candidate[:, -1] = 0

    if candidate.sum() == 0:
        return None

    if mode == "uniform":
        ys, xs = np.where(candidate > 0)
        i = rng.integers(0, len(xs))
        return int(xs[i]), int(ys[i])

    # Distance transform (candidate as foreground)
    candidate_dt = (candidate * 255).astype(np.uint8)
    dist = cv2.distanceTransform(candidate_dt, cv2.DIST_L2, 5)

    # Only consider candidate pixels
    ys, xs = np.where(candidate > 0)
    dvals = dist[ys, xs]

    if mode == "center":
        i = np.argmax(dvals)
        return int(xs[i]), int(ys[i])

    if mode == "topk":
        k = min(topk, len(dvals))
        # pick among the k largest distances
        top_idx = np.argpartition(dvals, -k)[-k:]
        j = rng.integers(0, k)
        i = top_idx[j]
        return int(xs[i]), int(ys[i])

    if mode == "weighted":
        # sample proportional to exp(d / temperature)
        # temperature -> 0 makes it almost argmax, larger makes it flatter
        t = max(float(temperature), 1e-6)
        w = np.exp((dvals - dvals.max()) / t)  # stable
        w = w / (w.sum() + 1e-12)
        i = rng.choice(len(dvals), p=w)
        return int(xs[i]), int(ys[i])

    raise ValueError(f"Unknown mode: {mode}")


#############################################
# Compute Intersection over Union (IoU)
#############################################
def compute_iou(pred_mask, gt_mask):
    if pred_mask is None:
        return 0.0
    pred_bool = pred_mask > 0
    gt_bool = gt_mask > 0
    intersection = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()
    if union == 0:
        return 0.0
    return intersection / union

#############################################
# Multiprocessing: Worker Initialization
#############################################
def worker_init(annotations_path, gaussian_sigma, manual_threshold, epsilon, device, max_points, prompt_iterations, args=None):
    global g_args, dataset, mag_thres
    global pipe

    g_args = args
    mag_thres = args.mag_thres
    # Spawned workers import this module afresh, which resets the legacy
    # module-level dataset variable to "COCO". Keep path resolution consistent
    # with the parent process (notably for DRAM's rebased image paths).
    dataset = args.dataset
    global g_co, g_gaussian_sigma, g_manual_threshold, g_epsilon, g_device, g_max_points, g_prompt_iterations
    g_co = load_coco_api(
        annotations_path,
        getattr(args, "annotations_member", None),
    )
    g_gaussian_sigma = gaussian_sigma
    g_manual_threshold = manual_threshold
    g_epsilon = epsilon
    worker_id = mp.current_process()._identity[0] - 1 if mp.current_process()._identity else 0
    num_gpus = torch.cuda.device_count()
    if num_gpus > 0:
        g_device = torch.device(f"cuda:{worker_id % num_gpus}")
    else:
        g_device = torch.device("cpu")


    pipe = load_gen2seg_pipe_for_mode(args, g_device)

    g_max_points = max_points
    g_prompt_iterations = prompt_iterations


@torch.no_grad()
def build_3c_controlnet_condition_from_multi_masks(
    masks,                      # [B,K,H,W] or [B,1,H,W]
    ch_type="3c_hs",            # "3c_hs" | "3c_hs" | "3c_hl" | "3c_dist" | "3c_mix"
    device="cuda",
    sigma_small_px=8.0,
    sigma_large_px=16.0,
    tau_px=16.0,
    out_range="neg1_1",
    center_click_prob=1.0,

):
    # ---- normalize shape ----
    if masks.ndim == 3:          # [B,H,W] -> [B,1,H,W]
        masks = masks.unsqueeze(1)
    if masks.ndim != 4:
        raise ValueError(f"Expected masks [B,K,H,W] (or [B,H,W]), got {tuple(masks.shape)}")

    masks = masks.to(device=device)
    B, K, H, W = masks.shape

    denom_s = 2.0 * (float(sigma_small_px) ** 2)
    denom_l = 2.0 * (float(sigma_large_px) ** 2)
    tau_px  = float(tau_px)

    # grids
    ys = torch.arange(H, device=device, dtype=torch.float32)
    xs = torch.arange(W, device=device, dtype=torch.float32)
    y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")  # [H,W]

    cond = torch.zeros((B, 3, H, W), device=device, dtype=torch.float32)

    masks_np = (masks.detach().float().cpu().numpy() > 0).astype(np.uint8)  # [B,K,H,W]

    for b in range(B):
        h_s = torch.zeros((H, W), device=device, dtype=torch.float32)
        h_l = torch.zeros((H, W), device=device, dtype=torch.float32)
        c   = torch.zeros((H, W), device=device, dtype=torch.float32)

        any_fg = False

        for k in range(K):
            fg = masks_np[b, k]  # [H,W] uint8
            if fg.sum() == 0:
                continue
            any_fg = True

            # pick ONE point for this instance
            x, y = select_prompt_point(fg, None)

            x = float(x); y = float(y)
            dist_sq = (x_grid - x) ** 2 + (y_grid - y) ** 2
            dist    = torch.sqrt(dist_sq + 1e-12)

            g_s = torch.exp(-dist_sq / denom_s)
            g_l = torch.exp(-dist_sq / denom_l)
            cl  = torch.exp(-dist    / tau_px)

            h_s = torch.maximum(h_s, g_s)
            h_l = torch.maximum(h_l, g_l)
            c   = torch.maximum(c,  cl)

        if not any_fg:
            # fallback point if no masks (should be rare)
            x, y = W // 2, H // 2
            dist_sq = (x_grid - float(x)) ** 2 + (y_grid - float(y)) ** 2
            dist    = torch.sqrt(dist_sq + 1e-12)
            g_s = torch.exp(-dist_sq / denom_s)
            g_l = torch.exp(-dist_sq / denom_l)
            cl  = torch.exp(-dist    / tau_px)
            h_s = torch.maximum(h_s, g_s)
            h_l = torch.maximum(h_l, g_l)
            c   = torch.maximum(c,  cl)

        if ch_type == "3c_dist":
            cond[b, 0] = c
            cond[b, 1] = c
            cond[b, 2] = c
        elif ch_type == "3c_hs":
            cond[b, 0] = h_s
            cond[b, 1] = h_l
            cond[b, 2] = h_s
        elif ch_type == "3c_hl":
            cond[b, 0] = h_l
            cond[b, 1] = h_l
            cond[b, 2] = h_l
        else:  # "3c_mix"
            cond[b, 0] = h_s
            cond[b, 1] = h_l
            cond[b, 2] = h_l

    if out_range == "neg1_1":
        cond = cond.clamp(0, 1)
        cond = cond * 2.0 - 1.0

    return cond


def centroid_click_from_mask(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    cx = xs.mean()
    cy = ys.mean()
    # snap to nearest GT pixel
    idx = np.argmin((xs - cx)**2 + (ys - cy)**2)
    return int(xs[idx]), int(ys[idx])


def inference_controlnet(image, gt_mask, device, threshold=None):
    if threshold is None:
        threshold = mag_thres

    orig_res = image.size

    score_map, cond = infer_controlnet_score_map(image, gt_mask, device)

    pred_mask = (score_map >= threshold).astype(np.uint8) * 255

    feature_image = Image.fromarray(pred_mask).resize(orig_res, Image.NEAREST)

    return feature_image, score_map, cond


def inference_image(image):
    """Run the released, unconditioned Gen2Seg model on a PIL RGB image."""
    image = image.convert("RGB")
    orig_res = image.size

    aug_name = getattr(g_args, "augmentation", "original")
    image = apply_eval_augmentation(image, aug_name)

    with torch.no_grad():
        seg = pipe(image).prediction.squeeze()

    seg = np.array(seg).astype(np.uint8)
    feature_image = Image.fromarray(seg).resize(orig_res, Image.LANCZOS).convert("RGB")
    return feature_image


def inference(image_path):
    with Image.open(image_path) as image:
        return inference_image(image)

#############################################
# Multiprocessing: Per-Annotation Worker Function
#############################################
def process_annotation(ann):
    """
    Processes one annotation: loads the feature image, computes iterative prompt masks,
    and returns the per-prompt IoU values along with the object's size category.
    """
    report_speed = bool(getattr(g_args, "report_speed", False))
    speed = _new_speed_record("Gen2Seg") if report_speed else None
    if report_speed:
        _reset_peak_memory(g_device)
        end_to_end_start = _start_timer(g_device)

    gt_mask_orig = g_co.annToMask(ann)
    if gt_mask_orig.sum() == 0:
        return None
    img_info = g_co.loadImgs(ann['image_id'])[0]

    try:
        # Use the same dataset-root/ZIP-aware resolver as every other evaluator.
        source_image = open_dataset_image(img_info)
        inference_start = _start_timer(g_device) if report_speed else None
        img = inference_image(source_image)
        if report_speed:
            speed["model_inference_s"] += _stop_timer(
                inference_start, g_device
            )
    except Exception as e:
        print(f"Error running Gen2Seg for {img_info.get('file_name')}: {e}")
        return None

    orig_w, orig_h = img.size
    max_size = 1024
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    gt_mask = cv2.resize(gt_mask_orig, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    area = gt_mask_orig.sum()
    if area < 1024:
        size_cat = "small"
    elif area < 9216:
        size_cat = "medium"
    else:
        size_cat = "large"

    img_np = np.array(img).astype(np.float32)
    features_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (3, H, W)
    _, H, W = features_tensor.shape
    features_tensor = features_tensor.to(g_device)

    features_np = features_tensor.cpu().permute(1, 2, 0).numpy()
    guidance_img = np.clip(features_np, 0, 255).astype(np.uint8)

    prompt_points = []
    instance_ious = {}
    current_pred_mask = None
    last_iou = 0.0

    for i in range(1, g_max_points + 1):
        new_point = select_evaluation_prompt(
            gt_mask, current_pred_mask, ann["id"], i
        )
        if new_point is None:
            current_iou = compute_iou(current_pred_mask, gt_mask)
            if current_iou < last_iou:
                current_iou = last_iou
            for j in g_prompt_iterations:
                if j >= i and j not in instance_ious:
                    instance_ious[j] = current_iou
            break

        prompt_points.append(new_point)
        prompt_start = _start_timer(g_device) if report_speed else None
        current_pred_mask = compute_predicted_mask(
            prompt_points, features_tensor, H, W,
            g_gaussian_sigma, g_manual_threshold, g_epsilon, g_device, guidance_img
        )
        if report_speed:
            speed["prompt_s"].append(_stop_timer(prompt_start, g_device))
            speed["num_prompts"] += 1
        if i in g_prompt_iterations:
            iou = compute_iou(current_pred_mask, gt_mask)
            if i > 1 and iou < last_iou:
                iou = last_iou
            instance_ious[i] = iou
            last_iou = iou

    if instance_ious:
        last_iou = instance_ious[max(instance_ious.keys())]
    else:
        last_iou = 0.0
    for n in g_prompt_iterations:
        if n not in instance_ious:
            instance_ious[n] = last_iou

    if report_speed:
        speed["end_to_end_s"] = _stop_timer(end_to_end_start, g_device)
        _record_peak_memory(speed, g_device)
        return instance_ious, size_cat, speed
    return (instance_ious, size_cat)


def process_annotation_with_controlnet(ann):
    """
    Processes one annotation: loads the feature image, computes iterative prompt masks,
    and returns the per-prompt IoU values along with the object's size category.
    """
    report_speed = bool(getattr(g_args, "report_speed", False))
    speed = _new_speed_record("Prompt2Seg") if report_speed else None
    if report_speed:
        _reset_peak_memory(g_device)
        end_to_end_start = _start_timer(g_device)

    gt_mask_orig = g_co.annToMask(ann)
    if gt_mask_orig.sum() == 0:
        return None

    cache_path = None
    if getattr(g_args, "save_pred_cache", False):
        os.makedirs(g_args.pred_cache_dir, exist_ok=True)
        cache_path = get_cache_path(g_args.pred_cache_dir, ann)
        if getattr(g_args, "resume_pred_cache", False) and os.path.exists(cache_path):
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    if "gt_mask" in cached and (
                        "score_maps" in cached or "score_map" in cached
                    ):
                        return None
            except (OSError, EOFError, ValueError, zipfile.BadZipFile):
                print(
                    f"Replacing incomplete/corrupt cache file: {cache_path}",
                    flush=True,
                )

    img_info = g_co.loadImgs(ann['image_id'])[0]
    image_path = get_image_path_from_img_info(img_info)
    if not getattr(g_args, "images_zip", None) and not os.path.exists(image_path):
        print(f"Feature image not found: {image_path}")
        return None
    try:
        img = open_dataset_image(img_info)
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        return None

    orig_w, orig_h = img.size
    max_size = 1024
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    gt_mask = cv2.resize(gt_mask_orig, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    area = gt_mask_orig.sum()
    if area < 1024:
        size_cat = "small"
    elif area < 9216:
        size_cat = "medium"
    else:
        size_cat = "large"


    prompt_points = []
    instance_ious = {}
    current_pred_mask = None
    last_iou = 0.0

    score_map = None
    score_maps = []
    for i in range(1, g_max_points + 1):
        new_point = select_evaluation_prompt(
            gt_mask, current_pred_mask, ann["id"], i
        )
        if new_point is None:
            current_iou = max(compute_iou(current_pred_mask, gt_mask), last_iou)
            for j in g_prompt_iterations:
                if j >= i and j not in instance_ious:
                    instance_ious[j] = current_iou
            break

        prompt_points.append(new_point)
        prompt_start = _start_timer(g_device) if report_speed else None
        score_map, _ = infer_controlnet_score_map(img, gt_mask, g_device, prompt_points=prompt_points)
        score_maps.append(score_map.astype(np.float32))
        current_pred_mask = (score_map >= mag_thres).astype(np.uint8) * 255
        if report_speed:
            elapsed = _stop_timer(prompt_start, g_device)
            speed["prompt_s"].append(elapsed)
            speed["model_inference_s"] += elapsed
            speed["num_prompts"] += 1
        if i in g_prompt_iterations:
            iou = compute_iou(current_pred_mask, gt_mask)
            # Keep positive multi-click reporting monotonic.
            if i > 1 and iou < last_iou and not False:
                iou = last_iou
            instance_ious[i] = iou
            last_iou = iou

    if cache_path is not None and score_maps:
        np.savez_compressed(cache_path, score_maps=np.stack(score_maps, axis=0), score_map=score_maps[-1], gt_mask=gt_mask.astype(np.uint8), size_cat=size_cat, image_id=ann['image_id'], ann_id=ann['id'], file_name=img_info['file_name'], num_prompts=len(prompt_points), prompt_points=np.asarray(prompt_points, dtype=np.int32), click_selection_threshold=float(mag_thres))
        if getattr(g_args, "flush_pred_cache", False):
            _flush_file_from_page_cache(cache_path)
        # Prompt outputs are CPU arrays; collect periodically during long cache jobs.
        del score_maps
        gc.collect()

    if instance_ious:
        last_iou = instance_ious[max(instance_ious.keys())]
    else:
        last_iou = 0.0
    for n in g_prompt_iterations:
        if n not in instance_ious:
            instance_ious[n] = last_iou


    if report_speed:
        speed["end_to_end_s"] = _stop_timer(end_to_end_start, g_device)
        _record_peak_memory(speed, g_device)
        return instance_ious, size_cat, speed
    return (instance_ious, size_cat)


def to_rgb_uint8(img):
    """Accepts PIL or np; returns RGB uint8 HxWx3."""
    if isinstance(img, Image.Image):
        img = np.array(img.convert("RGB"))
    elif isinstance(img, np.ndarray):
        if img.ndim == 2:  # HxW
            img = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[-1] == 1:  # HxWx1
            img = np.repeat(img, 3, axis=-1)
        elif img.ndim == 3 and img.shape[-1] >= 3:  # HxWxC
            img = img[:, :, :3]
        else:
            raise ValueError(f"Unexpected img shape: {img.shape}")
    else:
        raise TypeError(f"Unsupported type: {type(img)}")

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(img)

def cond_to_rgb_uint8(cond, target_hw):
    """
    cond tensor -> RGB uint8 HxWx3, resized to target_hw=(H,W)
    Handles: [1,3,H,W], [3,H,W], [1,H,W,3], [H,W,3], [H,W]
    """
    Ht, Wt = target_hw

    if isinstance(cond, torch.Tensor):
        c = cond.detach().float().cpu()
    else:
        c = torch.tensor(cond).float()

    # squeeze batch dim if present
    if c.ndim == 4 and c.shape[0] == 1:
        c = c[0]

    # to HWC numpy
    if c.ndim == 3 and c.shape[0] == 3:          # CHW -> HWC
        c = c.permute(1, 2, 0)
    elif c.ndim == 3 and c.shape[-1] == 3:       # already HWC
        pass
    elif c.ndim == 2:                             # HW -> HWC
        c = c.unsqueeze(-1).repeat(1, 1, 3)
    elif c.ndim == 3 and c.shape[-1] == 1:       # HW1 -> HW3
        c = c.repeat(1, 1, 3)
    else:
        raise ValueError(f"Unexpected cond shape after squeeze: {tuple(c.shape)}")

    c = c.numpy()

    # map to [0,255]
    if c.max() <= 1.0 and c.min() >= 0.0:
        c = c * 255.0
    else:
        cmin, cmax = float(c.min()), float(c.max())
        if cmax > cmin:
            c = (c - cmin) / (cmax - cmin) * 255.0
        else:
            c = np.zeros_like(c)

    c = np.clip(c, 0, 255).astype(np.uint8)
    c = cv2.resize(c, (Wt, Ht), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(c)

def overlay_safe(base_img, cond, alpha=0.4):
    """base_img: PIL or np; cond: torch or np; returns RGB uint8 HxWx3"""
    base = to_rgb_uint8(base_img)
    H, W = base.shape[:2]
    overlay = cond_to_rgb_uint8(cond, target_hw=(H, W))

    # final sanity
    if overlay.shape != base.shape:
        overlay = cv2.resize(overlay, (W, H), interpolation=cv2.INTER_NEAREST)
        overlay = overlay[:, :, :3]

    out = cv2.addWeighted(base, 1 - alpha, overlay, alpha, 0)
    return out

def overlay_rgb(base_rgb, overlay_rgb, alpha=0.4):
    """Both RGB uint8, same HxW."""
    return cv2.addWeighted(base_rgb, 1 - alpha, overlay_rgb, alpha, 0)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images_in_dir(root_dir, recursive=True):
    root_dir = Path(root_dir)

    # The image-only visualization interface historically accepted a directory.
    # Also accept one explicit image so different files in the same directory
    # can be evaluated with different manual click coordinates.
    if root_dir.is_file():
        return [root_dir] if root_dir.suffix.lower() in IMAGE_EXTENSIONS else []

    if recursive:
        image_paths = [
            p for p in root_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    else:
        image_paths = [
            p for p in root_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

    return sorted(image_paths)


def sample_random_points(W, H, n_points, rng=None, margin=5):
    """
    Random independent clicks inside one image.
    No mask, no prediction feedback, no GT.
    """
    if rng is None:
        rng = np.random.default_rng()

    x0 = min(max(margin, 0), max(W - 1, 0))
    y0 = min(max(margin, 0), max(H - 1, 0))
    x1 = max(x0 + 1, W - margin)
    y1 = max(y0 + 1, H - margin)

    points = []
    for _ in range(n_points):
        x = int(rng.integers(x0, x1))
        y = int(rng.integers(y0, y1))
        points.append((x, y))

    return points


def points_to_sparse_masks(points, H, W, device):
    """
    Convert random points to fake instance masks [1, K, H, W].

    This lets you reuse build_3c_controlnet_condition_from_multi_masks().
    Each point is treated as one tiny instance mask.
    """
    if len(points) == 0:
        points = [(W // 2, H // 2)]

    masks = torch.zeros(
        (1, len(points), H, W),
        dtype=torch.uint8,
        device=device,
    )

    for k, (x, y) in enumerate(points):
        x = int(np.clip(x, 0, W - 1))
        y = int(np.clip(y, 0, H - 1))
        masks[0, k, y, x] = 1

    return masks


def color_output_with_black_background(pred, score_map, threshold):
    """
    Keep original colored prediction, but set low-score/background pixels to black.

    pred:
        HxWx3 colored model output, or HxW single-channel output
    score_map:
        HxW magnitude/confidence map
    """
    pred = pred.astype(np.float32)

    if pred.ndim == 2:
        pred_color = np.stack([pred, pred, pred], axis=-1)
    else:
        pred_color = pred[:, :, :3]

    pred_color = np.clip(pred_color, 0, 255).astype(np.uint8)

    keep = score_map >= threshold
    pred_color[~keep] = 0

    return pred_color

@torch.no_grad()
def infer_controlnet_score_map(
    image,
    gt_mask,
    device,
    prompt_points=None,
):
    """
    Runs ControlNet once and returns continuous score map before thresholding.

    Augmentation is applied to the RGB image before ControlNet inference.
    The GT mask / condition is not augmented because these are photometric transforms.
    """
    aug_name = getattr(g_args, "augmentation", "original")

    # Keep same size, only change image appearance.
    image_for_model = apply_eval_augmentation(image, aug_name)

    if prompt_points is None:
        condition_masks = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0)
        cond = build_3c_controlnet_condition_from_multi_masks(
            masks=condition_masks,
            ch_type="3c_hs",
            device=device,
        )
    else:
        height, width = gt_mask.shape[:2]
        condition_masks = points_to_sparse_masks(
            prompt_points, H=height, W=width, device=device
        )
        cond = build_3c_controlnet_condition_from_multi_masks(
            masks=condition_masks,
            ch_type="3c_hs",
            device=device,
        )

    with torch.no_grad():
        out = pipe(
            image_for_model,
            cond,
            processing_resolution=g_args.processing_resolution,
        ).prediction

    pred = out[0] if out.ndim == 4 else out
    pred = pred.astype(np.float32)

    if pred.ndim == 3:
        score_map = np.linalg.norm(pred, axis=-1)
    else:
        score_map = pred

    target_w, target_h = image.size
    if score_map.shape[:2] != (target_h, target_w):
        score_map = cv2.resize(
            score_map,
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR,
        )

    return score_map.astype(np.float32), cond

def draw_prompt_star(
    img,
    center,
    is_positive=True,
    marker_size=20,
    thickness=2,
    outline_thickness=4,
):
    """
    Draw a prompt point marker:
      - positive: green star
      - with white outline for visibility
    """
    x, y = int(center[0]), int(center[1])

    color = (0, 255, 0)

    # white outline
    cv2.drawMarker(
        img,
        (x, y),
        (255, 255, 255),
        markerType=cv2.MARKER_STAR,
        markerSize=marker_size,
        thickness=outline_thickness,
        line_type=cv2.LINE_AA,
    )

    # colored inner star
    cv2.drawMarker(
        img,
        (x, y),
        color,
        markerType=cv2.MARKER_STAR,
        markerSize=marker_size,
        thickness=thickness,
        line_type=cv2.LINE_AA,
    )

    return img

def draw_star(
    img,
    center,
    color=(0, 255, 0),
    radius=10,
    thickness=2,
    line_type=cv2.LINE_AA,
):
    """
    Draw an 8-point star centered at (x, y).
    """
    x, y = int(center[0]), int(center[1])

    # main cross
    cv2.line(img, (x - radius, y), (x + radius, y), color, thickness, line_type)
    cv2.line(img, (x, y - radius), (x, y + radius), color, thickness, line_type)

    # diagonals
    d = int(round(radius / np.sqrt(2)))
    cv2.line(img, (x - d, y - d), (x + d, y + d), color, thickness, line_type)
    cv2.line(img, (x - d, y + d), (x + d, y - d), color, thickness, line_type)

    return img


def visualize_image_only(
    image_path,
    output_dir,
    device,
    max_points=1,
    random_seed=None,
    max_size=1024,
    gaussian_sigma=0.01,
    manual_threshold=3,
    epsilon=1e-6,
    manual_points=None,
):
    image_path = Path(image_path)

    try:
        # Keep the source photograph separate from Gen2Seg's predicted feature
        # image. The latter is used for postprocessing; overlays must use the
        # former.
        with Image.open(image_path) as source:
            source_img = source.convert("RGB").copy()
        feature_img = inference_image(source_img)
    except Exception as e:
        print(f"Error opening/inferencing image {image_path}: {e}")
        return None

    orig_w, orig_h = source_img.size
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    if (new_w, new_h) != source_img.size:
        source_img = source_img.resize((new_w, new_h), Image.LANCZOS)
    if (new_w, new_h) != feature_img.size:
        feature_img = feature_img.resize((new_w, new_h), Image.LANCZOS)

    if manual_points is not None:
        if len(manual_points) < max_points:
            raise ValueError(
                f"Received {len(manual_points)} manual points but "
                f"--max_points={max_points}"
            )
        all_points = []
        for x, y in manual_points[:max_points]:
            if not (0 <= x < orig_w and 0 <= y < orig_h):
                raise ValueError(
                    f"Manual point ({x}, {y}) is outside original image "
                    f"bounds {orig_w}x{orig_h}: {image_path}"
                )
            all_points.append((int(round(x * scale)), int(round(y * scale))))
    else:
        rng = np.random.default_rng(random_seed)
        all_points = sample_random_points(
            W=new_w, H=new_h, n_points=max_points, rng=rng, margin=5
        )
    source_rgb = np.array(source_img).astype(np.uint8)
    img_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)

    # same feature/postprocess setup as process_annotation
    feature_np = np.array(feature_img).astype(np.float32)
    features_tensor = torch.from_numpy(feature_np).permute(2, 0, 1).to(device)
    _, H, W = features_tensor.shape
    guidance_img = np.clip(
        features_tensor.detach().cpu().permute(1, 2, 0).numpy(), 0, 255
    ).astype(np.uint8)

    image_output_dir = os.path.join(output_dir, image_path.stem)
    os.makedirs(image_output_dir, exist_ok=True)

    prompt_points = []
    current_pred_mask = None

    for i in range(1, max_points + 1):
        prompt_points.append(all_points[i - 1])

        try:
            current_pred_mask = compute_predicted_mask(
                prompt_points,
                features_tensor,
                H,
                W,
                gaussian_sigma,
                manual_threshold,
                epsilon,
                device,
                guidance_img,
            )
        except Exception as e:
            print(f"Image-only postprocessing failed for {image_path}: {e}", flush=True)
            return None

        pred_mask = (current_pred_mask > 0).astype(np.uint8) * 255

        vis_img = img_bgr.copy()
        input_star_img = img_bgr.copy()

        # Blend red only over the postprocessed foreground represented by the
        # saved iter_i_mask.png. Pixels outside the mask remain unchanged.
        selected = pred_mask > 0
        red = np.zeros_like(vis_img)
        red[..., 2] = 255
        vis_img[selected] = cv2.addWeighted(
            vis_img[selected], 0.7, red[selected], 0.3, 0
        )

        for pt in prompt_points:
            draw_prompt_star(vis_img, pt, is_positive=True, marker_size=20)
            draw_prompt_star(input_star_img, pt, is_positive=True, marker_size=20)

        out_vis = os.path.join(image_output_dir, f"iter_{i}.png")
        out_mask = os.path.join(image_output_dir, f"iter_{i}_mask.png")
        out_input = os.path.join(image_output_dir, f"iter_{i}_input_points.png")

        cv2.imwrite(out_vis, vis_img)
        cv2.imwrite(out_mask, pred_mask)
        cv2.imwrite(out_input, input_star_img)


    return True


def visualize_image_only_controlnet(
    image_path,
    output_dir,
    device,
    max_points=1,
    random_seed=None,
    max_size=1024,
    manual_points=None,
):
    """
    Visualize one image without labels.

    Random points are sampled independently once.
    iter_1 uses first point.
    iter_2 uses first two points.
    iter_3 uses first three points.
    """
    image_path = Path(image_path)

    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        return None

    orig_w, orig_h = img.size
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    if manual_points is not None:
        if len(manual_points) < max_points:
            raise ValueError(
                f"Received {len(manual_points)} manual points but "
                f"--max_points={max_points}"
            )
        all_points = []
        for x, y in manual_points[:max_points]:
            if not (0 <= x < orig_w and 0 <= y < orig_h):
                raise ValueError(
                    f"Manual point ({x}, {y}) is outside original image "
                    f"bounds {orig_w}x{orig_h}: {image_path}"
                )
            all_points.append((int(round(x * scale)), int(round(y * scale))))
    else:
        rng = np.random.default_rng(random_seed)
        all_points = sample_random_points(
            W=new_w,
            H=new_h,
            n_points=max_points,
            rng=rng,
            margin=5,
        )
    img_rgb = np.array(img).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    image_output_dir = os.path.join(output_dir, image_path.stem)
    os.makedirs(image_output_dir, exist_ok=True)

    prompt_points = []

    for i in range(1, max_points + 1):
        prompt_points.append(all_points[i - 1])
        try:
            score_map, pred_mask, colored_output_black_bg, cond = infer_controlnet_score_map_from_random_points(
                image=img,
                prompt_points=prompt_points,
                device=device,
                threshold=mag_thres,
            )
        except Exception as e:
            print(f"Image-only inference failed for {image_path}: {e}", flush=True)
            return None

        vis_img = img_bgr.copy()
        input_star_img = img_bgr.copy()

        pred_mask_color = np.zeros_like(vis_img)
        pred_mask_color[pred_mask > 0] = (0, 0, 255)
        vis_img = cv2.addWeighted(vis_img, 0.7, pred_mask_color, 0.3, 0)

        for j, pt in enumerate(prompt_points, start=1):
            draw_prompt_star(vis_img, pt, is_positive=True, marker_size=20)
            draw_prompt_star(input_star_img, pt, is_positive=True, marker_size=20)

            """
            cv2.putText(
                vis_img,
                (pt[0] + 12, pt[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                input_star_img,
                (pt[0] + 12, pt[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            """

        cv2.putText(
            vis_img,
            f"Random clicks: {i}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        out_vis = os.path.join(image_output_dir, f"iter_{i}.png")
        out_mask = os.path.join(image_output_dir, f"iter_{i}_mask.png")
        out_cond = os.path.join(image_output_dir, f"iter_{i}_cond_overlay.png")
        out_score = os.path.join(image_output_dir, f"iter_{i}_score.png")
        out_input = os.path.join(image_output_dir, f"iter_{i}_input_points.png")
        out_colored = os.path.join(image_output_dir, f"iter_{i}_colored_black_bg.png")

        cv2.imwrite(out_vis, vis_img)
        cv2.imwrite(out_mask, pred_mask)
        cv2.imwrite(out_input, input_star_img)


        cond_overlay_rgb = overlay_safe(img, cond, alpha=0.4)
        cond_overlay_bgr = cv2.cvtColor(cond_overlay_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_cond, cond_overlay_bgr)

        colored_bgr = cv2.cvtColor(colored_output_black_bg, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_colored, colored_bgr)

        score_norm = score_map - score_map.min()
        score_max = score_norm.max()

        if score_max > 0:
            score_norm = score_norm / score_max
        else:
            score_norm = np.zeros_like(score_norm)

        score_vis = (score_norm * 255).astype(np.uint8)
        cv2.imwrite(out_score, score_vis)


    return True


def visualize_image_directory_controlnet(
    images_dir,
    output_dir,
    device,
    max_points=1,
    recursive=True,
    max_images=None,
    random_seed=10,
    gaussian_sigma=0.01, manual_threshold=3, epsilon=1e-6,
    manual_points=None,
):
    image_paths = list_images_in_dir(
        root_dir=images_dir,
        recursive=recursive,
    )

    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]

    if len(image_paths) == 0:
        print(f"No images found in: {images_dir}")
        return

    print(f"Image-only visualization mode: found {len(image_paths)} images.")

    os.makedirs(output_dir, exist_ok=True)

    for idx, image_path in enumerate(tqdm(image_paths, desc="Visualizing image-only")):
        seed = None if random_seed is None else int(random_seed) + idx

        if getattr(g_args, "conditioning_mode", "ControlNet") == "Prompt":
            visualize_image_only(
                image_path=image_path,
                output_dir=output_dir,
                device=device,
                max_points=max_points,
                random_seed=seed,
                gaussian_sigma=gaussian_sigma,
                manual_threshold=manual_threshold,
                epsilon=epsilon,
                manual_points=manual_points,
            )
        else:
            visualize_image_only_controlnet(
                image_path=image_path,
                output_dir=output_dir,
                device=device,
                max_points=max_points,
                random_seed=seed,
                manual_points=manual_points,
            )

def visualize_annotation(ann, coco, gaussian_sigma, manual_threshold, epsilon, device,
                         max_points, prompt_iterations, output_dir, orig_images_dir, selected_dir):
    """
    Visualizes the iterative prompt process on one annotation and saves each iteration's
    visualization to disk.

    Additionally, if the IoU at 1, 2, or 3 prompt points is higher than 0.85,
    saves the predicted mask and the original image with overlayed prompt points.

    At the end, saves:
        final_star_overlay.png  -> original/guidance image + predicted mask overlay + star points
        final_input_points.png  -> original/guidance image + star points only
        final_mask.png          -> final predicted mask
        final_masked_image.png  -> original/guidance image masked by final prediction
    """


    img_info = coco.loadImgs(ann["image_id"])[0]
    feature_path = get_image_path_from_img_info(img_info)

    if not os.path.exists(feature_path):
        print(f"Feature image not found: {feature_path}")
        return None

    try:
        img = inference(feature_path)
    except Exception as e:
        print(f"Error opening image {feature_path}: {e}")
        return None

    orig_w, orig_h = img.size
    max_size = 1024
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    gt_mask_orig = coco.annToMask(ann)
    gt_mask = cv2.resize(gt_mask_orig, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    if gt_mask.sum() == 0:
        print(f"Annotation {ann['id']} has zero area; skipping visualization.")
        return None

    img_np = np.array(img).astype(np.float32)
    features_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
    _, H, W = features_tensor.shape
    features_tensor = features_tensor.to(device)

    features_np = features_tensor.cpu().permute(1, 2, 0).numpy()
    guidance_img = np.clip(features_np, 0, 255).astype(np.uint8)
    guidance_bgr = cv2.cvtColor(guidance_img, cv2.COLOR_RGB2BGR)

    ann_output_dir = os.path.join(output_dir, f"annotation_{ann['id']}")
    os.makedirs(ann_output_dir, exist_ok=True)

    selected_saved = False

    prompt_points = []
    current_pred_mask = None
    last_iou = 0.0

    final_pred_mask = None
    final_prompt_points = None
    final_iou = 0.0

    for i in range(1, max_points + 1):
        new_point = select_prompt_point(gt_mask, current_pred_mask)

        if new_point is None:
            break

        prompt_points.append(new_point)

        current_pred_mask = compute_predicted_mask(
            prompt_points,
            features_tensor,
            H,
            W,
            gaussian_sigma,
            manual_threshold,
            epsilon,
            device,
            guidance_img,
        )

        pred_mask_bin = (current_pred_mask > 0).astype(np.uint8) * 255

        iou = compute_iou(current_pred_mask, gt_mask)

        if i > 1 and iou < last_iou:
            iou = last_iou

        last_iou = iou

        vis_img = guidance_bgr.copy()

        pred_mask_color = np.zeros_like(vis_img)
        pred_mask_color[pred_mask_bin > 0] = (0, 0, 255)

        vis_img = cv2.addWeighted(vis_img, 0.7, pred_mask_color, 0.3, 0)

        gt_mask_uint8 = (gt_mask > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            gt_mask_uint8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(vis_img, contours, -1, (0, 255, 0), 2)

        for pt in prompt_points:
            draw_prompt_star(vis_img, pt, marker_size=20)

        cv2.putText(
            vis_img,
            f"Iter: {i}  IoU: {iou:.4f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        out_filename = os.path.join(ann_output_dir, f"iter_{i}.png")
        cv2.imwrite(out_filename, vis_img)


        final_pred_mask = pred_mask_bin.copy()
        final_prompt_points = list(prompt_points)
        final_iou = iou

        # Save selected results if IoU > 0.85 at iterations 1, 2, or 3.
        if i in {1, 2, 3} and iou > 0.85:
            orig_img_path = os.path.join(orig_images_dir, img_info["file_name"])

            if not os.path.exists(orig_img_path):
                print(f"Original image not found: {orig_img_path}")
            else:
                try:
                    orig_img = Image.open(orig_img_path).convert("RGB")

                    if orig_img.size != (new_w, new_h):
                        orig_img = orig_img.resize((new_w, new_h), Image.LANCZOS)

                    orig_img_np = np.array(orig_img).astype(np.uint8)
                    orig_img_bgr = cv2.cvtColor(orig_img_np, cv2.COLOR_RGB2BGR)

                    selected_input_points = orig_img_bgr.copy()
                    selected_star_overlay = orig_img_bgr.copy()

                    selected_mask_color = np.zeros_like(selected_star_overlay)
                    selected_mask_color[pred_mask_bin > 0] = (0, 0, 255)
                    selected_star_overlay = cv2.addWeighted(
                        selected_star_overlay,
                        0.7,
                        selected_mask_color,
                        0.3,
                        0,
                    )

                    for pt in prompt_points:
                        draw_prompt_star(selected_input_points, pt, marker_size=20)
                        draw_prompt_star(selected_star_overlay, pt, marker_size=20)

                    selected_mask_bool = pred_mask_bin > 0
                    selected_masked_img = np.zeros_like(orig_img_bgr)
                    selected_masked_img[selected_mask_bool] = orig_img_bgr[selected_mask_bool]

                    os.makedirs(selected_dir, exist_ok=True)

                    base_filename = f"{img_info['id']}_{ann['id']}_{i}"

                    selected_img_filename = os.path.join(
                        selected_dir,
                        base_filename + "_input_points.png",
                    )
                    selected_overlay_filename = os.path.join(
                        selected_dir,
                        base_filename + "_star_overlay.png",
                    )
                    mask_filename = os.path.join(
                        selected_dir,
                        base_filename + "_mask.png",
                    )
                    masked_img_filename = os.path.join(
                        selected_dir,
                        base_filename + "_masked_image.png",
                    )

                    cv2.imwrite(selected_img_filename, selected_input_points)
                    cv2.imwrite(selected_overlay_filename, selected_star_overlay)
                    cv2.imwrite(mask_filename, pred_mask_bin)
                    cv2.imwrite(masked_img_filename, selected_masked_img)


                    selected_saved = True

                except Exception as e:
                    print(f"Error processing original image for annotation {ann['id']}: {e}")

    # Save final starred overlay and final masked images.
    if final_pred_mask is not None:
        # Use the RGB feature map produced by inference(feature_path)
        # guidance_bgr is the feature map in OpenCV BGR format.
        final_base_bgr = guidance_bgr.copy()

        final_input_points_img = final_base_bgr.copy()
        final_star_overlay_img = final_base_bgr.copy()

        final_mask_bool = final_pred_mask > 0

        # Red overlay on feature map
        final_mask_color = np.zeros_like(final_star_overlay_img)
        final_mask_color[final_mask_bool] = (0, 0, 255)

        final_star_overlay_img = cv2.addWeighted(
            final_star_overlay_img,
            0.7,
            final_mask_color,
            0.3,
            0,
        )

        # Draw GT contour
        gt_mask_uint8 = (gt_mask > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            gt_mask_uint8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(final_star_overlay_img, contours, -1, (0, 255, 0), 2)

        # Draw prompt stars
        for pt in final_prompt_points:
            draw_prompt_star(final_input_points_img, pt, marker_size=20)
            draw_prompt_star(final_star_overlay_img, pt, marker_size=20)

        cv2.putText(
            final_star_overlay_img,
            f"Final IoU: {final_iou:.4f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        # Binary mask
        final_binary_mask = final_pred_mask.copy()

        # Feature map masked by prediction:
        # background black, predicted instance in original feature-map colors
        final_feature_mask_color = np.zeros_like(final_base_bgr)
        final_feature_mask_color[final_mask_bool] = final_base_bgr[final_mask_bool]

        # Optional: original feature map with only outside-mask blacked out
        final_masked_image = final_feature_mask_color.copy()

        final_overlay_path = os.path.join(ann_output_dir, "final_star_overlay.png")
        final_input_path = os.path.join(ann_output_dir, "final_input_points.png")
        final_mask_path = os.path.join(ann_output_dir, "final_mask_binary.png")
        final_masked_image_path = os.path.join(ann_output_dir, "final_masked_feature_color.png")
        final_feature_full_path = os.path.join(ann_output_dir, "final_feature_full.png")

        cv2.imwrite(final_overlay_path, final_star_overlay_img)
        cv2.imwrite(final_input_path, final_input_points_img)
        cv2.imwrite(final_mask_path, final_binary_mask)
        cv2.imwrite(final_masked_image_path, final_masked_image)
        cv2.imwrite(final_feature_full_path, final_base_bgr)

    return selected_saved


#############################################
# Visualization Function for a Single Annotation
#############################################

@torch.no_grad()
def infer_controlnet_score_map_from_random_points(image, prompt_points, device, threshold=None):
    """
    Inference from random clicks only. Uses existing: build_3c_controlnet_condition_from_multi_masks()
    """
    if threshold is None:
        threshold = mag_thres

    W, H = image.size
    point_masks = points_to_sparse_masks( points=prompt_points, H=H, W=W, device=device)
    cond = build_3c_controlnet_condition_from_multi_masks(masks=point_masks, ch_type="3c_hs", device=device, )
    with torch.no_grad():
        out = pipe(image, cond).prediction
        pred = out[0] if out.ndim == 4  else out
        pred = pred.astype(np.float32)

        if pred.ndim == 3:
            score_map = np.linalg.norm(pred, axis=-1)
        else:
            score_map = pred

        if score_map.shape[:2] != (H, W):
            score_map = cv2.resize( score_map, (W, H), interpolation=cv2.INTER_LINEAR)
        if pred.shape[:2] != (H, W):
            pred = cv2.resize( pred, (W, H), interpolation=cv2.INTER_NEAREST)

        pred_mask = (score_map >= threshold).astype(np.uint8) * 255
        colored_output_black_bg = color_output_with_black_background( pred=pred, score_map=score_map, threshold=threshold)

    return score_map.astype(np.float32), pred_mask, colored_output_black_bg, cond

def visualize_annotation_controlnet(ann, coco, gaussian_sigma, manual_threshold, epsilon, device,
                         max_points, prompt_iterations, output_dir, orig_images_dir, selected_dir):
    """
    Visualizes the iterative prompt process on one annotation and saves each iteration's
    visualization to disk. Additionally, if the IoU at 1, 2, or 3 prompt points is higher than 0.85,
    saves the predicted mask and the original image (from orig_images_dir) with overlayed prompt points.
    """


    img_info = coco.loadImgs(ann['image_id'])[0]
    image_path = get_image_path_from_img_info(img_info)
    try:
        # Use the same dataset-root/ZIP-aware loader as quantitative evaluation.
        img = open_dataset_image(img_info)
    except Exception as e:
        print(f"Error opening image {image_path}: {e}")
        return None

    orig_w, orig_h = img.size
    max_size = 1024
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    gt_mask_orig = coco.annToMask(ann)
    gt_mask = cv2.resize(gt_mask_orig, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    gt_mask_uint8 = (gt_mask > 0).astype(np.uint8) * 255

    ann_output_dir = os.path.join(output_dir, f"annotation_{ann['id']}")
    if not os.path.exists(ann_output_dir):
        os.makedirs(ann_output_dir)

    selected_saved = False

    if gt_mask.sum() == 0:
        print(f"Annotation {ann['id']} has zero area; skipping visualization.")
        return

    prompt_points = []
    current_pred_mask = None
    last_iou = 0.0

    for i in range(1, max_points + 1):
        new_point = select_evaluation_prompt(
            gt_mask, current_pred_mask, ann["id"], i
        )
        if new_point is None:
            break

        prompt_points.append(new_point)

        # Use precisely the same conditioning and thresholding path as the
        # quantitative positive-click evaluation.
        score_map, cond = infer_controlnet_score_map(image=img, gt_mask=gt_mask, device=device, prompt_points=prompt_points)
        current_pred_mask_img = (
            (score_map >= mag_thres).astype(np.uint8) * 255
        )
        colored_output_black_bg = np.repeat(
            current_pred_mask_img[:, :, None], 3, axis=2
        )

        current_pred_mask = np.array(current_pred_mask_img).astype(np.float32)
        iou = compute_iou(current_pred_mask, gt_mask)
        if i > 1 and iou < last_iou and not False:
            iou = last_iou
        last_iou = iou

        img_rgb = np.array(img).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        vis_img = img_bgr.copy()
        input_star_img = img_bgr.copy()

        pred_mask_color = np.zeros_like(vis_img)
        pred_mask_color[current_pred_mask_img > 0] = (0, 0, 255)
        vis_img = cv2.addWeighted(vis_img, 0.7, pred_mask_color, 0.3, 0)

        for j, pt in enumerate(prompt_points, start=1):
            draw_prompt_star(vis_img, pt, is_positive=True, marker_size=20)
            draw_prompt_star(input_star_img, pt, is_positive=True, marker_size=20)


        out_vis = os.path.join(ann_output_dir, f"iter_{i}_{last_iou}.png")
        out_mask = os.path.join(ann_output_dir, f"iter_{i}_mask_{last_iou}.png")
        out_cond = os.path.join(ann_output_dir, f"iter_{i}_cond_overlay_{last_iou}.png")
        out_score = os.path.join(ann_output_dir, f"iter_{i}_score_{last_iou}.png")
        out_input = os.path.join(ann_output_dir, f"iter_{i}_input_points_{last_iou}.png")
        out_colored = os.path.join(ann_output_dir, f"iter_{i}_colored_black_bg_{last_iou}.png")
        out_gt = os.path.join(ann_output_dir, f"iter_{i}_gt.png")
        img.save(os.path.join(ann_output_dir, f"iter_{i}_input_img.png"))
        out_gt_input = os.path.join(ann_output_dir, f"iter_{i}_gt_input.png")

        cv2.imwrite(out_vis, vis_img)
        cv2.imwrite(out_mask, current_pred_mask_img)
        cv2.imwrite(out_input, input_star_img)

        contours, _ = cv2.findContours(
            gt_mask_uint8,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(input_star_img, contours, -1, (0, 255, 0), 2)
        cv2.imwrite(out_gt_input, input_star_img)

        cv2.imwrite(out_gt, gt_mask_uint8)


        cond_overlay_rgb = overlay_safe(img, cond, alpha=0.4)
        cond_overlay_bgr = cv2.cvtColor(cond_overlay_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_cond, cond_overlay_bgr)

        colored_bgr = cv2.cvtColor(colored_output_black_bg, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_colored, colored_bgr)

        score_norm = score_map - score_map.min()
        score_max = score_norm.max()

        if score_max > 0:
            score_norm = score_norm / score_max
        else:
            score_norm = np.zeros_like(score_norm)

        score_vis = (score_norm * 255).astype(np.uint8)
        cv2.imwrite(out_score, score_vis)

    return selected_saved

#############################################
# Save Selected Results Only (Separate Flag)
#############################################
def save_selected_annotation(ann, coco, gaussian_sigma, manual_threshold, epsilon, device,
                             max_points, prompt_iterations, orig_images_dir, selected_dir):
    """
    Processes one annotation and saves the selected results (if IoU > 0.85 at iterations 1,2,or 3)
    without saving all visualization images.
    The saved files are named as: {image_id}_{ann id}_{prompt points}_overlay.png and _mask.png.
    """
    img_info = coco.loadImgs(ann['image_id'])[0]
    feature_path = img_info['file_name'].replace("instance_map", "image")
    if not os.path.exists(feature_path):
        print(f"Feature image not found: {feature_path}")
        return None
    try:
        img = inference(feature_path)
    except Exception as e:
        print(f"Error opening image {feature_path}: {e}")
        return None

    orig_w, orig_h = img.size
    max_size = 1024
    scale = min(1.0, max_size / max(orig_w, orig_h))
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.LANCZOS)

    gt_mask_orig = coco.annToMask(ann)
    gt_mask = cv2.resize(gt_mask_orig, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    img_np = np.array(img).astype(np.float32)
    features_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (3, H, W)
    _, H, W = features_tensor.shape
    features_tensor = features_tensor.to(device)

    features_np = features_tensor.cpu().permute(1, 2, 0).numpy()
    guidance_img = np.clip(features_np, 0, 255).astype(np.uint8)

    prompt_points = []
    current_pred_mask = None
    selected_saved = False

    for i in range(1, max_points + 1):
        new_point = select_prompt_point(gt_mask, current_pred_mask)
        if new_point is None:
            break
        prompt_points.append(new_point)
        current_pred_mask = compute_predicted_mask(
            prompt_points, features_tensor, H, W,
            gaussian_sigma, manual_threshold, epsilon, device, guidance_img
        )
        iou = compute_iou(current_pred_mask, gt_mask)
        if i > 1:
            # Ensure non-decreasing IoU over iterations.
            iou = max(iou, compute_iou(current_pred_mask, gt_mask))
        if (i in {1, 2, 3}) and (iou > 0.85) and (not selected_saved):
            orig_img_path = os.path.join(orig_images_dir, img_info['file_name'])
            if not os.path.exists(orig_img_path):
                print(f"Original image not found: {orig_img_path}")
            else:
                try:
                    orig_img = Image.open(orig_img_path).convert("RGB")
                    if orig_img.size != (new_w, new_h):
                        orig_img = orig_img.resize((new_w, new_h), Image.LANCZOS)
                    orig_img_np = np.array(orig_img)
                    orig_img_bgr = cv2.cvtColor(orig_img_np, cv2.COLOR_RGB2BGR)
                    for pt in prompt_points:
                        cv2.circle(orig_img_bgr, pt, 5, (0, 255, 0), -1)
                    if not os.path.exists(selected_dir):
                        os.makedirs(selected_dir)
                    base_filename = f"{img_info['id']}_{ann['id']}_{i}"
                    selected_img_filename = os.path.join(selected_dir, base_filename + "_overlay.png")
                    mask_filename = os.path.join(selected_dir, base_filename + "_mask.png")
                    cv2.imwrite(selected_img_filename, orig_img_bgr)
                    cv2.imwrite(mask_filename, current_pred_mask)
                    selected_saved = True
                except Exception as e:
                    print(f"Error processing original image for annotation {ann['id']}: {e}")
            break

def evaluate_cached_predictions(cache_dir, thresholds, prompt_iterations):
    files = [
        os.path.join(cache_dir, f)
        for f in os.listdir(cache_dir)
        if f.endswith(".npz")
    ]

    if len(files) == 0:
        print(f"No cached .npz files found in {cache_dir}")
        return

    print(f"Loaded {len(files)} cached predictions from {cache_dir}")
    print(
        "Note: for multi-click caches, corrective click locations were generated "
        "using --mag_thres from the inference run. A threshold sweep re-thresholds "
        "those fixed click trajectories; it does not regenerate clicks."
    )

    for th in thresholds:
        results_overall = {n: [] for n in prompt_iterations}
        results_small = {n: [] for n in prompt_iterations}
        results_medium = {n: [] for n in prompt_iterations}
        results_large = {n: [] for n in prompt_iterations}
        per_instance_ious = []

        for path in tqdm(files, desc=f"Evaluating threshold {th}"):
            data = np.load(path, allow_pickle=True)

            if "score_maps" in data:
                score_maps = data["score_maps"].astype(np.float32)
            else:
                # Backward compatibility with old one-click/final-map caches.
                score_maps = data["score_map"].astype(np.float32)[None, ...]
            gt_mask = data["gt_mask"].astype(np.uint8)
            size_cat = str(data["size_cat"])
            instance_ious = {}
            last_iou = 0.0

            for n in prompt_iterations:
                map_index = min(n - 1, len(score_maps) - 1)
                score_map = score_maps[map_index]
                if score_map.shape[:2] != gt_mask.shape[:2]:
                    score_map = cv2.resize(
                        score_map,
                        (gt_mask.shape[1], gt_mask.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )

                pred_mask = (score_map >= th).astype(np.uint8) * 255
                iou = max(compute_iou(pred_mask, gt_mask), last_iou)
                instance_ious[n] = iou
                last_iou = iou
                results_overall[n].append(iou)

                if size_cat == "small":
                    results_small[n].append(iou)
                elif size_cat == "medium":
                    results_medium[n].append(iou)
                elif size_cat == "large":
                    results_large[n].append(iou)

            per_instance_ious.append(instance_ious)

        def avg(x):
            return float(np.mean(x)) if len(x) > 0 else 0.0

        print(f"\n=== Cached Eval | Threshold {th} ===")
        print("Clicks\tOverall\tSmall\tMedium\tLarge")
        for n in prompt_iterations:
            print(
                f"{n}\t{avg(results_overall[n]):.4f}\t"
                f"{avg(results_small[n]):.4f}\t"
                f"{avg(results_medium[n]):.4f}\t"
                f"{avg(results_large[n]):.4f}"
            )

        max_clicks = max(prompt_iterations)
        for target in (0.85, 0.90):
            reached = [
                next(
                    (n for n in prompt_iterations if ious[n] >= target),
                    max_clicks,
                )
                for ious in per_instance_ious
            ]
            successes = sum(
                ious[max_clicks] >= target for ious in per_instance_ious
            )
            print(
                f"NoC@{int(target * 100)} (capped at {max_clicks}): "
                f"{avg(reached):.4f} | success@{max_clicks}: "
                f"{successes / len(per_instance_ious):.4f}"
            )


############################################
# Main Evaluation Script
#############################################
if __name__ == "__main__":
    def main():
        parser = argparse.ArgumentParser(description="Iterative Prompt Evaluation for mIoU on MSCOCO")
        parser.add_argument(
            "--dataset",
            type=str,
            default="COCO",
            choices=[
                "COCO", "DRAM", "EHOS", "CS", "PIDRAY", "ISHAPE",
                "VOC2012", "LVIS", "HRSOD", "WASTE",
            ],
            help="Dataset path convention to use.",
        )
        parser.add_argument(
            "--dataset_root",
            type=str,
            default=None,
            help=(
                "Dataset root used to resolve relative image paths. For DRAM, "
                "this directory contains ann.json, test/, and labels/."
            ),
        )
        parser.add_argument("--annotations", type=str, default=None,
                            help="Path to MSCOCO val annotations JSON file")
        parser.add_argument(
            "--annotations_member",
            type=str,
            default=None,
            help=(
                "JSON member inside --annotations when it is a ZIP archive, "
                "e.g. annotations/instances_val2017.json. Auto-detected when possible."
            ),
        )
        parser.add_argument(
            "--images_zip",
            type=str,
            default=None,
            help=(
                "Read images directly from a COCO ZIP archive such as "
                "data/coco/val2017.zip, without extracting it."
            ),
        )
        parser.add_argument("--orig_images_dir", type=str, default=None,
                            help="Directory containing original images")
        parser.add_argument("--selected_dir", type=str, default="outputs/selected",
                            help="Directory to save selected masks and overlay images when IoU > 0.85")
        parser.add_argument("--max_points", type=int, default=4,
                            help="Maximum number of prompt points to simulate")
        parser.add_argument(
            "--num_workers",
            type=int,
            default=1,
            help=(
                "Number of spawned evaluation workers. Use 0 for serial evaluation "
                "in the main process; this is recommended for one-GPU debugging "
                "and avoids silent worker respawn after OOM."
            ),
        )
        parser.add_argument(
            "--report_speed",
            action="store_true",
            help=(
                "Measure synchronized wall-clock latency and peak CUDA memory. "
                "Use --num_workers 1 for reviewer-facing latency numbers."
            ),
        )
        parser.add_argument(
            "--speed_output_json",
            type=str,
            default=None,
            help="Optional path for the aggregated speed report JSON.",
        )
        parser.add_argument(
            "--speed_max_annotations",
            type=int,
            default=None,
            help="Optional annotation limit for a speed benchmark.",
        )
        parser.add_argument(
            "--eval_max_annotations",
            type=int,
            default=None,
            help=(
                "Optional quantitative annotation limit for debugging only. "
                "Omit this flag for submission metrics."
            ),
        )
        parser.add_argument(
            "--speed_warmup_annotations",
            type=int,
            default=5,
            help="Number of initial annotations to run but exclude from speed statistics.",
        )
        parser.add_argument(
            "--first_click_jitter_std_px",
            type=float,
            default=0.0,
            help=(
                "Gaussian spatial variation for click 1 only, in pixels. "
                "The sampled click is always constrained to the GT object; "
                "0 keeps the standard deterministic center click."
            ),
        )
        parser.add_argument(
            "--first_click_jitter_seed",
            type=int,
            default=0,
            help=(
                "Seed for first-click jitter. Annotation-local deterministic "
                "seeding gives all evaluated methods identical first clicks."
            ),
        )
        parser.add_argument("--visualize", action="store_true", help="Enable visualization mode (save images to disk)")
        parser.add_argument(
            "--visualize_only",
            action="store_true",
            help="Render dataset annotations and exit without quantitative evaluation.",
        )
        parser.add_argument(
            "--visualize_max_annotations",
            type=int,
            default=None,
            help=(
                "Maximum number of dataset annotations rendered by --visualize. "
                "Quantitative evaluation still uses the full selected set."
            ),
        )
        parser.add_argument("--save_selected", action="store_true", help="Save selected images (if IoU > 0.85) without full visualization")
        parser.add_argument("--output_dir", type=str, default="outputs/visualizations", help="Directory to save visualization images")
        parser.add_argument(
            "--conditioning_mode",
            type=str,
            default="ControlNet",
            choices=["Prompt", "ControlNet"],
            help="Conditioning backend: unconditioned gen2seg features or Prompt2Seg ControlNet.",
        )
        parser.add_argument(
            "--controlnet_path",
            type=str,
            default=None,
            help=(
                "Optional ControlNet component directory to evaluate. If omitted, "
                "<checkpoint_root>/controlnet is used."
            ),
        )
        parser.add_argument("--mag_thres", type=float, default=0,
                    help="Threshold applied to cached/inferred score map")
        parser.add_argument(
            "--processing_resolution",
            type=int,
            default=768,
            help=(
                "Longest-side processing resolution for Gen2Seg inference. "
                "Use 784 to reproduce training-time DRAM validation."
            ),
        )
        parser.add_argument(
            "--gen2seg_eval_dtype",
            choices=["float32", "bf16", "fp16"],
            default="float32",
            help=(
                "Model dtype for Gen2Seg inference. Use bf16 to reproduce a "
                "training run launched with --mixed_precision bf16."
            ),
        )
        parser.add_argument("--positive_sigma_small", type=float, default=8.0)
        parser.add_argument("--positive_sigma_large", type=float, default=16.0)

        parser.add_argument("--save_pred_cache", action="store_true",
                            help="Save raw score maps + GT masks to disk during inference")
        parser.add_argument(
            "--resume_pred_cache",
            action="store_true",
            help=(
                "With --save_pred_cache, skip annotations that already have a "
                "valid cache file and replace incomplete/corrupt files."
            ),
        )
        parser.add_argument(
            "--flush_pred_cache",
            action="store_true",
            help=(
                "fsync each cache file and advise Linux to evict it from the "
                "page cache. Slower, but helps prevent Slurm cgroup host-memory OOM."
            ),
        )

        parser.add_argument("--pred_cache_dir", type=str,
                            default="outputs/pred_cache",
                            help="Directory for cached raw predictions")

        parser.add_argument("--eval_from_cache", action="store_true",
                            help="Evaluate thresholds from cached predictions without running inference")

        parser.add_argument("--thresholds", type=str, default="50,75,100,150",
                            help="Comma-separated threshold values, e.g. '20,30,40,50,60'")


        parser.add_argument(
            "--allow_eval_skips",
            action="store_true",
            help=(
                "Allow failed/empty annotations to be omitted from metrics. "
                "Evaluation is strict by default."
            ),
        )


        parser.add_argument(
            "--visualize_images_dir",
            type=str,
            default=None,
            help=(
                "A single image or a directory containing images. "
                "No annotations/labels required."
            ),
        )

        parser.add_argument(
            "--visualize_non_recursive",
            action="store_true",
            help="Do not recursively scan --visualize_images_dir.",
        )

        parser.add_argument(
            "--visualize_max_images",
            type=int,
            default=None,
            help="Optional maximum number of images to visualize.",
        )

        parser.add_argument(
            "--random_click_seed",
            type=int,
            default=18,
            help="Seed for random click sampling in image-only visualization.",
        )
        parser.add_argument(
            "--first_click_xy",
            type=float,
            nargs=2,
            metavar=("X", "Y"),
            default=None,
            help=(
                "Exact positive click (x y) in original-image pixels for "
                "image-only ControlNet visualization. Use with --max_points 1."
            ),
        )

        # -------------------------------------------------
        # -------------------------------------------------


        parser.add_argument(
            "--augmentation",
            type=str,
            default="original",
            choices=[
                "original",
                "solarize",
                "contrast_2",
                "contrast_0_5",
                "grayscale",
                "hue_pos_0_3",
                "hue_neg_0_3",
            ],
            help="Image augmentation applied before Gen2Seg inference.",
        )

        # -------------------------------------------------
        # -------------------------------------------------


        parser.add_argument(
            "--checkpoint_root", default="checkpoints",
            help="Parent directory containing controlnet/.",
        )
        parser.add_argument(
            "--run_name", default="prompt2seg",
            help="Run label used to separate prediction caches.",
        )
        args = parser.parse_args()

        if args.visualize_only and not args.visualize:
            raise ValueError("--visualize_only requires --visualize")


        if args.processing_resolution <= 0 or args.processing_resolution % 8 != 0:
            raise ValueError("--processing_resolution must be a positive multiple of 8")
        if min(
            args.positive_sigma_small,
            args.positive_sigma_large,
        ) <= 0:
            raise ValueError("All prompt sigma values must be positive")

        global g_args, pipe, mag_thres, dataset
        g_args = args
        dataset = args.dataset


        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        args.pred_cache_dir = os.path.join(args.pred_cache_dir, args.run_name, f"{dataset}_fixedval")

        args.annotations = annotation_path(dataset, args.annotations, args.dataset_root)
        args.orig_images_dir = image_directory(dataset, args.orig_images_dir, args.dataset_root)

        gaussian_sigma = 0.01
        manual_threshold = 3
        epsilon = 1e-6
        prompt_iterations = list(range(1, args.max_points + 1))

        print(f"Dataset: {dataset}")
        print(f"Augmentation: {args.augmentation}")
        print(f"Max points: {args.max_points}")
        print(f"Prompt iterations: {prompt_iterations}")
        print(
            "First-click jitter: "
            f"std={args.first_click_jitter_std_px}px, "
            f"seed={args.first_click_jitter_seed}"
        )

        # -------------------------------------------------
        # This is separate from the COCO-style instance IoU eval.
        # -------------------------------------------------
        mag_thres = args.mag_thres


        # -------------------------------------------------
        # Image-only visualization path.
        # No COCO, no annotations, no labels, no IoU.
        # -------------------------------------------------
        if args.visualize and args.visualize_images_dir is not None:
            print("Image-only visualization mode enabled.")

            image_paths = list_images_in_dir(
                root_dir=args.visualize_images_dir,
                recursive=not args.visualize_non_recursive,
            )
            if args.visualize_max_images is not None and args.visualize_max_images > 0:
                image_paths = image_paths[:args.visualize_max_images]

            os.makedirs(args.output_dir, exist_ok=True)

            if pipe is None:
                pipe = load_gen2seg_pipe_for_mode(args, device)
            visualize_image_directory_controlnet(
                images_dir=args.visualize_images_dir,
                output_dir=args.output_dir,
                device=device,
                max_points=args.max_points,
                recursive=not args.visualize_non_recursive,
                max_images=args.visualize_max_images,
                random_seed=args.random_click_seed,
                gaussian_sigma=gaussian_sigma,
                manual_threshold=manual_threshold,
                epsilon=epsilon,
                manual_points=(
                    [tuple(args.first_click_xy)]
                    if args.first_click_xy is not None else None
                ),
            )
            return


        coco = load_coco_api(args.annotations, args.annotations_member)
        ann_ids = coco.getAnnIds()

        anns = coco.loadAnns(ann_ids)
        if args.eval_max_annotations is not None:
            if args.eval_max_annotations <= 0:
                raise ValueError("--eval_max_annotations must be positive")
            anns = anns[:args.eval_max_annotations]
        if args.report_speed and args.speed_max_annotations is not None:
            anns = anns[:max(0, args.speed_max_annotations)]

        # If visualization mode is enabled, run the full visualization.
        if args.visualize:
            print("Visualization mode enabled. Processing all valid annotations...")

            os.makedirs(args.output_dir, exist_ok=True)
            os.makedirs(args.selected_dir, exist_ok=True)

            visualization_anns = anns
            if (
                args.visualize_max_annotations is not None
                and args.visualize_max_annotations >= 0
            ):
                visualization_anns = anns[:args.visualize_max_annotations]
                print(
                    f"Rendering {len(visualization_anns)} of {len(anns)} annotations.",
                    flush=True,
                )

            if pipe is None:
                pipe = load_gen2seg_pipe_for_mode(args, device)

            for ann in tqdm(visualization_anns, desc="Visualizing ControlNet Annotations"):
                if coco.annToMask(ann).sum() > 0:
                    visualize_annotation_controlnet(
                        ann,
                        coco,
                        gaussian_sigma,
                        manual_threshold,
                        epsilon,
                        device,
                        args.max_points,
                        prompt_iterations,
                        args.output_dir,
                        args.orig_images_dir,
                        args.selected_dir,
                    )
            if args.visualize_only:
                print(f"Qualitative outputs saved to: {args.output_dir}")
                return
            # Continue to evaluation if needed.

        # If save_selected flag is enabled (without full visualization), process annotations serially.
        if args.save_selected and not args.visualize:
            print("Save-selected mode enabled. Processing annotations for selected outputs...")
            if not os.path.exists(args.selected_dir):
                os.makedirs(args.selected_dir)
            for ann in tqdm(anns, desc="Saving Selected Annotations"):
                if coco.annToMask(ann).sum() > 0:
                    save_selected_annotation(ann, coco,  gaussian_sigma,
                                             manual_threshold, epsilon, device, args.max_points,
                                             prompt_iterations, args.orig_images_dir, args.selected_dir)
            return

        thresholds = [float(x) for x in args.thresholds.split(",")]

        if args.eval_from_cache:
            evaluate_cached_predictions(
                cache_dir=args.pred_cache_dir,
                thresholds=thresholds,
                prompt_iterations=prompt_iterations,
            )
            return

        # Evaluation Mode: Process all annotations in parallel.
        if not args.visualize and not args.save_selected:
            if args.num_workers < 0:
                raise ValueError("--num_workers must be >= 0")

            worker_init_args = (
                args.annotations,
                gaussian_sigma,
                manual_threshold,
                epsilon,
                device,
                args.max_points,
                prompt_iterations,
                args,
            )

            if args.conditioning_mode == "Prompt":
                # Released Gen2Seg: infer an unconditioned feature image once,
                # then perform the original click-based feature matching.
                worker_fn = process_annotation
            else:
                worker_fn = process_annotation_with_controlnet

            pool = None
            if args.num_workers == 0:
                print(
                    "Serial evaluation enabled (--num_workers 0); "
                    "loading one model in the main process.",
                    flush=True,
                )
                worker_init(*worker_init_args)
                result_iterator = map(worker_fn, anns)
            else:
                ctx = mp.get_context("spawn")
                pool = ctx.Pool(
                    processes=args.num_workers,
                    initializer=worker_init,
                    initargs=worker_init_args,
                )
                result_iterator = pool.imap(worker_fn, anns)

            results = []
            speed_records = []
            for res in tqdm(result_iterator, total=len(anns)):
                if res is None:
                    continue
                if args.report_speed and len(res) == 3:
                    instance_ious, size_cat, speed = res
                    results.append((instance_ious, size_cat))
                    speed_records.append(speed)
                else:
                    results.append(res)
            if pool is not None:
                pool.close()
                pool.join()

            skipped_count = len(anns) - len(results)
            print(
                f"Evaluation coverage: successful={len(results)}, "
                f"requested={len(anns)}, skipped={skipped_count}",
                flush=True,
            )
            if not results:
                raise RuntimeError("Evaluation produced no valid results.")


            results_overall = {n: [] for n in prompt_iterations}
            results_small   = {n: [] for n in prompt_iterations}
            results_medium  = {n: [] for n in prompt_iterations}
            results_large   = {n: [] for n in prompt_iterations}

            for instance_ious, size_cat in results:
                for n in prompt_iterations:
                    results_overall[n].append(instance_ious[n])
                    if size_cat == "small":
                        results_small[n].append(instance_ious[n])
                    elif size_cat == "medium":
                        results_medium[n].append(instance_ious[n])
                    elif size_cat == "large":
                        results_large[n].append(instance_ious[n])

            def average(results_dict):
                return {n: np.mean(results_dict[n]) if len(results_dict[n]) > 0 else 0.0 for n in results_dict}
            avg_overall  = average(results_overall)
            avg_small    = average(results_small)
            avg_medium   = average(results_medium)
            avg_large    = average(results_large)

            print(f"=== mIoU Results on {dataset} ===")
            print("Prompt Points\tOverall\t\tSmall\t\tMedium\t\tLarge")
            for n in prompt_iterations:
                print(f"{n}\t\t{avg_overall[n]:.4f}\t\t{avg_small[n]:.4f}\t\t{avg_medium[n]:.4f}\t\t{avg_large[n]:.4f}")

            overall_avg = np.mean(list(avg_overall.values()))
            small_avg   = np.mean(list(avg_small.values()))
            medium_avg  = np.mean(list(avg_medium.values()))
            large_avg   = np.mean(list(avg_large.values()))
            print("\n=== Averaged mIoU Across Prompt Points ===")
            print(f"Overall: {overall_avg:.4f}")
            print(f"Small: {small_avg:.4f}")
            print(f"Medium: {medium_avg:.4f}")
            print(f"Large: {large_avg:.4f}")

            print("\n=== Standard Multi-click Metrics ===")
            if args.first_click_jitter_std_px > 0:
                print(
                    "Protocol: click 1 is sampled around the GT distance-transform "
                    f"center (Gaussian std={args.first_click_jitter_std_px}px), "
                    "constrained to GT; later clicks target the largest remaining "
                    "false-negative region."
                )
            else:
                print(
                    "Protocol: click 1 is the distance-transform center of GT; "
                    "later clicks target the largest remaining false-negative region."
                )
            max_clicks = max(prompt_iterations)
            for target in (0.85, 0.90):
                clicks_to_target = []
                successes = 0
                for instance_ious, _ in results:
                    reached_at = next(
                        (
                            n
                            for n in prompt_iterations
                            if instance_ious[n] >= target
                        ),
                        None,
                    )
                    if reached_at is None:
                        # Standard capped NoC: failures consume the click budget.
                        clicks_to_target.append(max_clicks)
                    else:
                        clicks_to_target.append(reached_at)
                        successes += 1

                suffix = int(round(target * 100))
                noc = (
                    float(np.mean(clicks_to_target))
                    if clicks_to_target else 0.0
                )
                success_rate = (
                    successes / len(clicks_to_target)
                    if clicks_to_target else 0.0
                )
                print(
                    f"NoC@{suffix} (capped at {max_clicks}): {noc:.4f} | "
                    f"success@{max_clicks}: {success_rate:.4f} "
                    f"({successes}/{len(clicks_to_target)})"
                )

            if args.report_speed and speed_records:
                requested_warmup = max(0, int(args.speed_warmup_annotations))
                warmup = min(requested_warmup, max(0, len(speed_records) - 1))
                measured_records = speed_records[warmup:]
                end_to_end = np.asarray(
                    [r["end_to_end_s"] for r in measured_records], dtype=np.float64
                )
                model_inference = np.asarray(
                    [r["model_inference_s"] for r in measured_records], dtype=np.float64
                )
                prompt_latency = np.asarray(
                    [t for r in measured_records for t in r["prompt_s"]],
                    dtype=np.float64,
                )
                image_encoder = np.asarray(
                    [r.get("image_encoder_s", 0.0) for r in measured_records],
                    dtype=np.float64,
                )
                first_click_total = np.asarray(
                    [
                        r.get("image_encoder_s", 0.0)
                        + (r["prompt_s"][0] if r["prompt_s"] else 0.0)
                        for r in measured_records
                    ],
                    dtype=np.float64,
                )
                total_prompts = int(sum(r["num_prompts"] for r in measured_records))
                gpu_name = None
                if torch.cuda.is_available():
                    gpu_name = torch.cuda.get_device_name(device)
                report = {
                    "method": measured_records[0]["method"],
                    "device": str(device),
                    "gpu_name": gpu_name,
                    "torch_version": torch.__version__,
                    "num_workers": int(args.num_workers),
                    "warmup_annotations_excluded": warmup,
                    "num_annotations": len(measured_records),
                    "num_prompts": total_prompts,
                    "first_click_jitter_std_px": float(
                        args.first_click_jitter_std_px
                    ),
                    "first_click_jitter_seed": int(args.first_click_jitter_seed),
                    "note": (
                        "Wall times include the code path as implemented; no inference "
                        "optimization or caching was added. CUDA timings are synchronized."
                    ),
                    "end_to_end_ms": {
                        "mean": float(end_to_end.mean() * 1000),
                        "median": float(np.median(end_to_end) * 1000),
                        "p90": float(np.percentile(end_to_end, 90) * 1000),
                        "p95": float(np.percentile(end_to_end, 95) * 1000),
                    },
                    "model_inference_per_annotation_ms": {
                        "mean": float(model_inference.mean() * 1000),
                        "median": float(np.median(model_inference) * 1000),
                    },
                    "latency_per_prompt_ms": {
                        "mean": float(prompt_latency.mean() * 1000),
                        "median": float(np.median(prompt_latency) * 1000),
                        "p90": float(np.percentile(prompt_latency, 90) * 1000),
                        "p95": float(np.percentile(prompt_latency, 95) * 1000),
                    },
                    "prompts_per_second": (
                        float(total_prompts / prompt_latency.sum())
                        if prompt_latency.sum() > 0 else 0.0
                    ),
                    "peak_cuda_memory_mib": float(
                        max(r["peak_cuda_memory_bytes"] for r in measured_records)
                        / (1024 ** 2)
                    ),
                    "flops": None,
                    "flops_note": (
                        "Not reported by this script: reliable FLOP counting for the "
                        "custom diffusion/ControlNet pipeline requires a model-specific "
                        "operator profiler. Wall time and memory are measured directly."
                    ),
                }
                print("\n=== Speed / Inference Cost ===")
                print(json.dumps(report, indent=2))
                if args.speed_output_json:
                    output_parent = os.path.dirname(
                        os.path.abspath(args.speed_output_json)
                    )
                    os.makedirs(output_parent, exist_ok=True)
                    with open(args.speed_output_json, "w") as f:
                        json.dump(report, f, indent=2)
                    print(f"Saved speed report to: {args.speed_output_json}")


    main()
