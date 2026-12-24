# gen2seg official inference pipeline code for Stable Diffusion model
# 
# This code was adapted from Marigold and Diffusion E2E Finetuning. 
# 
# Please see our project website at https://reachomk.github.io/gen2seg
#
# Additionally, if you use our code please cite our paper, along with the two works above. 

from collections import namedtuple
import colorsys
import glob
import io
import json
import math
import os
import random
import re
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from tqdm import tqdm
import webp


class MixedDataLoader:
    def __init__(self, loader1, loader2, split1=9, split2=1):
        self.loader1 = loader1
        self.loader2 = loader2
        self.split1 = split1
        self.split2 = split2
        self.frac1, self.frac2 = self.get_split_fractions()
        self.randchoice1=None

    def __iter__(self):
        self.loader_iter1 = iter(self.loader1)
        self.loader_iter2 = iter(self.loader2)
        self.randchoice1 = self.create_split()
        self.indx = 0
        return self
    
    def get_split_fractions(self):
        size1 = len(self.loader1)
        size2 = len(self.loader2)
        effective_fraction1 = min((size2/size1) * (self.split1/self.split2), 1) 
        effective_fraction2 = min((size1/size2) * (self.split2/self.split1), 1) 
        return effective_fraction1, effective_fraction2

    def create_split(self):
        randchoice1 = [True]*int(len(self.loader1)*self.frac1) + [False]*int(len(self.loader2)*self.frac2)
        np.random.shuffle(randchoice1)
        return randchoice1

    def __next__(self):
        if self.indx == len(self.randchoice1):
            raise StopIteration
        if self.randchoice1[self.indx]:
            self.indx += 1
            return next(self.loader_iter1)
        else:
            self.indx += 1
            return next(self.loader_iter2)
        
    def __len__(self):
        return int(len(self.loader1)*self.frac1) + int(len(self.loader2)*self.frac2)
    

#################
# Transforms 
#################


def extract_rgb_instance_masks(
    inst_tensor_3hw,          # [3,H,W], uint8 or float
    bg_color=(0, 0, 0),
    max_instances=None,
):
    """
    Returns:
        List[Tensor] where each element is an RGB mask [3,H,W]
        containing exactly ONE instance (others = 0)
    """

    # ensure uint8 in [0,255]
    if inst_tensor_3hw.dtype != torch.uint8:
        inst = inst_tensor_3hw.round().clamp(0, 255).to(torch.uint8)
    else:
        inst = inst_tensor_3hw

    # [H,W,3]
    inst_hwc = inst.permute(1, 2, 0).contiguous()

    # flatten to [N,3] and get unique colors
    flat = inst_hwc.view(-1, 3)
    uniq_colors = torch.unique(flat, dim=0)

    bg = torch.tensor(bg_color, device=inst.device, dtype=inst.dtype)

    binary_masks = []
    for c in uniq_colors:
        if torch.equal(c, bg):
            continue

        # boolean mask for this instance
        mask = (inst_hwc == c.view(1, 1, 3)).all(dim=-1)  # [ H,W]

        if not mask.any():
            continue

        # create RGB mask [3,H,W]
        binary_masks.append(mask)

    if max_instances is not None and len(binary_masks) > max_instances:
        binary_masks = random.sample(binary_masks, max_instances)

    return binary_masks


def _centroid_from_mask(m: torch.Tensor):
    # m: [H,W] bool
    ys, xs = torch.where(m)
    if ys.numel() == 0:
        return None
    return torch.stack([xs.float().mean(), ys.float().mean()])  # (cx, cy)

def choose_spread_instances(candidates, k, min_dist_px=0.0):
    """
    candidates: list of (color, mask_bool[H,W])
    returns: chosen list of (color, mask)
    """
    # precompute centroids
    centroids = []
    valid = []
    for (c, m) in candidates:
        ctr = _centroid_from_mask(m)
        if ctr is not None:
            centroids.append(ctr)
            valid.append((c, m))
    if len(valid) == 0:
        return []

    C = torch.stack(centroids, dim=0)  # [N,2]
    N = C.shape[0]
    k = min(k, N)

    # start from a random one (or largest area if you want stability)
    chosen_idx = [random.randrange(N)]
    d = torch.cdist(C, C[chosen_idx]).squeeze(1)  # [N]

    while len(chosen_idx) < k:
        # candidate must be far enough from chosen
        ok = torch.ones(N, dtype=torch.bool, device=C.device)
        ok[chosen_idx] = False
        if min_dist_px > 0:
            ok &= (d >= min_dist_px)

        if ok.any():
            nxt = torch.argmax(d.masked_fill(~ok, -1e9)).item()
        else:
            # if constraint too strict, relax: pick farthest among remaining
            ok = torch.ones(N, dtype=torch.bool, device=C.device)
            ok[chosen_idx] = False
            nxt = torch.argmax(d.masked_fill(~ok, -1e9)).item()

        chosen_idx.append(nxt)
        d = torch.minimum(d, torch.cdist(C, C[[nxt]]).squeeze(1))

    return [valid[i] for i in chosen_idx]
    
def keep_random_instances_chw(instance_chw, max_k=4, bg_color=(0,0,0), min_area=0):
    """
    instance_chw: torch.Tensor [3,H,W], dtype uint8 preferred (0..255).
    Returns:
      gt_chw: [3,H,W] uint8, only <=max_k instances kept, rest set to bg
      cond_masks: [K,H,W] float masks for selected positive instances.
      distractor_masks: [1,H,W] float mask for one labeled, non-selected
                        instance. Empty sets use one all-zero mask.
    """
    # ensure uint8 in [0,255]
    if instance_chw.dtype != torch.uint8:
        inst = instance_chw.round().clamp(0, 255).to(torch.uint8)
    else:
        inst = instance_chw

    H, W = inst.shape[1], inst.shape[2]
    inst_hwc = inst.permute(1, 2, 0).contiguous()   # [H,W,3]
    flat = inst_hwc.view(-1, 3)

    uniq = torch.unique(flat, dim=0)                # [N,3]
    bg = torch.tensor(bg_color, device=inst.device, dtype=torch.uint8)

    # build candidate list with area filter
    candidates = []
    areas = []
    for c in uniq:
        if torch.equal(c, bg):
            continue
        m = (inst_hwc == c.view(1,1,3)).all(dim=-1)  # [H,W] bool
        area = int(m.sum().item())
        if area >= min_area:
            candidates.append((c, m))
            areas.append(area)

    if len(candidates) == 0:
        gt = torch.zeros_like(inst)  # no (valid) instances
        cond_masks = torch.zeros((1, H, W), device=inst.device, dtype=torch.float32)
        return gt, cond_masks, cond_masks.clone()

    k_max = min(max_k, len(candidates))
    k = random.randint(1, k_max)
    chosen = choose_spread_instances(candidates, k, min_dist_px=0.25 * min(H, W))
    
    # sample indices by area, WITHOUT replacement
    #w = torch.tensor(areas, device=inst.device, dtype=torch.float32)
    #probs = w / (w.sum() + 1e-12)
    
    #chosen_idx = torch.multinomial(probs, num_samples=k, replacement=False).tolist()
    #chosen = [candidates[i] for i in chosen_idx]
    #########################

    gt_hwc = torch.zeros_like(inst_hwc)
    cond_list = []
    for c, m in chosen:
        gt_hwc[m] = c
        cond_list.append(m.float())

    selected_union = torch.stack(cond_list, dim=0).bool().any(dim=0)
    distractor_candidates = [
        m.float() for _, m in candidates if not (m & selected_union).any()
    ]

    gt_chw = gt_hwc.permute(2, 0, 1).contiguous()   # [3,H,W]
    cond_masks = torch.stack(cond_list, dim=0)      # [K,H,W]
    if distractor_candidates:
        # One coherent non-target object per example. Sampling rather than
        # unioning distractors gives channel 2 an unambiguous click target.
        distractor_masks = random.choice(distractor_candidates).unsqueeze(0)
    else:
        distractor_masks = torch.zeros(
            (1, H, W), device=inst.device, dtype=torch.float32
        )
    return gt_chw, cond_masks, distractor_masks


def filter_small_masks(masks, min_pixels=300):
    return [m for m in masks if m.sum() >= min_pixels]

def sample_by_area(masks):
    areas = torch.tensor([m.sum() for m in masks], dtype=torch.float32)
    probs = areas / areas.sum()
    idx = torch.multinomial(probs, 1).item()
    return masks[idx]
        
# Hyperism
class SynchronizedTransform_Hyper:
    def __init__(self, H, W, crop=None):
        self.resize          = transforms.Resize((H,W))
        self.resize_nn    = transforms.Resize((H,W), interpolation=Image.NEAREST)
        self.horizontal_flip = transforms.RandomHorizontalFlip(p=1.0)
        self.to_tensor       = transforms.ToTensor()
        self.crop = crop
    def random_crop_torch(self, image, instance_mask, crop_size, max_attempts=1000):
        """
        Applies the same random crop to the image and its masks using PyTorch.
        Ensures that none of the cropped images are entirely black.

        Parameters:
        - image: PIL.Image or torch.Tensor, the original image.
        - instance_mask: PIL.Image or torch.Tensor, the instance segmentation mask.
        - crop_size: tuple (height, width), the size of the crop.
        - max_attempts: int, maximum number of crop attempts to find a valid crop.

        Returns:
        - Tuple of cropped (image, instance_mask).

        Raises:
        - ValueError: If a valid crop is not found within the maximum number of attempts.
        """
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        elif len(crop_size) != 2:
            raise ValueError("crop_size should be int or a tuple of (height, width)")

        # Get dimensions
        if isinstance(image, torch.Tensor):
            _, height, width = image.shape
        elif isinstance(image, Image.Image):
            width, height = image.size
        else:
            raise TypeError("Unsupported image type. Must be PIL.Image or torch.Tensor.")

        crop_height, crop_width = crop_size

        if width < crop_width or height < crop_height:
            raise ValueError("Crop size should be smaller than the image size.")

        def is_all_black(img):
            """
            Checks if the given image or tensor is entirely black.

            Parameters:
            - img: PIL.Image or torch.Tensor

            Returns:
            - bool: True if all pixels are zero, False otherwise.
            """
            if isinstance(img, torch.Tensor):
                return torch.all(img == 0).item()
            elif isinstance(img, Image.Image):
                img_tensor = TF.to_tensor(img)
                return torch.all(img_tensor == 0).item()
            else:
                raise TypeError("Unsupported image type for checking blackness.")

        attempt = 0
        for attempt in range(max_attempts):
            attempt += 1

            # Randomly select top-left corner
            if isinstance(image, torch.Tensor):
                left = random.randint(0, width - crop_width)
                top = random.randint(0, height - crop_height)
            else:  # PIL.Image
                left = random.randint(0, width - crop_width)
                top = random.randint(0, height - crop_height)

            # Apply crop to all images
            if isinstance(image, torch.Tensor):
                cropped_image = TF.crop(image, top, left, crop_height, crop_width)
                cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)
            else:  # PIL.Image
                cropped_image = TF.crop(image, top, left, crop_height, crop_width)
                cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)

            # Check if any of the cropped images are all black
            if not (is_all_black(cropped_image) or is_all_black(cropped_instance)):
                return cropped_image, cropped_instance
    # If a valid crop wasn't found after max_attempts
        # Randomly select top-left corner
        if isinstance(image, torch.Tensor):
            left = random.randint(0, width - crop_width)
            top = random.randint(0, height - crop_height)
        else:  # PIL.Image
            left = random.randint(0, width - crop_width)
            top = random.randint(0, height - crop_height)

        # Apply crop to all images
        if isinstance(image, torch.Tensor):
            cropped_image = TF.crop(image, top, left, crop_height, crop_width)
            cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)
        else:  # PIL.Image
            cropped_image = TF.crop(image, top, left, crop_height, crop_width)
            cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)
        return cropped_image, cropped_instance


    def __call__(self, rgb_image, inst_image):
        # h-flip
        if random.random() > 0.5:
            rgb_image = self.horizontal_flip(rgb_image)
            inst_image = self.horizontal_flip(inst_image)
        rgb_image   = self.resize(rgb_image)
        inst_image = self.resize_nn(inst_image)
        if self.crop != None:
            rgb_image, inst_image = self.random_crop_torch(rgb_image, inst_image, self.crop)

        # to tensor
        rgb_tensor = self.to_tensor(rgb_image)*2.0-1.0
        inst_tensor = self.to_tensor(inst_image)*255
        return rgb_tensor, inst_tensor


# Virtual KITTI 2
class SynchronizedTransform_VKITTI:
    def __init__(self):
        self.to_tensor = transforms.ToTensor()
        self.horizontal_flip = transforms.RandomHorizontalFlip(p=1.0)

    # KITTI benchmark crop from Marigold:
    # https://github.com/prs-eth/Marigold/blob/62413d56099d36573b2de1eb8c429839734b7782/src/dataset/kitti_dataset.py#L75
    @staticmethod
    def kitti_benchmark_crop(input_img):
        KB_CROP_HEIGHT = 352
        KB_CROP_WIDTH = 1216
        height, width = input_img.shape[-2:]
        top_margin = int(height - KB_CROP_HEIGHT)
        left_margin = int((width - KB_CROP_WIDTH) / 2)
        if 2 == len(input_img.shape):
            out = input_img[
                top_margin : top_margin + KB_CROP_HEIGHT,
                left_margin : left_margin + KB_CROP_WIDTH,
            ]
        elif 3 == len(input_img.shape):
            out = input_img[
                :,
                top_margin : top_margin + KB_CROP_HEIGHT,
                left_margin : left_margin + KB_CROP_WIDTH,
            ]
        return out

    def random_crop_torch(self, image, instance_mask, crop_size, max_attempts=1000):
        """
        Applies the same random crop to the image and its masks using PyTorch.
        Ensures that none of the cropped images are entirely black.

        Parameters:
        - image: PIL.Image or torch.Tensor, the original image.
        - instance_mask: PIL.Image or torch.Tensor, the instance segmentation mask.
        - crop_size: tuple (height, width), the size of the crop.
        - max_attempts: int, maximum number of crop attempts to find a valid crop.

        Returns:
        - Tuple of cropped (image, instance_mask).

        Raises:
        - ValueError: If a valid crop is not found within the maximum number of attempts.
        """
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        elif len(crop_size) != 2:
            raise ValueError("crop_size should be int or a tuple of (height, width)")

        # Get dimensions
        if isinstance(image, torch.Tensor):
            _, height, width = image.shape
        elif isinstance(image, Image.Image):
            width, height = image.size
        else:
            raise TypeError("Unsupported image type. Must be PIL.Image or torch.Tensor.")

        crop_height, crop_width = crop_size

        # If the image is smaller than the crop size, resize it so that the smallest side is at least as big as the crop size.
        if width < crop_width or height < crop_height:
            scale_factor = max(crop_width / width, crop_height / height)
            new_width = int(math.ceil(width * scale_factor))
            new_height = int(math.ceil(height * scale_factor))
            if isinstance(image, torch.Tensor):
                image = TF.resize(image, [new_height, new_width], interpolation=TF.InterpolationMode.BILINEAR)
                instance_mask = TF.resize(instance_mask, [new_height, new_width], interpolation=TF.InterpolationMode.NEAREST)
            else:  # PIL.Image
                image = TF.resize(image, (new_height, new_width), interpolation=Image.BILINEAR)
                instance_mask = TF.resize(instance_mask, (new_height, new_width), interpolation=Image.NEAREST)
            width, height = new_width, new_height

        def is_all_black(img):
            """
            Checks if the given image or tensor is entirely black.

            Parameters:
            - img: PIL.Image or torch.Tensor

            Returns:
            - bool: True if all pixels are zero, False otherwise.
            """
            if isinstance(img, torch.Tensor):
                return torch.all(img == 0).item()
            elif isinstance(img, Image.Image):
                img_tensor = TF.to_tensor(img)
                return torch.all(img_tensor == 0).item()
            else:
                raise TypeError("Unsupported image type for checking blackness.")

        # Try to find a valid crop that is not completely black
        for attempt in range(max_attempts):
            # Randomly select top-left corner
            left = random.randint(0, width - crop_width)
            top = random.randint(0, height - crop_height)

            # Apply crop to all images
            if isinstance(image, torch.Tensor):
                cropped_image = TF.crop(image, top, left, crop_height, crop_width)
                cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)
            else:  # PIL.Image
                cropped_image = TF.crop(image, top, left, crop_height, crop_width)
                cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)

            # Check if any of the cropped images are all black
            if not (is_all_black(cropped_image) or is_all_black(cropped_instance)):
                return cropped_image, cropped_instance

        # If a valid crop wasn't found after max_attempts, perform one final crop
        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)
        if isinstance(image, torch.Tensor):
            cropped_image = TF.crop(image, top, left, crop_height, crop_width)
            cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)
        else:
            cropped_image = TF.crop(image, top, left, crop_height, crop_width)
            cropped_instance = TF.crop(instance_mask, top, left, crop_height, crop_width)
        return cropped_image, cropped_instance

    def __call__(self, rgb_image, instance, res):  # orig 368x1024
        # Horizontal flip
        if random.random() > 0.5:
            rgb_image = self.horizontal_flip(rgb_image)
            instance = self.horizontal_flip(instance)

        rgb_image, instance = self.random_crop_torch(rgb_image, instance, res)

        # Convert to tensor
        rgb_tensor = self.to_tensor(rgb_image) * 2.0 - 1.0    
        instance = self.to_tensor(instance) * 255

        return rgb_tensor, instance


#####################
# Training Datasets
#####################

# Hypersim   


class Hypersim(Dataset):
    def __init__(self, root_dir, transform=True, height=480, width=640, crop=None):
        """
        root_dir example:
        /datasets/hypersim/train
        """
        self.root_dir = root_dir
        self.transform = (
            SynchronizedTransform_Hyper(H=height, W=width, crop=crop)
            if transform else None
        )
        self.pairs = self._find_pairs()
        self.min_area = 400

    @staticmethod
    def parse_filename(filename):
        """
        Parses:
          rgb_cam_01_fr0098.png
          semantic_instance_cam_01_fr0098.png
        Returns:
          cam_id, frame_id
        """
        m = re.search(r"cam_(\d+)_fr(\d+)", filename)
        if m is None:
            return None, None
        return m.group(1), m.group(2)

    @staticmethod
    def get_frame_number(filename):
        # Extracts the frame number from filenames like frame.0002.rgb.jpg
        match = re.search(r'frame\.(\d+)', str(filename))
        return int(match.group(1)) if match else -1
        
    def _find_pairs(self):
        pairs = []
        rgb_base = os.path.join(self.root_dir, "rgb")
        instance_base = os.path.join(self.root_dir, "instance-rgb")
        # Find all RGB images
        rgb_files = sorted(glob.glob(os.path.join(rgb_base, "**", "*.jpg"), recursive=True))

        for rgb_path in tqdm(rgb_files, desc="Collecting RGB-Semantic pairs"):
            frame_num = self.get_frame_number(rgb_path)
            if frame_num == -1:
                continue

            # Extract scene_id and camera name from path
            path_parts = rgb_path.split(os.sep)
            scene_id = path_parts[-2]  # e.g., <scene_id>
            camera_dir_name = path_parts[-2].replace("final", "geometry")  # scene_cam_03_geometry_preview

            camera_dir_name = path_parts[-2].replace("final_preview", "geometry_hdf5")
            instance_dir = os.path.join(instance_base, scene_id)
            
            instance_path = os.path.join(instance_dir, f"frame.{str(frame_num).zfill(4)}.instance.png")

            if os.path.exists(instance_path):
                pairs.append({
                    "rgb_path": rgb_path,
                    "instance_path": instance_path #FIXXX
                })

        return pairs
        
    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]

        rgb_image = Image.open(pair["rgb_path"]).convert("RGB")
        instance_image = Image.open(pair["instance_path"]).convert("RGB")

        if self.transform:
            rgb_tensor, instance_tensor = self.transform(rgb_image, instance_image)
        else:
            rgb_tensor = transforms.ToTensor()(rgb_image) * 2.0 - 1.0  # [-1,1]
            instance_tensor = torch.from_numpy(
                np.array(instance_image)
            ).long()


        gt_target_chw, cond_masks, distractor_masks = keep_random_instances_chw(
            instance_tensor, bg_color=(0,0,0), min_area=self.min_area
        )
        
        """
        return rgb_tensor, gt_target_chw, cond_masks
        """
        
        return {
        "rgb": rgb_tensor,
        "instance": gt_target_chw,   # [3,H,W] (only sampled instances kept)
        "multi_instances": cond_masks,  # [K,H,W] for building gaussians (optional)
        "distractor_instances": distractor_masks,
        "allow_labeled_negative": True,
        "no_bg": False,
        }


class VirtualKITTI2(Dataset):
    def __init__(
        self,
        root_dir,
        res,
        transform=True,
        rgb_zip=None,
        instance_zip=None,
    ):
        """
        Load Virtual KITTI 2 from an extracted directory or directly from its
        official RGB and instance-segmentation ZIP archives.

        If ``root_dir`` contains ``vkitti_2.0.3_rgb.zip`` and
        ``vkitti_2.0.3_instanceSegmentation.zip``, ZIP mode is selected
        automatically. Explicit ``rgb_zip``/``instance_zip`` paths override
        auto-detection.
        """
        self.root_dir = str(root_dir)
        self.transform = SynchronizedTransform_VKITTI() if transform else None
        default_rgb_zip = os.path.join(
            self.root_dir, "vkitti_2.0.3_rgb.zip"
        )
        default_instance_zip = os.path.join(
            self.root_dir, "vkitti_2.0.3_instanceSegmentation.zip"
        )
        self.rgb_zip = str(rgb_zip) if rgb_zip is not None else (
            default_rgb_zip if os.path.isfile(default_rgb_zip) else None
        )
        self.instance_zip = (
            str(instance_zip) if instance_zip is not None else (
                default_instance_zip
                if os.path.isfile(default_instance_zip) else None
            )
        )
        if (self.rgb_zip is None) != (self.instance_zip is None):
            raise ValueError(
                "VirtualKITTI2 ZIP mode requires both rgb_zip and instance_zip"
            )

        # These handles are opened lazily and independently in each DataLoader
        # worker. ZipFile objects must not be shared/pickled across workers.
        self._rgb_archive = None
        self._instance_archive = None
        self.pairs = self._find_pairs()
        self.res = res
        self.min_area=400

    def _find_pairs(self):
        if self.rgb_zip is not None:
            return self._find_zip_pairs()
        return self._find_directory_pairs()

    def _find_zip_pairs(self):
        rgb_pattern = re.compile(
            r"(Scene\d+)/([^/]+)/frames/rgb/"
            r"(Camera_[01])/rgb_(\d+)\.jpg$"
        )
        instance_pattern = re.compile(
            r"(Scene\d+)/([^/]+)/frames/instanceSegmentation/"
            r"(Camera_[01])/instancegt_(\d+)\.png$"
        )
        allowed_scenes = {"Scene01", "Scene02", "Scene06", "Scene18", "Scene20"}
        allowed_weather = {"morning", "fog", "rain", "sunset", "overcast"}

        def index_members(archive_path, pattern):
            indexed = {}
            with zipfile.ZipFile(archive_path, "r") as archive:
                for member in archive.namelist():
                    match = pattern.search(member.replace("\\", "/"))
                    if match is None:
                        continue
                    scene, weather, camera, frame = match.groups()
                    if scene not in allowed_scenes or weather not in allowed_weather:
                        continue
                    indexed[(scene, weather, camera, int(frame))] = member
            return indexed

        rgb_members = index_members(self.rgb_zip, rgb_pattern)
        instance_members = index_members(
            self.instance_zip, instance_pattern
        )
        keys = sorted(rgb_members.keys() & instance_members.keys())
        pairs = [
            (rgb_members[key], instance_members[key])
            for key in keys
        ]
        if not pairs:
            raise RuntimeError(
                "No matching Virtual KITTI RGB/instance pairs found in "
                f"{self.rgb_zip} and {self.instance_zip}"
            )
        return pairs

    def _find_directory_pairs(self):
        scenes = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
        weather_conditions = ["morning", "fog", "rain", "sunset", "overcast"]
        cameras = ["Camera_0", "Camera_1"]

        vkitti2_rgb_path = self.root_dir

        pairs = []
        for scene in scenes:
            for weather in weather_conditions:
                for camera in cameras:
                    rgb_dir = os.path.join(vkitti2_rgb_path, scene, weather, "frames", "rgb", camera)
                    instance_dir = os.path.join(vkitti2_rgb_path, scene, weather, "frames", "instanceSegmentation", camera)

                    if os.path.exists(rgb_dir) and os.path.exists(instance_dir):
                        rgb_files = [f for f in os.listdir(rgb_dir) if f.endswith(".jpg")]
                        for rgb_file in rgb_files:
                            instance_file = rgb_file.replace("rgb", "instancegt").replace(".jpg", ".png")


                            rgb_path = os.path.join(rgb_dir, rgb_file)
                            instance_path = os.path.join(instance_dir, instance_file)
                            if os.path.exists(instance_path):
                                pairs.append((rgb_path, instance_path))

                    else:
                        raise FileNotFoundError(
                            f"Expected Virtual KITTI directories: {rgb_dir} and {instance_dir}"
                        )

        return pairs

    def _get_archives(self):
        if self._rgb_archive is None:
            self._rgb_archive = zipfile.ZipFile(self.rgb_zip, "r")
        if self._instance_archive is None:
            self._instance_archive = zipfile.ZipFile(
                self.instance_zip, "r"
            )
        return self._rgb_archive, self._instance_archive

    @staticmethod
    def _open_zip_rgb(archive, member):
        with archive.open(member, "r") as source:
            image = Image.open(io.BytesIO(source.read())).convert("RGB")
            image.load()
        return image

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_rgb_archive"] = None
        state["_instance_archive"] = None
        return state

    def __del__(self):
        for archive_name in ("_rgb_archive", "_instance_archive"):
            archive = getattr(self, archive_name, None)
            if archive is not None:
                try:
                    archive.close()
                except Exception:
                    pass

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        rgb_path, instance_path = self.pairs[idx]

        if self.rgb_zip is not None:
            rgb_archive, instance_archive = self._get_archives()
            rgb_image = self._open_zip_rgb(rgb_archive, rgb_path)
            instance_img = self._open_zip_rgb(
                instance_archive, instance_path
            )
        else:
            rgb_image = Image.open(rgb_path).convert("RGB")
            instance_img = Image.open(instance_path).convert("RGB")

        if self.transform is not None:
            rgb_tensor, instance_tensor = self.transform(rgb_image, instance_img, self.res)
        else:

            rgb_tensor = transforms.ToTensor()(rgb_image)*2.0 - 1.0
            instance_tensor = torch.from_numpy(np.array(instance_img))*2.0-1.0

        
        gt_target_chw, cond_masks, distractor_masks = keep_random_instances_chw(
            instance_tensor, bg_color=(0,0,0), min_area=self.min_area
        )
        return {
        "rgb": rgb_tensor,
        "instance": gt_target_chw,   # [3,H,W] (only sampled instances kept)
        "multi_instances": cond_masks,  # [K,H,W] for building gaussians (optional)
        "distractor_instances": distractor_masks,
        # VKITTI background is not exhaustively annotated. Keep labeled-
        # distractor training on fully annotated Hypersim by default.
        "allow_labeled_negative": False,
        "no_bg": True,
        }


class Cityscapes(Dataset):
    """Cityscapes <http://www.cityscapes-dataset.com/> Dataset.

    **Parameters:**
        - **root** (string): Root directory of dataset where directory 'leftImg8bit' and 'gtFine' or 'gtCoarse' are located.
        - **split** (string, optional): The image split to use, 'train', 'test' or 'val' if mode="gtFine" otherwise 'train', 'train_extra' or 'val'
        - **mode** (string, optional): The quality mode to use, 'gtFine' or 'gtCoarse' or 'color'. Can also be a list to output a tuple with all specified target types.
        - **transform** (callable, optional): A function/transform that takes in a PIL image and returns a transformed version. E.g, ``transforms.RandomCrop``
        - **target_transform** (callable, optional): A function/transform that takes in the target and transforms it.
    """

    # Based on https://github.com/mcordts/cityscapesScripts
    CityscapesClass = namedtuple(
        "CityscapesClass",
        [
            "name",
            "id",
            "train_id",
            "category",
            "category_id",
            "has_instances",
            "ignore_in_eval",
            "color",
        ],
    )
    # todo revert ego vehicle, rectification border, out of roi train_id to 255, it was changed just for sake of collecting ood
    classes = [
        CityscapesClass("unlabeled", 0, 255, "void",
                        0, False, True, (0, 0, 0)),
        CityscapesClass("ego vehicle", 1, 255, "void",
                        0, False, True, (0, 0, 0)),
        CityscapesClass(
            "rectification border", 2, 255, "void", 0, False, True, (0, 0, 0)
        ),
        CityscapesClass("out of roi", 3, 255, "void",
                        0, False, True, (0, 0, 0)),
        CityscapesClass("static", 4, 255, "void", 0, False, True, (0, 0, 0)),
        CityscapesClass("dynamic", 5, 255, "void", 0,
                        False, True, (111, 74, 0)),
        CityscapesClass("ground", 6, 255, "void", 0, False, True, (81, 0, 81)),
        CityscapesClass("road", 7, 0, "flat", 1, False, False, (128, 64, 128)),
        CityscapesClass("sidewalk", 8, 1, "flat", 1,
                        False, False, (244, 35, 232)),
        CityscapesClass("parking", 9, 255, "flat", 1,
                        False, True, (250, 170, 160)),
        CityscapesClass("rail track", 10, 255, "flat",
                        1, False, True, (230, 150, 140)),
        CityscapesClass(
            "building", 11, 2, "construction", 2, False, False, (70, 70, 70)
        ),
        CityscapesClass(
            "wall", 12, 3, "construction", 2, False, False, (102, 102, 156)
        ),
        CityscapesClass(
            "fence", 13, 4, "construction", 2, False, False, (190, 153, 153)
        ),
        CityscapesClass(
            "guard rail", 14, 255, "construction", 2, False, True, (
                180, 165, 180)
        ),
        CityscapesClass(
            "bridge", 15, 255, "construction", 2, False, True, (150, 100, 100)
        ),
        CityscapesClass(
            "tunnel", 16, 255, "construction", 2, False, True, (150, 120, 90)
        ),
        CityscapesClass("pole", 17, 5, "object", 3,
                        False, False, (153, 153, 153)),
        CityscapesClass(
            "polegroup", 18, 255, "object", 3, False, True, (153, 153, 153)
        ),
        CityscapesClass(
            "traffic light", 19, 6, "object", 3, False, False, (250, 170, 30)
        ),
        CityscapesClass(
            "traffic sign", 20, 7, "object", 3, False, False, (220, 220, 0)
        ),
        CityscapesClass("vegetation", 21, 8, "nature",
                        4, False, False, (107, 142, 35)),
        CityscapesClass("terrain", 22, 9, "nature", 4,
                        False, False, (152, 251, 152)),
        CityscapesClass("sky", 23, 10, "sky", 5, False, False, (70, 130, 180)),
        CityscapesClass("person", 24, 11, "human", 6,
                        True, False, (220, 20, 60)),
        CityscapesClass("rider", 25, 12, "human", 6, True, False, (255, 0, 0)),
        CityscapesClass("car", 26, 13, "vehicle", 7, True, False, (0, 0, 142)),
        CityscapesClass("truck", 27, 14, "vehicle",
                        7, True, False, (0, 0, 70)),
        CityscapesClass("bus", 28, 15, "vehicle", 7,
                        True, False, (0, 60, 100)),
        CityscapesClass("caravan", 29, 255, "vehicle",
                        7, True, True, (0, 0, 90)),
        CityscapesClass("trailer", 30, 255, "vehicle",
                        7, True, True, (0, 0, 110)),
        CityscapesClass("train", 31, 16, "vehicle",
                        7, True, False, (0, 80, 100)),
        CityscapesClass("motorcycle", 32, 17, "vehicle",
                        7, True, False, (0, 0, 230)),
        CityscapesClass("bicycle", 33, 18, "vehicle",
                        7, True, False, (119, 11, 32)),
        CityscapesClass(
            "license plate", -1, 255, "vehicle", 7, False, True, (0, 0, 142)
        ),
    ]

    train_id_to_color = [
        c.color for c in classes if (c.train_id != -1 and c.train_id != 255)
    ]
    train_id_to_color.append([0, 0, 0])
    train_id_to_color = np.array(train_id_to_color)
    id_to_train_id = np.array([c.train_id for c in classes])

    def __init__(self, hparams, split, transform=None, mode="gtFine"):

        self.hparams = hparams
        self.root = os.path.expanduser(hparams.DATASET_ROOT)
        self.mode = mode
        self.target_type = hparams.TARGET_TYPE
        self.images_dir = os.path.join(self.root, "leftImg8bit", split)
        self.targets_dir = os.path.join(self.root, "gtFine", split)

        self.transform = transform

        self.split = split
        self.images = []
        self.targets = []

        if split not in ["train", "val", "test"]:
            raise ValueError(
                'Invalid split for mode! Please use split="train", split="test"'
                ' or split="val"'
            )

        if not os.path.isdir(self.images_dir) or not os.path.isdir(self.targets_dir):
            raise RuntimeError(
                "Dataset not found or incomplete. Please make sure all required folders for the"
                ' specified "split" and "mode" are inside the "root" directory'
                f"{self.images_dir} and {self.targets_dir}"
            )

        for city in os.listdir(self.images_dir):
            img_dir = os.path.join(self.images_dir, city)
            target_dir = os.path.join(self.targets_dir, city)
            files_name = os.listdir(img_dir)
            files_name = sorted(files_name)
            for file_name in files_name:
                self.images.append(os.path.join(img_dir, file_name))
                target_name = "{}_{}".format(
                    file_name.split("_leftImg8bit")[0],
                    self._get_target_suffix(self.mode, self.target_type),
                )
                self.targets.append(os.path.join(target_dir, target_name))

    @classmethod
    def decode_target(cls, target):
        return cls.train_id_to_color[target]

    def trainids_to_onehot(trainids, num_classes=19):
        """
        trainids: H×W tensor (0..18, 255=ignore)
        returns:  [19, H, W]
        """
        h, w = trainids.shape
        onehot = torch.zeros(num_classes, h, w, device=trainids.device)
    
        valid = (trainids >= 0) & (trainids < num_classes)
        onehot.scatter_(0, trainids[valid].unsqueeze(0), 1.0)
    
        return onehot
    
    def __getitem__(self, index):
        image = np.array(Image.open(self.images[index]).convert("RGB"))
        target = np.array(Image.open(self.targets[index]))
        
        if self.transform:
            aug = self.transform(image=image, mask=target)
            image = aug["image"]
            target = aug["mask"]
    
        return image, target
        
    def __len__(self):
        return len(self.images)

    def _load_json(self, path):
        with open(path, "r") as file:
            data = json.load(file)
        return data

    def _get_target_suffix(self, mode, target_type):
        if target_type == "instance":
            return "{}_instanceIds.png".format(mode)
        elif target_type == "semantic":
            return "{}_labelIds.png".format(mode)
        elif target_type == "semantic_trainids":
            return "{}_labelTrainIds.png".format(mode)
        elif target_type == "color":
            return "{}_color.png".format(mode)
        elif target_type == "polygon":
            return "{}_polygons.json".format(mode)
        elif target_type == "depth":
            return "{}_disparity.png".format(mode)

def instance_id_to_rgb(instance_id_mask: np.ndarray, max_instances=10):
    """
    instance_id_mask: HxW int32, 0=background, >0 instance IDs
    returns: HxWx3 uint8 RGB instance map
    """
    H, W = instance_id_mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    instance_ids = np.unique(instance_id_mask)
    instance_ids = instance_ids[instance_ids > 0][:max_instances]

    for idx, inst_id in enumerate(instance_ids, start=1):
        r = (37 * idx) % 255
        g = (17 * idx) % 255
        b = (29 * idx) % 255
        rgb[instance_id_mask == inst_id] = (r, g, b)

    return rgb

def trainid_to_instance_rgb(target, anomaly_mask=None):
    H, W = target.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    # normal Cityscapes semantics
    valid = (target >= 0) & (target <= 18)
    rgb[valid] = Cityscapes.train_id_to_color[target[valid]]

    # anomaly override
    if anomaly_mask is not None:
        rgb[anomaly_mask] = ANOMALY_COLOR

    return rgb


def anomaly_id_to_color(anom_id: int):
    """
    Map anomaly instance ID -> unique RGB color
    Guaranteed NOT to collide with Cityscapes colors
    """
    # Golden-ratio hue spacing
    hue = (anom_id * 0.61803398875) % 1.0
    sat = 0.95
    val = 0.95

    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return np.array([int(255*r), int(255*g), int(255*b)], dtype=np.uint8)

def anomaly_id_mask_to_rgb(anomaly_mask: np.ndarray):
    """
    anomaly_mask: HxW int
      0 = no anomaly
      >0 = unique anomaly instance IDs
    """
    H, W = anomaly_mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.uint8)

    ids = np.unique(anomaly_mask)
    ids = ids[ids > 0]

    for aid in ids:
        rgb[anomaly_mask == aid] = anomaly_id_to_color(int(aid))

    return rgb

def semantic_trainid_to_rgb(trainid: np.ndarray) -> np.ndarray:
    """
    trainid: HxW, values in [0..18] and/or 255(ignore) and/or 19(fallback)
    returns: HxWx3 uint8
    """
    t = trainid.copy()
    return Cityscapes.train_id_to_color[t].astype(np.uint8)


def instance_id_to_rgb2(instance_id_mask: np.ndarray, max_instances=10):
    """
    instance_id_mask: HxW int32, 0=background, >0 instance IDs
    returns: HxWx3 uint8 RGB instance map
    """
    rgb = np.zeros((*instance_id_mask.shape, 3), dtype=np.uint8)

    instance_ids = np.unique(instance_id_mask)
    instance_ids = instance_ids[instance_ids > 0]

    # optional limit
    if max_instances is not None:
        instance_ids = instance_ids[:max_instances]

    for inst_id in instance_ids:
        inst_id = int(inst_id)
        r = (37 * inst_id) % 255
        g = (17 * inst_id) % 255
        b = (29 * inst_id) % 255
        rgb[instance_id_mask == inst_id] = (r, g, b)

    return rgb


def round_to_nearest_multiple(x, p):
    return int(((x - 1) // p + 1) * p)


class RoadAnomaly(Dataset):

    def __init__(self, hparams, transforms):
        super().__init__()

        self.hparams = hparams
        self.transforms = transforms

        with open(os.path.join(hparams.dataset_root, 'frame_list.json'), 'r') as f:
            self.images = json.load(f)

        self.num_samples = len(self.images)
        self.labels = []
        for i in range(self.num_samples):
            label_path = os.path.join(hparams.dataset_root, 'frames', self.images[i][:-4] + '.labels',
                                      'labels_semantic.png')
            self.labels.append(label_path)
            self.images[i] = os.path.join(hparams.dataset_root, 'frames', self.images[i])


    def __getitem__(self, index):
        image = self.read_image(self.images[index])
        label = self.read_image(self.labels[index])
    
        label = label[:, :, 0]
        label[label == 2] = 1  # anomaly
        
        if self.transforms is not None:
            aug = self.transforms(image=image, mask=label)
            image = aug["image"]
            label = aug["mask"]
    
        # --- FIX STARTS HERE ---
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        label = torch.from_numpy(label).long()
        # --- FIX ENDS HERE ---
    
        return image, label


    @staticmethod
    def read_image(path):

        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

        return img

    def __len__(self):
        return self.num_samples
        

def round_to_nearest_multiple(x, p):
    return int(((x - 1) // p + 1) * p)

def read_image(path):

    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

    return img
class FishyscapesLAF(Dataset):
    """
    The Dataset folder is assumed to follow the following structure. In the given root folder, there must be two
    sub-folders:
    - fishyscapes_lostandfound: contains the mask labels.
    - laf_images: contains the images taken from the Lost & Found Dataset
    """

    def __init__(self, hparams, transforms):
        super().__init__()

        self.hparams = hparams
        self.transforms = transforms

        self.images = []
        self.labels = []

        labels_path = os.path.join(
            hparams.dataset_root, 'fishyscapes_lostandfound')
        label_files = os.listdir(labels_path)
        label_files.sort()
        for lbl in label_files:

            self.labels.extend([os.path.join(labels_path, lbl)])
            img_name = lbl[5:-10] + 'leftImg8bit.png'
            self.images.extend(
                [os.path.join(hparams.dataset_root, 'laf_images', img_name)])

        self.num_samples = len(self.images)

    def __getitem__(self, index):

        image = read_image(self.images[index])
        label = read_image(self.labels[index])

        label = label[:, :, 0]

        aug = self.transforms(image=image, mask=label)
        image = aug['image']
        label = aug['mask']
        
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        label = torch.from_numpy(label).long()

        return image, label.type(torch.LongTensor)

    def __len__(self):
        return self.num_samples


class RoadObstacle21(Dataset):
    """
    The given dataset_root entry in hparams is expected to be the root folder that contains the Obstacle Track data of
    the SegmentMeIfYouCan benchmark. The contents of that folder are 'images/', 'label_masks/', and 'image-sources.txt'.
    Not all images are expected to have ground truth labels because the test set is held-out. However for consistency
    the dataset __getitem__ will return two tensors, the image and a dummy label (if the original one does not exist).
    
    The dataset has 30 extra validation samples with ground truth labels. Therefore in this dataset we define 3 modes of
    the data:
    - test: only loads the test samples without existing labels
    - val: only loads the validation samples that have ground truth labels. They are distinguished by the filenames which contain
        the string 'validation'.
    - all: loads everything including validation and testing samples.

    """


    def __init__(self, hparams, transforms):
        super().__init__()

        self.hparam = hparams
        self.transforms = transforms
        
        images_root = os.path.join(hparams.dataset_root, 'images')
        labels_root = os.path.join(hparams.dataset_root, 'labels_masks')
        self.images = os.listdir(images_root)

        if hparams.dataset_mode == 'test':
            
            self.images = [os.path.join(images_root, img_path) for img_path in self.images if not ('validation' in img_path)]
            self.labels = [''] * len(self.images)
        elif hparams.dataset_mode == 'val':
            
            self.labels = [os.path.join(labels_root, img_path[:-5] + '_labels_semantic.png') for img_path in self.images if 'validation' in img_path]
            self.images = [os.path.join(images_root, img_path) for img_path in self.images if 'validation' in img_path]
        elif hparams.dataset_mode == 'all':
            
            self.labels = []
            for img_path in self.images:
                if 'validation' in img_path:
                    self.labels.extend([os.path.join(labels_root, img_path[:-5] + '_labels_semantic.png')])
                else:
                    self.labels.extend([''])

            self.images = [os.path.join(images_root, img_path) for img_path in self.images]
        else:
            raise Exception(f'Undefined Dataset Mode for RoadObstacle21: {hparams.dataset_mode}')

        self.num_samples = len(self.images)

    def __getitem__(self, index):
        
        image = self.read_webp(self.images[index])
        
        if 'validation' in self.images[index]:
            label = self.read_image(self.labels[index])
        else:
            label = np.zeros_like(image)
        
        label = label[:, :, 0]
        
        if self.transforms is not None:
            aug = self.transforms(image=image, mask=label)
            image = aug['image']
            label = aug['mask']

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        label = torch.from_numpy(label).long()
        return image, label


    def __len__(self):
        return self.num_samples

    
    @staticmethod
    def read_image(path):

        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

        return img

    @staticmethod
    def read_webp(path):

        img = webp.load_image(path, 'RGB')
        img = np.array(img)

        return img
        

class DRAMInstanceDataset(Dataset):
    def __init__(
        self,
        root,
        split="test",
        normalize_sd=True,
    ):
        self.root = root
        self.split = split
        self.normalize_sd = normalize_sd

        self.samples = []

        image_root = os.path.join(root, split)
        label_root = os.path.join(root, "labels")
        self.to_tensor = transforms.ToTensor()

        for img_path in glob.glob(
            os.path.join(image_root, "**", "*.jpg"),
            recursive=True
        ):
            # relative path from split/
            rel_path = os.path.relpath(img_path, image_root)
            name = os.path.splitext(rel_path)[0]

            lbl_path = os.path.join(label_root, name + ".png")

            if os.path.exists(lbl_path):
                self.samples.append((img_path, lbl_path))

        assert len(self.samples) > 0, "No DRAM samples found"


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]

        # --- image ---
        img = Image.open(img_path).convert("RGB")
        lbl = Image.open(lbl_path)

        img_np = np.array(img).astype(np.float32)
        lbl_np = np.array(lbl).astype(np.uint8)

        # Stable Diffusion normalization
        img_t = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0

        return img_t, lbl_np


class IShapeDataset(Dataset):
    def __init__(
        self,
        root,              # ishape_dataset
        splits=["val"],
        normalize_sd=True,
        categories=None,   # None = auto-detect all
    ):
        self.root = root
        self.split = splits
        self.normalize_sd = normalize_sd

        self.samples = []

        # --- discover categories ---
        if categories is None:
            categories = sorted([
                d for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            ])

        self.categories = categories
        for split in splits:
            for cat in categories:
                image_root = os.path.join(root, cat, split, "image")
                label_root = os.path.join(root, cat, split, "instance_map")
    
                if not os.path.isdir(image_root):
                    continue
    
                for img_path in sorted(glob.glob(os.path.join(image_root, "*.jpg"))):
                    name = os.path.splitext(os.path.basename(img_path))[0]
                    lbl_path = os.path.join(label_root, name + ".png")
    
                    if os.path.exists(lbl_path):
                        self.samples.append({
                            "image": img_path,
                            "label": lbl_path,
                            "category": cat
                        })
        
        assert len(self.samples) > 0, "No ISHAPE samples found"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = Image.open(sample["image"]).convert("RGB")
        lbl = Image.open(sample["label"]).convert("RGB")

        img_np = np.array(img).astype(np.float32)
        lbl_np = np.array(lbl).astype(np.uint8)

        img_t = torch.from_numpy(img_np).permute(2, 0, 1) / 255.0

        return img_t, lbl_np
        
        
class EHOSDataset(Dataset):
    def __init__(
        self,
        root,              # ishape_dataset
        splits=["val"],
        normalize_sd=True,
        categories=None,   # None = auto-detect all
    ):
        self.root = root
        self.split = splits
        self.normalize_sd = normalize_sd

        self.samples = []

        # --- discover categories ---
        if categories is None:
            categories = sorted([
                d for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            ])

        self.categories = categories
        for cat in categories:
            image_root = os.path.join(root, cat, "image")
            label_root = os.path.join(root, cat, "label")

            if not os.path.isdir(image_root):
                continue

            for img_path in sorted(glob.glob(os.path.join(image_root, "*.jpg"))):
                name = os.path.splitext(os.path.basename(img_path))[0]
                lbl_path = os.path.join(label_root, name + ".png")

                if os.path.exists(lbl_path):
                    self.samples.append({
                        "image": img_path,
                        "label": lbl_path,
                        "category": cat
                    })
        
        self.samples = self.samples[:150]
        assert len(self.samples) > 0, "No EHOSDataset samples found"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = Image.open(sample["image"]).convert("RGB")
        lbl = Image.open(sample["label"])

        img_np = np.array(img).astype(np.float32)
        lbl_np = np.array(lbl).astype(np.uint8)

        img_t = torch.from_numpy(img_np).permute(2, 0, 1) / 255.0

        return img_t, lbl_np
