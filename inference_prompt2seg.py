"""Run positive-click Prompt2Seg ControlNet inference on one image."""
import argparse
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--controlnet", required=True, help="Prompt2Seg ControlNet component directory or model ID")
    parser.add_argument("--point", type=int, nargs=2, action="append", required=True, metavar=("X", "Y"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mask.png"))
    parser.add_argument("--score-output", type=Path, help="Optional raw magnitude score map (.npy)")
    parser.add_argument("--threshold", type=float, required=True, help="RGB magnitude threshold for the selected checkpoint")
    parser.add_argument("--base-model", default="reachomk/gen2seg-sd")
    parser.add_argument("--device", default=None)
    parser.add_argument("--processing-resolution", type=int, default=768)
    parser.add_argument("--sigma-small", type=float, default=8.0)
    parser.add_argument("--sigma-large", type=float, default=16.0)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= math.sqrt(3) * 255:
        parser.error("--threshold must be finite and within the RGB magnitude range")
    if args.processing_resolution < 0:
        parser.error("--processing-resolution must be nonnegative (0 uses the input resolution)")
    if args.score_output and args.score_output.suffix != ".npy":
        parser.error("--score-output must have a .npy extension")

    import numpy as np
    from PIL import Image
    from conditioning import build_positive_condition

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    width, height = image.size
    try:
        condition = build_positive_condition(args.point, height, width, args.sigma_small, args.sigma_large)
    except ValueError as exc:
        parser.error(str(exc))

    import torch
    from diffusers import ControlNetModel
    from prompt2seg_pipeline import Prompt2SegSDPipeline

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipe = Prompt2SegSDPipeline.from_pretrained(args.base_model, use_safetensors=True).to(device)
    pipe.controlnet = ControlNetModel.from_pretrained(args.controlnet, torch_dtype=torch.float32).to(device)
    pipe.controlnet.eval()
    cond = torch.from_numpy(condition).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        prediction = pipe(image, cond, processing_resolution=args.processing_resolution, match_input_resolution=True).prediction
    features = np.asarray(prediction, dtype=np.float32)
    if features.ndim == 4:
        features = features[0]
    if features.shape != (height, width, 3):
        raise ValueError(f"Unexpected prediction shape: {features.shape}")
    score = np.linalg.norm(features, axis=-1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((score >= args.threshold).astype(np.uint8) * 255).save(args.output)
    if args.score_output:
        args.score_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.score_output, score)
    print(f"Saved mask to {args.output}")


if __name__ == "__main__":
    main()
