# Prompt2Seg

Code for **Prompting Diffusion Models for Zero-Shot Instance Segmentation**.

[Prompt2Seg project](https://prompt2seg.github.io/) · [Paper](https://openreview.net/forum?id=3NQtKkQP2m)

Prompt2Seg adapts the [official gen2seg code](https://github.com/UCDvision/gen2seg)
to support point prompts through a trained ControlNet.

## Setup

```bash
conda env create -f environment.yml
conda activate prompt2seg-inference
```

The environment retains the upstream diffusion/PyTorch versions. A clean installation
and full GPU inference have not yet been validated for this branch.

## Dataset evaluation

`prompting.py` is the actual evaluation entry point restored from this repository.
Its Prompt2Seg evaluation and prompting logic is preserved; the diffusion pipeline import
now points to the standalone inference module rather than `training/`.

```bash
python prompting.py \
  --dataset COCO \
  --annotations data/coco/annotations/instances_val2017.json \
  --images_zip data/coco/val2017.zip \
  --conditioning_mode ControlNet \
  --controlnet_path checkpoints/controlnet \
  --run_name prompt2seg \
  --num_workers 0
```

`--controlnet_path` selects the exact ControlNet component. Alternatively,
`--checkpoint_root` points to a parent containing `controlnet/`. Prediction caches default to
`outputs/pred_cache/<run_name>/<dataset>_fixedval/`. Set `--pred_cache_dir`
and `--run_name` explicitly to reuse an existing cache layout.

This restores the source evaluator, including its existing dataset conventions,
gen2seg modes, and experiment options. It has not been validated
with checkpoints or datasets in this checkout. Edge evaluation, ConcatInput, and T2I-Adapter modes are excluded.
Set `--dataset_root`, `--annotations`, and `--orig_images_dir` for your local
dataset layout. Explicit annotation and image directories take precedence.
Defaults use `data/<dataset>`; outputs use `outputs/`. Comparison backends require their
own optional packages and weights.

## Single-image example

Supply a Prompt2Seg ControlNet checkpoint and positive click coordinates in the
original image. Repeat `--point` to select multiple points in the same target.

```bash
python inference_prompt2seg.py \
  --image assets/painting_cats.jpg \
  --controlnet checkpoints/controlnet \
  --point 200 160 \
  --threshold 150 \
  --output outputs/mask.png \
  --score-output outputs/scores.npy
```

The coordinates and threshold above are illustrative; choose points inside your
target and the threshold appropriate to your checkpoint. The default base model
is `reachomk/gen2seg-sd`. Its weights alone are insufficient: supply the separately
trained Prompt2Seg ControlNet component. This repository does not include that checkpoint.

`--device` selects the Torch device. `--processing-resolution` defaults to 768;
`--sigma-small` and `--sigma-large` default to 8 and 16 original-image pixels.
The condition uses `[small Gaussian, large Gaussian, small Gaussian]` channels
in `[-1,1]`, with pixel-wise maximum across positive points. The binary mask
thresholds the RGB-vector magnitude of the predicted features. Outputs match
the input image dimensions.

## Files

- `inference_prompt2seg.py`: single-image ControlNet inference and mask export.
- `prompt2seg_pipeline.py`: prompt-conditioned diffusion pipeline adapted from gen2seg.
- `prompting.py`: original dataset evaluation and prompting script.
- `conditioning.py`: positive-point Gaussian encoding for the single-image example.
- `dataloaders/`: original dataset loaders and supporting transforms.
- `assets/`: example images inherited from gen2seg.

Example dataset import:

```python
from dataloaders.load import DRAMInstanceDataset

dataset = DRAMInstanceDataset(root="data/DRAM_processed", split="test")
```

Dataset-specific transforms and instance-sampling helpers are retained with the
loaders. No imports from a `training` package are required.

## Acknowledgments

We adapted the diffusion pipeline and dataset loaders from the
[official gen2seg implementation](https://github.com/UCDvision/gen2seg)
by Om Khangaonkar and Hamed Pirsiavash. Prompt2Seg uses their pretrained
Stable Diffusion model as its backbone and adds a ControlNet that conditions
segmentation on the points a user selects.

We thank the authors for making their code and pretrained models publicly available.

## Citation

If you use this code in your research, please cite both
[Prompt2Seg](https://prompt2seg.github.io/) and [gen2seg](https://reachomk.github.io/gen2seg/).

```bibtex
@inproceedings{alagoz2026prompt2seg,
  title     = {Prompting Diffusion Models for Zero-Shot Instance Segmentation},
  author    = {İrem Zeynep Alagöz and Nils Morbitzer and Andrea Ramazzina and
               Nassir Navab and Federico Tombari and Stefano Gasperini},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}

@inproceedings{khangaonkar2025gen2seg,
  title     = {{gen2seg}: Generative Models Enable Generalizable Instance Segmentation},
  author    = {Om Khangaonkar and Hamed Pirsiavash},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026}
}
```
