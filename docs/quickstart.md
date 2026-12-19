# Quickstart

## Load medical data

Use an extracted MSD task containing `dataset.json`, `imagesTr`, and `labelsTr`.
Archives are deliberately staged by the application rather than extracted during
dataset construction. No training labels are required for generative learning.

```python
from torch.utils.data import DataLoader
from medldm.data import MSDDataset, VolumePreprocessor, collate_volumes, split_cases

task_root = "datasets/Task04_Hippocampus"
preprocess = VolumePreprocessor(shape=(48, 64, 48), normalization="mri")
dataset = MSDDataset(task_root, transform=preprocess, load_labels=True)
training, validation = split_cases(dataset.records, seed=42)
training_data = MSDDataset(task_root, records=training, transform=preprocess)
loader = DataLoader(training_data, batch_size=2, collate_fn=collate_volumes)
batch = next(iter(loader))
images = batch["image"]  # [B,C,D,H,W]
geometry = batch["metadata"]  # processed affine, original affine, case ID
```

Canonical RAS orientation and optional spacing resampling happen before crop/pad.
MRI normalization uses nonzero foreground values, including negative values. For
CT, select `normalization="ct"` and a task-specific `ct_window=(low, high)`.
For repeated scans, attach a patient identifier and split with that group key.
The library cannot infer longitudinal patient identity from arbitrary case names.

## Encode biomedical text

```python
from medldm.conditioning import BiomedBERTEncoder

text_encoder = BiomedBERTEncoder.from_pretrained(
    "models/biomedbert", local_files_only=True
).to("cuda")
context = text_encoder(["T1-weighted MRI of the hippocampus."])
tokens, keep_mask = context.tokens, context.mask
```

The adapter accepts Hugging Face identifiers as well as local directories. Network
access occurs only when explicitly loading a nonlocal model. The frozen default
stays in eval mode. Token masks propagate to velocity attention without treating
padding as valid context. A plain MSD manifest contains no reports: attaching a
single task description validates the interface, but does not train report control.

## Train the two stages

Run from the source distribution root. The small configurations are functional
starting points, not tuned clinical recipes. Pick spatial sizes divisible by the
autoencoder's spatial factor. Increase model capacity and data coverage for research.

```bash
python examples/train_msd.py vq \
  --data datasets/Task04_Hippocampus --output runs/vq \
  --model-config configs/vq_small.json --steps 1000 --precision bf16

python examples/evaluate_msd.py \
  --data datasets/Task04_Hippocampus --split runs/vq/split.json \
  --autoencoder runs/vq/ema --output runs/vq/evaluation --calibrate
```

Read the scalar `scale` from `latent_scaling.json`; pass that exact value to Stage 2
and inference. Calibration uses the training partition only. It does not silently
change training data or rescale stored autoencoder weights.

```bash
python examples/train_msd.py flow \
  --data datasets/Task04_Hippocampus --output runs/flow \
  --model-config configs/flow_small.json --autoencoder runs/vq/ema \
  --text-encoder models/biomedbert --latent-scale 1.0 \
  --steps 1000 --precision bf16
```

Replace `1.0` with the measured scale. An omitted text encoder trains the learned
null-conditioning branch. With text, per-example dropout trains null conditioning
alongside the supplied descriptions.

For two GPUs, prefix either training command with:

```bash
torchrun --standalone --nproc-per-node=2 examples/train_msd.py vq \
  --data datasets/Task04_Hippocampus --output runs/vq-ddp \
  --model-config configs/vq_small.json --steps 1000 --precision bf16
```

Batch size is per rank. Learning rate is never silently multiplied by world size.
Call checkpoint functions on every rank. Each checkpoint saves the model,
optimizer(s), EMA, precision, per-rank RNG and next-batch progress. Resume with
`--resume runs/vq-ddp/latest.pt` and the same topology, data, preprocessing and
configuration. The example uses deterministic preprocessing and a separate
dataloader generator. Exact continuation with arbitrary random augmentations or
prefetched worker queues requires application-managed sampler/augmentation state.

## Build an inference pipeline

```python
import torch
from medldm.contracts import LatentScaling
from medldm.models import VelocityUNet3D
from medldm.models.vq import VQAutoencoder3D
from medldm.pipelines import LatentFlowPipeline
from medldm.solvers import ODESolver

autoencoder = VQAutoencoder3D.from_pretrained("runs/vq/ema", device="cuda")
velocity = VelocityUNet3D.from_pretrained("runs/flow/ema", device="cuda")
pipeline = LatentFlowPipeline(autoencoder, velocity, ODESolver(50, "heun"),
                              scaling=LatentScaling(scale=1.0))
result = pipeline((1, 4, 12, 16, 12), conditioning=context, guidance_scale=2.0,
                  generator=torch.Generator(device="cuda").manual_seed(42))
pipeline.save_pretrained("exports/hippocampus")
restored = LatentFlowPipeline.from_pretrained("exports/hippocampus", device="cuda")
```

Use the measured latent scale, and match context batch size to requested images.
`result.latents` is in decoder units; `result.images` is a channel-first volume.
The solver always follows the requested Euler/Heun method, including at high CFG.
Use `medldm.data.save_nifti(images[0], affine, destination)` to export with an explicit
coordinate grid. Generated volumes have no inherent patient-space origin.
