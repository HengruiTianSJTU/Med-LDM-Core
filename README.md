# Med-LDM-Core

**3D medical generative modeling in PyTorch.**

Med-LDM-Core provides composable models and training components for vector-quantized
autoencoders and latent rectified flow. Medical image geometry, biomedical text
conditioning, and distributed optimization are explicit parts of the API.

Use the supplied two-stage workflow, replace individual components, or reuse the
objectives and solvers in your own training code.

## Features

- **3D representation learning:** residual VQ autoencoders, an EMA codebook with
  chunked nearest-neighbor assignment, and continuous-latent model adapters.
- **Latent generation:** a conditional velocity U-Net, rectified-flow objectives,
  Euler and Heun integration, and classifier-free guidance.
- **Medical inputs:** MSD manifests, multimodal NIfTI loading, affine-aware
  orientation/resampling/crop-pad, MRI normalization, and CT windowing.
- **Biomedical text:** a BiomedBERT adapter with padding masks and explicit frozen
  or trainable encoder behavior.
- **Training:** separate GAN and flow optimization systems, adaptive adversarial
  weighting, optional multiview LPIPS, EMA, mixed precision, and DDP.
- **Persistence:** JSON configuration with safetensors inference weights; separate
  training checkpoints preserve optimizers, precision state, progress, and per-rank RNG.

## Installation

Requires Python 3.10+ and PyTorch 2.6+. Install a PyTorch build suitable for your
hardware, then install from the source directory:

```bash
pip install .
pip install '.[medical,text]'                 # NIfTI/MSD and BiomedBERT
pip install '.[perceptual,visualization,dev]'  # optional losses, previews, development
```

The core models depend on PyTorch, NumPy, and safetensors. Medical IO, Transformers,
and perceptual networks are optional. Importing the library does not download weights.

## Model components

```python
import torch
from medldm.models import VQAutoencoder3D, VelocityUNet3D
from medldm.objectives import RectifiedFlowObjective

autoencoder = VQAutoencoder3D(
    channels=(32, 64), latent_channels=4, num_embeddings=128,
)
images = torch.randn(2, 1, 32, 32, 32)
reconstruction, commitment_loss = autoencoder(images)

velocity = VelocityUNet3D(in_channels=4)
objective = RectifiedFlowObjective()
batch = objective.prepare(torch.randn(2, 4, 8, 8, 8))
loss = objective.loss(velocity(batch.sample, batch.time), batch)
loss.backward()
```

Volumes use `[batch, channels, depth, height, width]`. Encoding, quantization and
decoding are separate operations. Training and inference share an explicit latent
scaling object; there is no hidden normalization in the solver.

## Medical data and text

```python
from medldm.data import MSDDataset, VolumePreprocessor
from medldm.conditioning import BiomedBERTEncoder

dataset = MSDDataset(
    "datasets/Task04_Hippocampus",
    transform=VolumePreprocessor(shape=(48, 64, 48), normalization="mri"),
)
case = dataset[0]  # image, processed affine, original geometry, case ID

text_encoder = BiomedBERTEncoder.from_pretrained(
    "models/biomedbert", local_files_only=True,
)
context = text_encoder(["T1-weighted MRI of the hippocampus."])
```

MSD input is an extracted task with its `dataset.json`. Multimodal images may be
4D NIfTI files or lists of aligned 3D modalities. Dataset partitioning is explicit;
provide a patient group key when multiple cases belong to the same patient.

## Train a two-stage model

The included configurations are small, editable starting points. Run from the
source root with an extracted MSD task:

```bash
python examples/train_msd.py vq \
  --data datasets/Task04_Hippocampus \
  --model-config configs/vq_small.json --output runs/vq

python examples/train_msd.py flow \
  --data datasets/Task04_Hippocampus \
  --model-config configs/flow_small.json --autoencoder runs/vq/ema \
  --output runs/flow
```

For medical preprocessing, latent calibration, conditioning, multi-GPU training,
resume and sampling, follow the [training guide](docs/quickstart.md).

## Structure

| Module | Responsibility |
| --- | --- |
| `models` | Autoencoders, codebooks, velocity networks, discriminators and adapters |
| `conditioning` | Text encoders producing token embeddings and keep masks |
| `data` | Medical IO, geometry, preprocessing, partitioning and latent statistics |
| `objectives` | Training paths and loss functions |
| `solvers` | Numerical integration of velocity fields |
| `pipelines` | Inference composition and portable model exports |
| `systems` | Method-specific optimization and gradient boundaries |
| `runtime` | Distributed execution, precision, EMA and checkpoint IO |

Networks and solvers can be used without the training systems. New components
conform to small structural contracts rather than inheriting a framework trainer.

## Documentation

- [Training and inference](docs/quickstart.md)
- [API reference](docs/api.md)
- [Architecture](docs/architecture.md)
- [Adding models and methods](docs/extending.md)
- [Numerical semantics](docs/numerics.md)
- [Testing](docs/testing.md)
- [Contributing](CONTRIBUTING.md)

The library supplies model implementations and workflows. Trained weights and
dataset-specific quality claims are outside the source distribution.

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and the
[licensing notes](docs/licensing.md). Optional dependencies,
external model weights, and datasets retain their own licenses; they are not bundled.
