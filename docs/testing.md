# Testing

## Unit and invariant tests

```bash
pip install -e '.[dev,medical,text,perceptual]'
ruff check .
ruff format --check .
pytest -q
```

The suite covers chunked quantization against a dense reference, EMA statistics,
straight-through gradients, frozen latent behavior, padding masks, analytical ODE
solutions, GAN gradient isolation, continuation and inference serialization.
Medical tests additionally cover multimodal NIfTI, affine changes and integer labels.
Optional integrations are skipped when their dependencies are absent. FP16 scaler
tests require CUDA.

## Distributed checks

```bash
torchrun --standalone --nproc-per-node=2 tests/distributed_check.py \
  --output results/ddp-fp32.json

torchrun --standalone --nproc-per-node=2 tests/distributed_check.py \
  --precision bf16 --output results/ddp-bf16.json
```

Use `--device cpu` for Gloo. The check compares quantizer updates with a global-batch
reference, runs consecutive GAN and flow updates, verifies rank agreement for model
and EMA state, and compares the next update after checkpoint restoration. Every
rank participates in model collectives and checkpoint calls.

To include the pretrained perceptual graph, supply both
`--perceptual-backbone models/vgg16-397923af.pth` and
`--perceptual-calibration models/vgg_lpips.pth`. The test uses an explicit range
adapter; it does not download weights or establish a dataset-specific quality score.

## Real-resource integration

```bash
python examples/validate_medical.py \
  --data datasets/Task04_Hippocampus --text-encoder models/biomedbert \
  --vq-config configs/vq_small.json --output results/medical.json
```

This checks an extracted MSD task, labels, unequal-length biomedical text, model
updates, guided sampling and unconditional sampling. For a longer experiment, use
the training guide and preserve the partition, preprocessing, configuration and
random seed. Training loss alone does not establish generative quality.

## Distribution checks

Build from a clean copy of the source tree and inspect both artifacts:

```bash
python -m build --outdir ../dist
twine check ../dist/*
```

Install the wheel outside the checkout and exercise import, model save/load and
sampling. Verify that artifacts contain no datasets, model weights, local paths,
cache directories or development-only output. These checks are distinct from
numerical model tests.
