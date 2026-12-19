# SPDX-License-Identifier: Apache-2.0
"""Reconstruction evaluation, training-only latent calibration and sample preview.

Reports reconstruction errors on the saved validation split. Generated images are
visual diagnostics only; this script does not compute a generative quality score.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from medldm.conditioning import BiomedBERTEncoder
from medldm.contracts import LatentScaling
from medldm.data import MSDDataset, VolumePreprocessor, collate_volumes, save_nifti
from medldm.data.statistics import estimate_latent_scaling
from medldm.models import VelocityUNet3D
from medldm.models.adapters import FrozenLatentAdapter
from medldm.models.vq import VQAutoencoder3D
from medldm.pipelines import LatentFlowPipeline
from medldm.runtime.checkpoint import seed_everything
from medldm.solvers import ODESolver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--autoencoder", type=Path)
    model.add_argument("--random-vq-config", type=Path)
    parser.add_argument("--velocity", type=Path)
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument(
        "--prompt", default="T1-weighted magnetic resonance image of the hippocampus."
    )
    parser.add_argument("--shape", type=int, nargs=3, default=(48, 64, 48))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--latent-scale", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(42)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.autoencoder:
        autoencoder = VQAutoencoder3D.from_pretrained(args.autoencoder, device=device)
    else:
        autoencoder = (
            VQAutoencoder3D(**json.loads(args.random_vq_config.read_text())).to(device).eval()
        )
    split = json.loads(args.split.read_text())
    transform = VolumePreprocessor(tuple(args.shape))
    validation = MSDDataset(args.data, records=split["validation"], transform=transform)
    errors, foreground_errors = [], []
    shown = []
    with torch.no_grad():
        for index in range(len(validation)):
            case = validation[index]
            image = case["image"].unsqueeze(0).to(device)
            reconstructed, _ = autoencoder(image)
            errors.append(float((reconstructed - image).abs().mean()))
            foreground = image != 0
            foreground_errors.append(float((reconstructed - image).abs()[foreground].mean()))
            if len(shown) < 3:
                shown.append((image[0, 0].cpu(), reconstructed[0, 0].cpu()))
        if args.calibrate:
            training = MSDDataset(args.data, records=split["training"], transform=transform)
            loader = DataLoader(training, batch_size=2, collate_fn=collate_volumes)
            scaling = estimate_latent_scaling(
                FrozenLatentAdapter(autoencoder),
                (batch["image"] for batch in loader),
                device=device,
            )
            (args.output / "latent_scaling.json").write_text(json.dumps(asdict(scaling), indent=2))
    metrics = {
        "validation_cases": len(validation),
        "mae": float(np.mean(errors)),
        "foreground_mae": float(np.mean(foreground_errors)),
        "per_case_mae": errors,
        "seed": 42,
        "note": "Small-data reconstruction diagnostics; no generative quality claim.",
    }
    generated = None
    if args.velocity:
        velocity = VelocityUNet3D.from_pretrained(args.velocity, device=device)
        context = None
        if args.text_encoder:
            text = BiomedBERTEncoder.from_pretrained(args.text_encoder, local_files_only=True).to(
                device
            )
            context = text([args.prompt] * 3)
            del text
        latent_shape = (
            3,
            autoencoder.latent_channels,
            *(size // factor for size, factor in zip(args.shape, autoencoder.spatial_factor)),
        )
        pipeline = LatentFlowPipeline(
            autoencoder, velocity, ODESolver(args.steps), LatentScaling(args.latent_scale)
        )
        output = pipeline(
            latent_shape,
            conditioning=context,
            generator=torch.Generator(device=device).manual_seed(42),
        )
        generated = output.images[:, 0].cpu()
        metrics["generated_finite"] = bool(torch.isfinite(generated).all())
        metrics["generated_mean"] = float(generated.mean())
        metrics["generated_std"] = float(generated.std())
        metrics["sampling_steps"] = args.steps
        metrics["guidance_scale"] = 1.0
        # Synthetic local coordinate grid; not copied from an individual patient's scan.
        for index, volume in enumerate(generated):
            save_nifti(volume, np.eye(4), args.output / f"generated_{index:02d}.nii.gz")
    _plot(shown, generated, args.output / "preview.png")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


def _plot(shown, generated, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(shown) + (len(generated) if generated is not None else 0)
    figure, axes = plt.subplots(rows, 6, figsize=(12, rows * 2), squeeze=False)
    for row, (image, reconstruction) in enumerate(shown):
        for axis in range(3):
            position = image.shape[axis] // 2
            for col, volume in ((axis, image), (axis + 3, reconstruction)):
                axes[row, col].imshow(
                    volume.select(axis, position).T, cmap="gray", vmin=-2, vmax=3, origin="lower"
                )
                axes[row, col].set_title(
                    ("Reference" if col < 3 else "Reconstruction") + f" axis {axis}", fontsize=8
                )
    if generated is not None:
        for index, volume in enumerate(generated):
            row = len(shown) + index
            for axis in range(3):
                axes[row, axis].imshow(
                    volume.select(axis, volume.shape[axis] // 2).T,
                    cmap="gray",
                    vmin=-2,
                    vmax=3,
                    origin="lower",
                )
                axes[row, axis].set_title(f"Generated {index} axis {axis}", fontsize=8)
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle("Small-data engineering experiment — fixed intensity display", fontsize=12)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
