# Extending the library

## A different latent model

An external model does not need to inherit a package base class. Implement the
`LatentAutoencoder` protocol directly, or adapt tensor-valued encode/decode methods:

```python
from medldm.models.adapters import ContinuousLatentAdapter, FrozenLatentAdapter

adapter = ContinuousLatentAdapter(
    external_vae, latent_channels=8, spatial_factor=(4, 8, 8),
    encode_fn=lambda model, x: model.encode(x).latent_dist.mode(),
    decode_fn=lambda model, z: model.decode(z).sample,
)
frozen = FrozenLatentAdapter(adapter)
```

Posterior mode versus sampling is an explicit application choice. Continuous models
use identity quantization and zero commitment loss. Flow training sees the same
protocol regardless of the source of its latents. The frozen adapter owns eval and
parameter flags; the flow system owns no-grad. For joint fine-tuning, create a
separate method system with the intended optimization graph.

## A different velocity network

Implement `forward(sample, time, conditioning=None) -> velocity` with output shape
equal to input. `conditioning` carries tokens and a keep mask. The standard flow
system's conditional dropout also calls `null_conditioning(batch, length)`; implement
that method when using conditional training. An unconditional network needs only
the forward contract. A DiT backbone can replace the U-Net without changing the ODE
solver, objective, latent model or inference composition.

For DDP, every trainable parameter must participate in every forward graph when
using `find_unused_parameters=False`. The supplied U-Net keeps its null token in
the graph even in fully conditional batches. Merely adding an unused parameter
for a future branch violates that assumption.

## A new training method

A system owns its optimizers, backward boundaries, distributed forward calls, EMA
timing and state dictionary. A reconstruction VAE can use a single-optimizer system
while sharing runtime utilities with adversarial methods. Gradient accumulation
in GAN training requires method-specific handling of adaptive probes and update
ordering; the supplied system performs one complete update sequence per step.

## Optional perceptual losses

`MultiviewPerceptualLoss` accepts a frozen 2D distance network. It evaluates views
separately, supporting noncubic volumes, and chunks the slice batch. Non-reentrant
activation checkpointing bounds retained distance-network activations. Full-axis
coverage and bounded slice sampling are distinct numerical policies; choose one.
The default samples four evenly spaced slices per axis. Select full-axis coverage
explicitly when its memory cost and numerical policy suit the experiment.

The LPIPS factory requires a complete local model state unless downloads are
explicitly allowed. Standard separately stored torchvision VGG16 and LPIPS head
weights can be loaded entirely offline:

```python
from medldm.objectives.perceptual import MultiviewPerceptualLoss

perceptual = MultiviewPerceptualLoss.from_vgg_weights(
    "models/vgg16-397923af.pth", "models/vgg_lpips.pth",
    slices_per_axis=4, chunk_size=8, recompute=True,
)
```

Every required feature tensor and calibrated head is checked; classifier weights
are unused. No weight path is stored in module configuration. Do not pass MRI
z-scores directly to a perceptual model expecting [-1,1]; write an explicit range
adapter for the scientific preprocessing choice, then pass the module to
`VQGANSystem(..., perceptual=adapter, perceptual_weight=...)`.

## Serialization

`ModelSerializationMixin` saves JSON constructor configuration plus safetensors.
This is optional for external components during training/inference. To export a
custom component, implement equivalent local save/load methods and supply the
class explicitly through `component_classes` when loading a pipeline. Adapter
closures are application code and are not serialized. Export the underlying
serializable model with an explicit adapter reconstruction policy instead.

Training checkpoints are separate, versioned, weights-only PyTorch files. Resume
loads strict state dictionaries and verifies method/model configuration. LR
schedulers or custom augmentation state belong to the application; extend the
system state when introducing them. Portable inference weights do not include
optimizers, local data paths or Python object pickles.
