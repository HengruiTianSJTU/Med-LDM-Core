# Public API reference

## Contracts (`medldm.contracts`)

| Object | Contract |
| --- | --- |
| `Conditioning(tokens, mask)` | Floating token embeddings `[B,L,E]`; boolean keep mask `[B,L]`; at least one token per sequence |
| `LatentAutoencoder` | Structural protocol: `encode`, `quantize`, `decode`, `latent_channels`, `spatial_factor` |
| `VelocityModel` | Callable `(sample, time, conditioning=None)` returning sample-shaped velocity |
| `LatentScaling(scale=1, shift=0)` | Normalize `z*scale+shift`, inverse `(z-shift)/scale`; finite positive scale |

## Models (`medldm.models`)

`VelocityUNet3D` takes channel counts, `channel_mult`, `num_res_blocks`,
`context_dim`, `attention_levels`, `attention_heads`, and dropout. The deepest level
must use token attention. It supports odd spatial dimensions. Its learned
`null_conditioning(batch, length=1)` participates in the same attention pathway.

`VQAutoencoder3D` takes `in_channels`, `out_channels`, `channels`,
`num_res_blocks`, `latent_channels`, `num_embeddings`, `commitment_weight`,
`codebook_decay`, `distance_chunk_size`, and `output_activation`.
Each channel stage reduces spatial dimensions by two; input sizes must be divisible
by `2 ** len(channels)`. The decoder uses nearest-neighbor upsampling and spatial
convolutions. `output_activation` is `identity` or `tanh`, applied after the output
convolution.

`forward(images)` returns `(reconstruction, commitment_loss)`. `encode` returns
continuous features; `quantize` returns `(quantized, commitment_loss, info)`, where
`info["indices"]` is `[B,D,H,W]`; `decode` consumes decoder-space latents directly.
`get_last_layer()` exposes the output weight for adaptive adversarial probes.

`VectorQuantizer` accepts codebook size, embedding dimension, commitment weight,
EMA decay and distance chunk size. It reads embeddings before updating EMA and
reduces assignment counts/sums across ranks during training. Evaluation is immutable.

`medldm.models.discriminator.PatchDiscriminator3D` takes `in_channels`,
`base_channels`, and `num_layers`. GroupNorm avoids coupling real/fake examples via
running batch statistics across samples.

`medldm.models.adapters.FrozenLatentAdapter` freezes parameters and eval mode.
`ContinuousLatentAdapter` supplies identity quantization for external continuous
autoencoders. Both preserve input autograd; callers define no-grad boundaries.

Serializable models expose `save_pretrained(directory)` and
`from_pretrained(directory, device="cpu", dtype=None)`. Exports are strict JSON plus
safetensors. Imported pretrained models default to eval mode.

## Objectives and solvers

`RectifiedFlowObjective(time_sampling="logit_normal", loc=0, std=1, scaling=...)`
prepares `FlowBatch(sample, time, target)` with optional explicit noise/time or a
generator. `loss(prediction, batch)` computes FP32 MSE. There is no hidden model
invocation or latent normalization outside the supplied scaling object.

`medldm.objectives.adversarial.adaptive_weight` computes the detached ratio of
reconstruction and adversarial gradients at the output layer. No graph error is
silently converted into a zero adversarial weight.

`ODESolver(num_steps=50, method="heun")` exposes
`integrate(velocity_callable, initial, callback=None)`. The callback receives the
completed step number (one-based) and current tensor. Integration starts from a
clone of the supplied noise and spans `[0,1]`. Heun evaluates the endpoint at every
step, including the last step.

## Optimization systems

`VQGANSystem(generator, discriminator, optimizer_g, optimizer_d, ...)` accepts
independently wrapped models, optional generator EMA, precision, perceptual module,
loss weights, warmup and hinge/logistic discriminator loss. `training_step(images)`
performs the atomic G → EMA → D sequence and returns detached numeric metrics.
Adaptive VQGAN supports FP32 and BF16. Batch-statistic discriminator semantics are
outside this system's guarantees; use per-sample normalization.

`FlowMatchingSystem(velocity, latent_model, optimizer, ...)` accepts a frozen latent
adapter, objective, EMA, precision and conditioning dropout. `training_step(images,
conditioning=None)` extracts quantized latents under no-grad, prepares flow targets,
calls the trainable wrapper, and updates the velocity EMA after accepted steps.
Precomputed conditioning must be detached. Joint text training is a separate method.

Both systems implement `state_dict` / `load_state_dict`, track attempted
`global_step`, and report whether each optimizer update was accepted. Gradient
clipping is controlled by `Precision(device, mode, max_grad_norm)`; FP16 uses a
GradScaler for flow. No scheduler or optimizer is constructed implicitly.

## Runtime and persistence

`DistributedContext.initialize(device=None)` reads torchrun rank variables,
selects NCCL on CUDA and Gloo on CPU, and initializes only when necessary. `wrap`
uses DDP with `find_unused_parameters=False`; `sampler` constructs explicit
per-rank sampling. `mean` is collective. The context closes only groups it created.

`EMA(model, decay)` owns a frozen eval shadow. Trainable parameters are averaged;
nontrainable parameters and buffers are copied. Decay and update count are saved.

`save_checkpoint(path, system, progress={...})` is collective and atomically
replaces the destination on rank zero. `load_checkpoint` verifies topology and
configuration and returns caller progress. RNG states cover Python, NumPy, CPU
torch and CUDA. Save at completed-step boundaries. Each rank must have access to
the saved file. Arbitrary Python objects are not supported in progress dictionaries.

## Inference

`LatentFlowPipeline(autoencoder, velocity, solver, scaling)` returns
`PipelineOutput(images, latents)`. Forward takes a latent `shape`, optional positive
and negative conditioning, guidance scale, generator or explicit noise, and callback.
Negative and positive contexts can have different token lengths. With absent
conditioning, use guidance scale 1. Pipeline execution temporarily selects eval and
restores original component modes even on error. It does not cast output intensities
or infer a medical coordinate grid.

## Medical IO and text

See [quickstart](quickstart.md) for `MSDDataset`, `VolumePreprocessor`,
`split_cases`, `collate_volumes`, `save_nifti` and `BiomedBERTEncoder`.
`estimate_latent_scaling` is a single-process streaming calibration utility requiring
a frozen latent adapter and an iterable of training image batches.
