# Architecture

Med-LDM-Core separates representation learning, generative objectives, numerical
integration and execution policy. Components communicate through tensor contracts.

## Component boundaries

```text
medical image → latent encoder → quantizer → normalized latent
                                               ↓
text → token embeddings + mask → velocity network ← training path
                                      ↓
                                ODE integration
                                      ↓
                          inverse scaling → decoder
```

`models` owns parameterized networks and representation mechanics. `conditioning`
produces token embeddings and masks. `objectives` constructs training examples and
losses, while `solvers` integrates velocity callables. `pipelines` composes inference.

`systems` owns optimization order and graph boundaries. The GAN system performs a
generator update, generator EMA update, then discriminator update. The flow system
extracts frozen latents under no-grad and trains through the velocity DDP wrapper.
Runtime utilities manage execution without inserting callbacks inside these sequences.

## Contracts

- Image and latent tensors: `[B,C,D,H,W]`.
- Conditioning: floating `[B,L,E]` embeddings and boolean `[B,L]` keep masks.
- Velocity: `(sample, time, conditioning=None) → sample-shaped tensor`.
- Latent representation: `encode`, `quantize`, `decode`, `latent_channels` and
  `spatial_factor`. Continuous adapters implement identity quantization.
- Normalization: `z_normalized = z * scale + shift`, inverted once before decode.

Spatial tensor axes are voxel axes. Anatomical directions and physical coordinates
are described by the affine, not inferred from axis labels.

## Persistence

Inference exports pair a JSON constructor configuration with safetensors weights.
Pipeline manifests identify components through explicit classes. Loaders do not
import executable classes named by untrusted configuration.

Training checkpoints are separate. They preserve model and optimizer state, EMA,
precision, progress and rank-specific RNG. The application owns data iteration and
any custom scheduler or augmentation state.

## Extension points

A new backbone implements the velocity contract. A different autoencoder implements
the latent contract or uses an adapter. A new training path supplies its objective.
A new optimization paradigm receives its own system when its gradient boundaries
or optimizer sequence differ. These changes do not require modifying medical IO
or numerical solvers.
