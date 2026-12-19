# Numerical semantics

## Vector quantization

The codebook uses FP32 nearest-neighbor distances in bounded voxel chunks. Assignment
statistics use index accumulation rather than a dense one-hot matrix. Selected
embeddings are read before the current EMA update, so reconstruction and commitment
loss refer to the same codebook snapshot.

The straight-through estimator passes the reconstruction gradient to the encoder.
The codebook is a frozen parameter updated from EMA counts and sums. Statistics
have unit pseudocount initialization; globally unused entries retain their current
embedding. During distributed training every rank reduces counts and sums. Eval
mode disables updates, including when used through a frozen latent adapter.

## GAN optimization

The generator loss combines weighted image reconstruction, optional perceptual
distance, commitment loss and an adaptive adversarial term. The adaptive multiplier
is the detached, clipped ratio of reconstruction and adversarial gradient norms at
the decoder output weight. Gradient probes retain the graph until final backward.
Graph errors raise rather than silently disabling adversarial training.

Discriminator parameters are frozen during generator optimization while the gradient
through reconstructed images remains active. After an accepted generator step,
generator EMA is updated immediately. Detached real and reconstructed images then
enter one discriminator DDP forward. The supplied discriminator uses GroupNorm;
batch-statistic discriminator behavior requires a method-specific implementation.

The warmup factor keeps the same graph structure while setting the adversarial
contribution to zero. Adaptive GAN supports FP32 and BF16. FP16 requires separate
handling of adaptive-probe scaling and is rejected by this system.

## Flow and guidance

Noise is at time zero and normalized data at time one. The target velocity is the
normalized data minus noise. Conditional dropout substitutes learned null tokens
per example, with a valid mask. The null parameter participates in all forward graphs
to satisfy DDP used-parameter assumptions.

Latent extraction belongs to the system's no-grad boundary. Adapters enforce frozen
parameters and eval mode without suppressing gradients with respect to their inputs.
Precomputed text conditioning is detached; joint text optimization needs its own
optimizer/distributed policy.

Euler and Heun always follow the selected algorithm. Heun evaluates both slopes at
every step. Guidance combines conditional and unconditional velocities before
integration. Scaling is inverted exactly once before decoding.

## EMA and continuation

EMA averages trainable parameters and copies frozen parameters and buffers. Thus
the codebook and its statistics stay consistent in the shadow model. Checkpoints
include EMA decay and update count, optimizer/scaler state and per-rank RNG.

All ranks checkpoint at the same completed-step boundary. Rank zero atomically
replaces the saved file; save errors propagate to other ranks. Exact continuation
requires the same world size, configuration and application-managed data state.
Random augmentation workers and prefetched queues require additional application
state. Cross-hardware or cross-version bitwise identity is not guaranteed.

## Perceptual loss

Multiview evaluation selects explicit slices from three axes. Views are evaluated
separately, so noncubic volumes need no distortion or resizing. Activation
recomputation can bound retained feature-network memory. Full-axis coverage and
bounded slice selection are different policies and must be chosen explicitly.

LPIPS requires its feature backbone and calibrated heads. Offline loaders reject
missing tensors. Inputs must use the perceptual network's expected intensity range;
MRI z-scores require an explicit application-level range adapter.
