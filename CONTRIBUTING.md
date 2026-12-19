# Contributing

Install the development tools and the optional integrations you will exercise:

```bash
pip install -e '.[dev,medical,text,perceptual]'
ruff check .
ruff format --check .
pytest -q
python -m build
```

Keep optional dependencies out of the core import path. Public components should
document tensor shapes, geometry, masks, latent scaling and persistence behavior.
Use structural contracts for interchangeable components and keep method-specific
optimization inside its system.

Tests should assert numerical or execution invariants: gradients, codebook updates,
frozen state, solver accuracy, distributed agreement and resume behavior. Changes
to gradient boundaries, precision or update ordering need corresponding regression
coverage. See [testing](docs/testing.md) for distributed and real-resource checks.

Inference weights use safetensors and JSON configuration. Training state remains a
separate format. Do not commit data, model weights, environment directories, generated
figures or machine-specific paths. Build artifacts belong outside the source tree.
