# Environment

[← README](../README.md)

FedCircuitNet runs on **Python 3.11**. The recipe on this page was verified on
13/12/2026 on macOS (Apple Silicon, CPU) and on a Colab T4 runtime.

## Why Python 3.11

- `aim==3.19.2` (pinned) ships wheels only up to Python 3.11, and no Aim
  release ships wheels for Python 3.13 or later. Colab's default runtime is
  Python 3.13, which is why the Colab notebook builds its own 3.11 venv.
- `hydra-core==1.3.2` (pinned) crashes on Python 3.14's `argparse` at
  `@hydra.main`.
- Every machine that writes or reads the Aim repo (`.aim/`) should run the
  same Aim version. Runs trained on Colab are viewed locally (see
  [colab.md](colab.md)), so both sides use this same recipe.

## Install

`requirements.txt` does not install as-is next to a recent torch, and
`torch` itself is not listed in it (the right wheel depends on the GPU). Install
both with [uv](https://docs.astral.sh/uv/) and three version overrides:

```bash
# uv, if missing: curl -LsSf https://astral.sh/uv/install.sh | sh
printf 'typing-extensions>=4.10\nscikit-image==0.20.0\npsutil>=5.9.8\n' > /tmp/overrides.txt
uv venv --python 3.11 .venv

# Linux + NVIDIA GPU (pick the backend in "Torch on CUDA" below)
uv pip install --python .venv/bin/python -r requirements.txt torch==2.11.0 \
    --override /tmp/overrides.txt --torch-backend cu126

# macOS / CPU only: same command without --torch-backend
uv pip install --python .venv/bin/python -r requirements.txt torch==2.11.0 \
    --override /tmp/overrides.txt

source .venv/bin/activate
```

uv downloads Python 3.11 itself if it isn't installed.

### The three overrides

| Override | Pinned | Why |
|---|---|---|
| `typing-extensions>=4.10` | 4.3.0 | Recent torch releases require ≥ 4.10, so the pin can't be satisfied together with torch. |
| `scikit-image==0.20.0` | 0.19.3 | 0.19.3 has no Python 3.11 wheel and must be compiled; on Apple Silicon the build comes out x86_64 and fails to import. `utils/metrics.py` only uses `mean_squared_error` and `normalized_root_mse`, whose source is identical in 0.20.0. |
| `psutil>=5.9.8` | 5.9.1 | 5.9.1 has no Apple Silicon wheel, and Aim imports psutil. |

Every other package installs exactly as pinned.

### Verified versions

| Package | Version |
|---|---|
| Python | 3.11 |
| torch | 2.11.0 |
| numpy | 1.23.2 |
| aim | 3.19.2 |
| hydra-core | 1.3.2 |
| scipy | 1.11.4 |
| scikit-learn | 1.4.2 |
| scikit-image | 0.20.0 |

Even though torch 2.11 is built against NumPy 2, `torch.from_numpy` works with the pinned numpy 1.23.2.

## Torch on CUDA

Choose the CUDA build with `--torch-backend`. Each build includes kernels for
the GPU architectures below (from PyTorch's `release/2.11` build script):

| Backend | GPU architectures | Driver |
|---|---|---|
| `cu126` | sm_50 – sm_90 (Maxwell → Hopper) | any CUDA 12 driver (≥ 525.60.13) |
| `cu128` | sm_75 – sm_120 (Turing → Blackwell) | any CUDA 12 driver |
| `cu130` | sm_75 – sm_120 (Turing → Blackwell) | CUDA 13 driver (≥ 580) |

- **`cu126` is the safe default.** It runs on the oldest drivers, and it's
  what the Colab notebook uses.
- **The T4 (sm_75) is covered by all three builds.** Use `cu128` / `cu130`
  only for Blackwell GPUs.
- **`--torch-backend auto`** picks the build from the installed driver.

Check the install on the GPU machine:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
```

`torch.cuda.is_available()` must be `True`, and the device's `sm_XY`
(capability `(X, Y)`) must appear in the arch list.

Notes:

- **Only CPU and CUDA devices are supported.** `utils/device.py` selects
  `cpu` when `runtime.cpu: true` and `cuda` otherwise; Apple's MPS backend
  isn't used. On a Mac, train with `runtime.cpu=true`.
- **fp32 only.** Training runs in fp32, so GPUs without bf16 / TF32 (such as
  the T4) need no special handling.
- **Checkpoints load under torch ≥ 2.6.** They are plain
  `{"state_dict", "round"}` dicts of tensors, which `torch.load`'s default
  `weights_only=True` accepts.
