# Training on a Colab T4 from VS Code

[← README](../README.md) · Last modification: 13/12/2026

`usefull_notebooks/run_on_colab.ipynb` lives in the local repo, but every
cell runs on a Colab server through the VS Code Colab extension. Data,
code and environment are prepared on the server's local disk; only the
results come back, through Google Drive:

```
Google Drive ─ dataset (feature/, label/) ──copy──►  Colab server (T4)
GitHub ─ REPO_URL @ BRANCH ─────────────clone──►  /content/FedCircuitNet ─ train_aim.py / test_aim.py
                                                     │  .aim/ + work_dirs/
Google Drive ◄── fedcircuitnet_runs/latest.tgz ◄─────┘
     │
     └──► local repo: tar xzf latest.tgz && aim up
```

## Requirements

- **The preprocessed dataset on Google Drive.** A folder holding `feature/`
  and `label/` (e.g. `MyDrive/drc_trainset_cn28/DRC/feature` and
  `.../DRC/label`), or a `.tar` / `.tar.gz` / `.tgz` / `.zip` of them.
  - The `.npy` files must be named `<filename>.npy` after the metadata CSVs.
  - The two folders must stay siblings (see [train_test.md](train_test.md#data)).
- **A Google account with access to that Drive.** The mount cell asks you to
  sign in.
- **VS Code** with the **Jupyter** and **Google Colab** (`google.colab`)
  extensions.
- **A T4 Colab server.** On the free tier, T4 availability isn't
  guaranteed.
- **Configs pushed to GitHub.** The notebook clones `REPO_URL` at `BRANCH`,
  so config changes must be committed and pushed to a branch or fork first;
  local-only edits never reach the server.
  - Alternative: Explorer → right-click the repo folder → *Upload to Colab*.
    A `/content/FedCircuitNet` without `.git` is used as-is.

## 1. Connect to a T4

The extension has no setting for the accelerator; it's chosen when a server
is created. In the notebook's kernel picker:

`Select Kernel` → `Colab` → `New Colab Server` → *Select a variant*: **GPU**
→ *Select an accelerator*: **T4** → machine shape: **Standard** → runtime
version: any → alias (e.g. `fedcircuitnet-t4`).

- **Any runtime version works.** Training runs in its own Python 3.11 venv,
  not in the kernel's Python.
- **Reconnecting.** `Auto Connect` reuses the most recently created server.
- **Wrong GPU.** The GPU cell stops the notebook on anything but a T4.

## 2. Set the parameters (first code cell)

| Parameter | Example | Meaning |
|---|---|---|
| `TRAIN_CFG`, `TEST_CFG` | `fedavg_train_feature_hierarchical_groupnorm` | Config pair to run (names without `.yaml`) |
| `TRAIN_OVERRIDES`, `TEST_OVERRIDES` | `["runtime.seed=0"]` | Extra Hydra overrides ([config_guide.md](config_guide.md)) |
| `SMOKE` | `True` / `False` | `True`: `SMOKE_ROUNDS`-round timing run in its own Aim experiment (`fedavg_drc_smoke`), no test. `False`: the real run |
| `RUN_TAG` | `colab_t4` | Aim tag added to the real train and test runs |
| `DRIVE_DATA` | `/content/drive/MyDrive/drc_trainset_cn28/DRC` | Dataset folder or archive on the Drive mount |
| `RUNS_DIR` | `/content/drive/MyDrive/fedcircuitnet_runs` | Where exports are written |
| `SPLIT_CSVS` | `files/train_N28.csv`, `files/test_N28.csv` | Only the samples listed here are copied |
| `REPO_URL`, `BRANCH` | `.../FedCircuitNet.git`, `colab_test_configs` | Code to clone |
| `REQUIRE_T4` | `True` | Refuse any other GPU |

**Config folder.** `train_aim.py` / `test_aim.py` look the names up in
their default config folder. On branch `colab_test_configs` that's
`colab_config/`, which holds Colab variants (`runtime.gpu: -1`, 10
clients). The notebook's pairing check and smoke-run estimate read
`config/<name>.yaml`, so keep a same-named file there when the configs
live elsewhere.

## 3. Run

1. **Smoke run first.** With `SMOKE = True`, run all cells. It trains for
   3 rounds and prints the per-round time plus an estimate for the full run.
2. **Real run.** Set `SMOKE = False` and run all again. On the same server,
   the environment, data and restore cells skip work already done.
3. **Export.** When train and test have finished, the export cell writes
   the results to Drive. Run the last cell (`drive.flush_and_unmount()`)
   before removing the server, so the upload completes.

**Measured on a T4.** The feature-hierarchical GroupNorm config (10 clients
per round × 20 steps × batch 8) ran at **≈34 s per round**, which projects to
**≈1.9 h for 200 rounds**. On top of that come the environment build (a few minutes) and the
first data copy, whose progress and ETA the data cell prints.

## What each cell does

| Cell | Action |
|---|---|
| Parameters / Helpers | Settings; `run()` streams subprocess output into the notebook and thins tqdm lines to one every 2 min |
| GPU check | Stops unless the server has a (T4) GPU; prints free disk space |
| Drive | `drive.mount("/content/drive")` |
| Code | `git clone` (or `git pull --ff-only`) into `/content/FedCircuitNet`; checks that the test config loads the checkpoint the train config writes |
| Environment | Python 3.11 venv at `/content/venv`: `requirements.txt` + torch 2.11.0 (cu126) + the overrides from [environment.md](environment.md); checks that torch runs a convolution on the GPU |
| Data | Copies the `SPLIT_CSVS` samples from Drive to `/content/data` (16 parallel copies, skips files already copied), or extracts the archive; verifies every sample and prints one sample's shape and dtype |
| Restore | Once per server, unpacks `RUNS_DIR/latest.tgz` so runs from all sessions build up in one Aim repo |
| Train | `train_aim.py` with the data paths overridden; full log in `work_dirs/colab_logs/` |
| Test | `test_aim.py` (skipped in smoke mode); prints ROC-AUC / PR-AUC |
| Export | `tar` of `.aim/` + `work_dirs/` (without `test_result/`) to `/content/exports/`, then to `RUNS_DIR` as a dated file and as `latest.tgz` |
| Flush | `drive.flush_and_unmount()` |

The data, venv, code and Aim repo all stay on the server's local disk. Aim's
database and ~320k random `.npy` reads per run are too slow, or unsafe, on
the Drive mount.

## 4. View the results locally

1. Download `RUNS_DIR/latest.tgz` from Drive, or from the Colab activity
   bar → server → `/content/exports/` → right-click → *Download*.
2. Once: create the local environment ([environment.md](environment.md)).
   It must use the same Aim version as the server (3.19.2).
3. Each time, from the repo root:

   ```bash
   rm -rf .aim && tar xzf ~/Downloads/latest.tgz   # .aim/ + work_dirs/, both gitignored
   .venv/bin/aim up                                 # http://127.0.0.1:43800
   ```

Every export contains all runs so far (restored + new), so replacing `.aim/`
loses nothing. ROC-AUC / PR-AUC aren't stored in Aim: recompute them with
`utils.metrics.roc_prc("work_dirs/<scheme>")` from the repo root.

## Limitations and troubleshooting

- **No resume.** Everything on the server is lost on disconnect, and
  `train_aim.py` can't continue from a checkpoint. A cut-off run restarts
  from round 0. Run the export cell even after a failed run to keep its
  partial curves.
- **Colab limits.** Free sessions last at most ~12 h and disconnect when
  idle. Check the smoke estimate against that before starting.
- **"This server has '…', not a T4".** Run *Colab: Remove Server* from the
  command palette, then create a new GPU → T4 server.
- **`Invalid device string: 'cuda:-1'`.** The clone predates the
  `runtime.gpu: -1` support in `utils/device.py`. Pull the latest code, or
  use `runtime.gpu: 0`.
- **"N files missing on Drive".** The Drive file names must match
  `<filename>.npy` from the CSVs, inside `feature/` and `label/`.
- **"not enough free space on /content".** The dataset doesn't fit next to
  the venv. Shrink `SPLIT_CSVS` (archives are extracted in full, so
  compressing doesn't help).
