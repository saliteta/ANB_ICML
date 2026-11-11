# kanshader

A fixed mesh, a field of 2D Gaussian disks on the mesh surface, a KAN deferred specular shader, and adaptively allocated environment maps, trained against Blender / NeRF-synthetic style scenes.

```
constants / config  <-  data  <-  geometry  <-  render  <-  shading  <-  scene
                                                                      <-  train / eval  <-  cli
```

- `constants.py`: the **structural** definition of the method (tessellation, weld/normal policy, KAN architecture, env-map rules). It is frozen in code. Changing it makes the run a different method.
- `config.py`: the **tunable** numbers (paths, capacity, env budget, learning rates, schedule, eval knobs). They come from one YAML file plus `key=value` overrides.

## Installation

Tested on Linux/WSL2 with an RTX 4090 (driver with CUDA 13.x support), conda, and system `gcc` 11.

| Component   | Version tested                   |
|-------------|----------------------------------|
| Python      | 3.11                             |
| PyTorch     | 2.14.0 (cu130) + Triton 3.8.0    |
| CUDA (nvcc) | 13.0, from conda. Only needed to build nvdiffrast |
| nvdiffrast  | 0.4.0, built from source         |

```bash
# 1. Environment + PyTorch (the default Linux wheel bundles CUDA 13.0 and Triton)
conda create -y -n kanshader python=3.11
conda activate kanshader
pip install torch torchvision

# 2. CUDA compiler + headers that match torch's CUDA version (for building nvdiffrast).
#    No system-wide CUDA toolkit is required.
conda install -y -c nvidia cuda-version=13.0 cuda-nvcc cuda-cudart-dev cuda-cccl \
    libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev

# 3. nvdiffrast. Conda keeps the CUDA headers under targets/x86_64-linux, so point the compiler there.
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
export LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib
export TORCH_CUDA_ARCH_LIST="8.9"        # 8.9 = RTX 40xx; set to your GPU's compute capability
pip install ninja
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git

# 4. This repo (editable) + remaining deps. The `partgraph` extra pulls in coacd.
pip install -e ".[partgraph]"
```

If you use a different torch CUDA build, match `cuda-version=` in step 2 to `python -c "import torch; print(torch.version.cuda)"`.

### Verify

```bash
kanshader --help
python -c "import torch, nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print(torch.cuda.get_device_name(0))"
```

### Package layout note

The code imports itself as `kanshader.*`, but the repository root *is* the package. There is no `kanshader/` subdirectory. `pyproject.toml` maps the package name onto the root (`package-dir = {"kanshader" = "."}`), so use the editable install above rather than running scripts from the repo directly.

## Usage

The CLI has three commands: `partgraph`, `train` and `eval`.

### 1. Data

- **Mesh**: a `.ply` file with positions, plus optional uv, vertex normals and vertex colours. Triangle-soup exports are welded, and normals are baked automatically if the file has none.
- **Albedo** (optional): an 8-bit texture. Without it, diffuse colour is initialised from vertex colours.
- **Scene directory**: Blender/NeRF-synthetic format, i.e. `transforms_train.json`, `transforms_test.json` (with `camera_angle_x`) and the images they reference.

### 2. Part graph (once per mesh)

Training requires a CoACD part graph, which the adaptive env-map allocator uses:

```bash
kanshader partgraph /data/toaster/mesh.ply /data/toaster/partgraph.pkl        # threshold defaults to 0.10
```

### 3. Train

```bash
kanshader train --config my_scene.yaml \
    paths.mesh=/data/toaster/mesh.ply \
    paths.scene_dir=/data/toaster \
    paths.partgraph=/data/toaster/partgraph.pkl \
    paths.out_dir=output/toaster
```

Settings are resolved in this order, with later layers overriding earlier ones: dataclass defaults in `config.py`, then the `--config` YAML, then `key=value` overrides. The YAML may be partial. A minimal one:

```yaml
paths:
  mesh: /data/toaster/mesh.ply
  scene_dir: /data/toaster
  partgraph: /data/toaster/partgraph.pkl
  out_dir: output/toaster
  white_bg: false        # true only for RGB-on-white GT without alpha (e.g. Ref-NeRF ball)
```

> **Note:** when `--config` is omitted, `config.py` looks for `configs/default.yaml` in the directory *above* the repository. That file is not shipped, so **always pass `--config`**.

Key tunables (defaults are the values behind the reported results):

| Key | Default | Meaning |
|---|---|---|
| `capacity.n_disks` | 1,000,000 | Number of surface disks. Also sets tessellation density |
| `capacity.kmax` | 16 | Candidate disks blended per fragment |
| `env.res` / `env.channels` | 64 / 16 | Env map height (width = 2×) / latent channels |
| `env.max_maps` / `env.interval` | 5 / 5000 | Env-map budget / steps between allocations |
| `optim.steps` / `optim.accum_views` | 30000 / 8 | Rendered views / views per optimizer step |
| `optim.ssim_lambda` | 0.2 | `loss = lerp(L1, 1-SSIM, λ)` |
| `eval.eval_every` / `eval.eval_ssaa` | 5000 / 1 | In-training eval cadence / supersampling |
| `paths.gpu` | 0 | Applied as `CUDA_VISIBLE_DEVICES` (a value already set in the shell wins) |

A run directory contains the resolved `config.yaml` (the ground truth for that run), `trained_field.pt`, `trained_field_best.pt`, `adaptive_env.npy` and `renders/`.

### 4. Evaluate

```bash
kanshader eval output/toaster /data/toaster --ssaa 2      # --ssaa 2 = headline SSAA2 protocol
```

`eval` rebuilds the scene from the run's own `config.yaml` and reports PSNR / SSIM / LPIPS (AlexNet). It writes a per-view CSV and GT|render comparison PNGs to `<model_dir>/eval`. Options: `--ckpt best|final|<file>`, `--save N` (`-1` = all), `--out-dir`, `--gpu`, `--white-bg`.

### Live viewer (optional)

```bash
pip install -e ".[viewer]"
kanshader train --config my_scene.yaml viewer.enabled=true viewer.port=8080 viewer.keep_alive=true
```

Open `http://localhost:8080` (under WSL2 this works from the Windows browser). The viewer renders the live model on the training thread, at most once every `viewer.every` (default 20) steps, and only when the camera moved or the model changed. It never races the optimizer and does not change the trained model. The panel shows step / loss / best PSNR / env-map count, can snap to any test pose, and can pause training. With `viewer.keep_alive=true` it keeps serving the final model after training until Ctrl-C.

### Render speed

```bash
python -m kanshader.bench_fps <model_dir> <scene_dir> [--config cfg.yaml] [--frames N] [--repeats 3] [--ssaa 1]
```

This times only the render call over the test poses, using CUDA events after a warm-up. No ground truth is loaded and no metrics are computed.

## GPU memory (WSL)

Each view produces a different number of fragments, which fragments PyTorch's default allocator: reserved memory grows past VRAM even though a frame needs only ~3–5 GB. On WSL the driver then silently spills to system RAM instead of raising OOM, and everything slows to a crawl. Run with:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

(`bench_fps` sets this by default.)

## Environment switches

These are reproducibility switches, not CLI flags:

- `KANSHADER_NO_COMPILE=1`: disable `torch.compile` of the deferred shader.
- `KANSHADER_EAGER_POU=1`: use the eager PyTorch reference instead of the fused Triton partition-of-unity kernels.
