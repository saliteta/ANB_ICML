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

## `blender` branch: what it adds

This branch adds a real-time path into Blender, a hybrid glass model, and three alternative specular models for comparison, on top of the method above.

### Extra dependencies

```bash
pip install warp-lang        # BVH ray casting: real-time face lookup and glass refraction
```

`env.spec_mode=splitsum` also needs a checkout of [nvdiffrec](https://github.com/NVlabs/nvdiffrec). Its `render/renderutils` CUDA extension is JIT-built on first use. Point `NVDIFFREC_DIR` at the checkout (default `/home/saliteta/workspace/nvdiffrec`). If linking fails with `cannot find -lnvrtc`, create the unversioned link:

```bash
mkdir -p render_assets/cuda_link
ln -s $CONDA_PREFIX/lib/libnvrtc.so.13 render_assets/cuda_link/libnvrtc.so
```

### Specular models (`env.spec_mode`)

| `env.spec_mode` | What predicts the specular | Env map |
|---|---|---|
| `kan` (default) | KAN + IDE + `env_mlp` decode a 16-channel latent env lookup. `env.mip_levels=4` adds a 2×-downsampled latent pyramid whose level weights come from the KAN | learned latent, per-part maps |
| `sbeta` | The KAN predicts a Spherical Beta lobe `K(θ) = max(0, cos θ)^β` around the reflection direction. The latent env is convolved with it by a 9×9 tap grid (`env.sbeta_taps`), then decoded as in `kan` | learned latent, per-part maps |
| `splitsum` | No KAN. nvdiffrec's split-sum model: GGX-prefiltered cubemap mips indexed by roughness, plus the BRDF FG lookup table and an irradiance map. Each disk carries albedo, occlusion, roughness and metallic | learned RGB cubemap, 512² per face (`env.ss_res`), per part |
| `mip_sum` | The KAN predicts only softmax weights over 6 mip levels of a **given** HDR env map (`env.init_map`), optionally plus a residual light branch (`env.residual_start`) | known, fixed |

Only `splitsum` is split-sum proper (prefiltered lookup **and** BRDF term). The 4-level mip and `sbeta` variants are prefiltered-lookup variants related to split-sum.

```bash
bash experiments/mip_run.sh car sbeta_car 30000 env.spec_mode=sbeta          # train + SSAA1 eval
bash experiments/mip_run.sh car splitsum_car 30000 env.spec_mode=splitsum
```

Shiny Blender results: 30k steps, all 200 test views, 800×800, SSAA1, PSNR / SSIM / LPIPS, FPS on an RTX 4090.

| Scene | `kan` | `kan` + 4-level mip | `sbeta` 9×9 | `splitsum` | nvdiffrec |
|---|---|---|---|---|---|
| ball | 40.30 / 0.9932 / 0.0328 | 40.42 / 0.9934 / 0.0316 | 39.29 / 0.9932 / 0.0401 | 37.99 / 0.9949 / 0.0272 | 35.77 / 0.9701 / 0.1039 |
| car | 32.74 / 0.9722 / 0.0258 | 32.57 / 0.9711 / 0.0259 | 32.62 / 0.9716 / 0.0255 | 29.23 / 0.9612 / 0.0450 | 29.01 / 0.9425 / 0.0644 |
| coffee | 34.35 / 0.9746 / 0.0614 | 34.45 / 0.9748 / 0.0598 | 33.63 / 0.9726 / 0.0663 | 32.77 / 0.9694 / 0.0712 | 31.97 / 0.9621 / 0.0705 |
| helmet | 35.91 / 0.9881 / 0.0340 | 35.65 / 0.9873 / 0.0354 | 35.43 / 0.9876 / 0.0386 | 31.09 / 0.9791 / 0.0557 | 28.19 / 0.9359 / 0.1314 |
| teapot | 43.05 / 0.9967 / 0.0142 | 43.14 / 0.9967 / 0.0140 | 43.14 / 0.9968 / 0.0143 | 39.66 / 0.9921 / 0.0283 | 40.41 / 0.9948 / 0.0179 |
| toaster | 28.30 / 0.9568 / 0.0663 | 28.17 / 0.9565 / 0.0665 | 28.07 / 0.9559 / 0.0670 | 22.54 / 0.9189 / 0.1219 | 22.78 / 0.8894 / 0.1958 |
| **mean PSNR** | **35.78** | **35.73** | **35.36** | **32.21** | **31.36** |
| FPS range | 27–96 | 24–89 | 10–51 | 86–291 | 345–423 |

At SSAA2 the mean PSNR / SSIM / LPIPS are 38.04 / 0.9830 / 0.0238 (`kan`), 37.92 / 0.9826 / 0.0241 (4-level mip), 37.91 / 0.9823 / 0.0252 (`sbeta`), 33.70 / 0.9728 / 0.0374 (`splitsum`) and 31.70 / 0.9394 / 0.1024 (nvdiffrec).

### Hybrid glass (`alpha.refract=true`)

The model shades the reflection on glass faces. Transmission is traced: Snell refraction through the BVH (Warp), up to `alpha.max_bounces` with Schlick Fresnel. Opaque hits are shaded by the model along the bent ray, and escaping rays read a learned background map. Glass faces come from per-face material opacity (`alpha.face_opacity`, a `.npy` written by `experiments/realtime/blender/export_target.py`), and `alpha.ior` sets the index of refraction.

### Real-time rendering in Blender

Several trained objects (each its own run, already in the shared scene's world frame) are rendered by a server in WSL. A Blender add-on composites them into the 3D viewport with depth, so they occlude and are occluded by Blender's own geometry.

**1. Start the server (WSL):**

```bash
bash experiments/realtime/start_server.sh                      # loads every output/multi_<target>
# or explicitly:
python experiments/realtime/anb_server.py output/multi_ToyCar output/multi_DamagedHelmet --port 5577
```

The server rasterizes each object's original (untessellated) mesh. Each covered pixel casts its view ray into the tessellated BVH to recover the training face, then the baked shader runs. The default fast path (`fast_render.py`) pads fragment counts to fixed bucket sizes, replays the shading as CUDA graphs and runs refraction without host syncs. It gives identical images to the old path at about 2× the speed (6 objects, 1039×386: 12.7 → 27.9 FPS; 1080p: 10.3 → 16.9 FPS). `--slow` selects the old path. Set `KANSHADER_MESH_CACHE` / `KANSHADER_FIELD_CACHE` (as `start_server.sh` does) so tessellation and the kNN tables are built only once. Benchmark it with `python experiments/realtime/bench_server.py [--fast]`.

**2. Install the add-on (Blender 4.2+):** Edit → Preferences → Add-ons → Install from Disk → `experiments/realtime/blender/anb_viewport.py`, then enable **ANB Viewport**.

**3. Use it:** 3D Viewport → Sidebar (N) → **ANB** → **Start**. Panel settings:

| Setting | Meaning |
|---|---|
| Host / Port | Server address (default `localhost:5577`) |
| Resolution / While moving / Settle | Render scale when still / while the camera moves / delay before full resolution |
| Reprojection | Warps the last frame by depth while a new one is in flight, so objects stay attached to the scene while orbiting |
| Depth | `Auto` uses reversed-Z in Material Preview / Rendered (EEVEE) and normal depth in Solid |
| Colour | `AgX` undoes Blender's AgX view transform (the baked objects already output display colours), `sRGB`, or `Raw` |
| Originals | `Shadow proxy` (default): the source `Target_*` meshes become invisible to the camera but still cast shadows, bounce light and appear in reflections in EEVEE / Cycles; they are hidden in Solid mode. `Hide`: the old behaviour (no shadows). `Show`: leave them visible |
| ANB colours on proxies | Proxies wear a material (`ANB_proxy`) coloured by the model's learned diffuse colour, so bounce light and reflections match the overlay. Needs **Bake ANB colours** once |
| Bake ANB colours | Sends every `Target_*` mesh's vertices to the server. The server finds each vertex's nearest surface point and returns the learned diffuse colour (same disk blend as the shader), stored as the colour attribute `ANB_diffuse`. Works whether or not the overlay is running |

The overlay itself is a 2D image composited by depth, so it cannot cast shadows. The proxies provide the geometry for shadows and indirect light, and the overlay provides what the camera sees. All visibility and material changes are restored on **Stop**. A final F12 render (no overlay) shows the proxies with whatever materials they have at that moment.

`export_target.py` (run with `blender -b … --python`) exports one target as a world-space PLY plus face opacity for training. `test_client.py` / `test_draw.py` are a headless protocol test and an offscreen shader test.

### Other additions

- `field.kind=uvtex`: UV-texture field in place of disks (`experiments/make_uv_atlas.py` builds the atlas).
- Adaptive disk weight, prune and densify (`adapt.*`), and disk compaction (`geometry/simplify.py`).
- Known env maps (`env.init_map`), learned / sRGB / LUT (AgX) tone curves (`env.tone`), and a relightable mode (`env.relight`).
- Experiment queues and analysis scripts in `experiments/` (env-map rotation and swap videos, light decomposition, masked metrics).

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
