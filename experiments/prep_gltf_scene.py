"""Turn a renderedSet asset (Cycles renders + transforms.json + exported PLY) into a kanshader scene.

  <out>/images/*.png               copied RGBA renders (local disk; the Windows mount is slow)
  <out>/transforms_{train,test}.json   every `--test-every`-th view is held out for test
  render_assets/meshes/<name>.ply  the merged mesh exported by kanshader_export/export_mesh.py

usage: python experiments/prep_gltf_scene.py <asset_dir> <mesh.ply> <name> <out_dir> [--test-every 8]
"""
import argparse, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("asset_dir"); ap.add_argument("mesh"); ap.add_argument("name"); ap.add_argument("out")
ap.add_argument("--test-every", type=int, default=8)
a = ap.parse_args()
meta = json.load(open(os.path.join(a.asset_dir, "transforms.json")))
os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
split = {"train": [], "test": []}
for i, fr in enumerate(meta["frames"]):
    stem = os.path.basename(fr["file_path"])
    dst = os.path.join(a.out, "images", stem + ".png")
    if not os.path.exists(dst):
        shutil.copy(os.path.join(a.asset_dir, stem + ".png"), dst)
    f2 = dict(fr); f2["file_path"] = "./images/" + stem
    split["test" if i % a.test_every == 0 else "train"].append(f2)
for s, frames in split.items():
    json.dump({"camera_angle_x": meta["camera_angle_x"], "frames": frames},
              open(os.path.join(a.out, f"transforms_{s}.json"), "w"), indent=1)
os.makedirs("render_assets/meshes", exist_ok=True)
shutil.copy(a.mesh, f"render_assets/meshes/{a.name}.ply")
print(f"[prep] {a.name}: {len(split['train'])} train / {len(split['test'])} test -> {a.out}")
