"""kanshader -- mesh + on-surface 2D-Gaussian field + KAN deferred shader + adaptive env maps.

Deliberately import-light: this module pulls in NOTHING heavy. `paths.gpu` has to reach
CUDA_VISIBLE_DEVICES before torch initializes CUDA, so `kanshader.cli` imports torch-dependent
modules (`kanshader.scene`, `.train`, `.eval`) only after the device is fixed. Importing torch
here would defeat that and silently pin every run to GPU 0.

Layering, strictly acyclic:

    constants / config  <-  data  <-  geometry  <-  render  <-  shading  <-  scene
                                                                          <-  train / eval  <-  cli

The two-layer configuration split is the organising idea of the repo:

    kanshader.constants   STRUCTURAL, frozen in code. Tessellation, the weld/normal policy,
                          KAN-vs-MLP, the material gate, soft env borders, adaptive
                          allocation, and the network architecture. Changing one makes the run
                          a different method, so it is not reachable from a config file.
    configs/default.yaml  NUMERIC, one file. Paths, capacity, env sizing and budget, learning
                          rates, schedule, eval knobs.
"""
from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
