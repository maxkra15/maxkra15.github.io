# Franka soil observation examples

Serve this directory over HTTP. Open `?view=heightfield` for the editable WebAssembly tray or `?view=fusion` for the recorded nvblox_next reconstruction. The Depth fusion button opens an editable browser TSDF proxy at `?view=live-fusion`.

The browser tray retains the native reduced model’s swept rounded-pad displacement, bilinear deposition, and conservative four-neighbor slope relaxation. It uses a kinematic cutter, simplified pad orientation, and a fixed 64 × 50 grid. It illustrates the observation interface and does not run the native arm, policy, MPM solver, or full Isaac Lab lifecycle. The fusion proxy projects an occluded overhead depth observation into a regular TSDF volume. The separate nvblox_next replay contains recorded native CUDA surfels and their projected height and validity arrays. Its depth source is rendered from an Isaac Lab height-field reference stroke with synthetic camera noise and occlusion.

Build the browser kernel with the same clang/LLD WebAssembly target available in the local Emscripten SDK.

```bash
clang --target=wasm32 -O3 -fno-builtin -nostdlib \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,--export-memory -Wl,--strip-all \
  -o soil.wasm soil.c
python3 -m http.server --bind 127.0.0.1
```

The local [Isaac Lab interactive demos](https://isaac-sim.github.io/IsaacLab-Web-Demos/) also use CPU WebAssembly for their native captured scenes. The report example uses the reduced C kernel above because the full soil task’s CUDA-captured Torch/Warp lifecycle is outside the generic browser exporter’s supported capture path. The original height-field model is covered by the adjacent Isaac Lab BSD-3-Clause license.
