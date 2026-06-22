# CUDA OctoMap Local Window Demo: Sort/Reduce Version

This package demonstrates a CUDA-friendly version of local LiDAR insertion for an OctoMap-compatible rolling chunk window.

Pipeline:

1. CPU owns the vanilla `octomap::OcTree` global map.
2. CPU maintains a rolling local chunk window.
3. CPU imports active chunks from the OctoMap into dense local chunk arrays.
4. GPU raycasts each LiDAR point and emits update records `{48-bit leaf key, log-odds delta}`.
5. GPU/Thrust sorts update records by 48-bit leaf key.
6. GPU/Thrust reduces duplicate voxel updates.
7. GPU applies one accumulated update per unique voxel into the active local chunk buffer.
8. CPU downloads dirty chunks and exports their deltas back to vanilla OctoMap.

The leaf key packing is vanilla OctoMap compatible:

```cpp
leaf_key_48 = kx | (ky << 16) | (kz << 32)
```

With chunk size `16^3`, each chunk coordinate is derived from the OctoMap leaf key:

```cpp
chunk_x = kx >> 4;
local_x = kx & 0xF;
```

## Dependencies

Ubuntu packages usually needed:

```bash
sudo apt update
sudo apt install -y build-essential cmake liboctomap-dev nvidia-cuda-toolkit
```

Or use a CUDA toolkit installed from NVIDIA.

## Build

```bash
mkdir build
cd build
cmake ..
cmake --build . -j
```

## Run

```bash
./cuda_octomap_sort_reduce_demo
```

Expected output includes per-scan stats:

- active chunks
- rays
- raw update records
- unique voxel updates after reduction
- global OctoMap node count

The demo writes:

```text
cuda_sort_reduce_global_result.bt
```

which can be loaded as a normal OctoMap binary file.

## Notes

This is a functional engineering demo, not a final high-performance mapper. It intentionally keeps OctoMap on CPU because the vanilla octree structure is pointer-heavy and not CUDA-friendly.

Performance extensions:

- Use CUB instead of Thrust for lower-level control.
- Keep active chunks resident across frames instead of uploading/downloading all chunks each scan.
- Download only dirty chunks.
- Generate rays in key space directly from a GPU point cloud transform kernel.
- Use pinned host memory and CUDA streams.
- Add chunk prefetch hysteresis: planning window + larger retention window.
