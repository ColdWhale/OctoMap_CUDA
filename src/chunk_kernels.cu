#include "cuda_octomap/chunk_kernels.cuh"

#include "cuda_octomap/constants.h"
#include "cuda_octomap/key_packing.cuh"

namespace cuda_octomap {

__device__ inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ int findChunkIndex(
    const DeviceChunkHashEntry* table,
    int capacity,
    uint64_t chunk_key
) {
    int slot = static_cast<int>(mix64(chunk_key) & static_cast<uint64_t>(capacity - 1));

    for (int probe = 0; probe < 64; ++probe) {
        DeviceChunkHashEntry e = table[slot];
        if (e.key == chunk_key) {
            return e.index;
        }
        if (e.key == EMPTY_CHUNK_KEY) {
            return -1;
        }
        slot = (slot + 1) & (capacity - 1);
    }
    return -1;
}

__device__ inline int clampInt(int x, int lo, int hi) {
    return max(lo, min(hi, x));
}

__global__ void raycastEmitKernel(
    uint64_t ray_start_key,
    const uint64_t* ray_end_keys,
    int num_rays,
    uint64_t* update_keys,
    int32_t* update_deltas,
    int* update_count,
    int* overflow_flag,
    int max_updates
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_rays) return;

    uint16_t sx_u, sy_u, sz_u;
    uint16_t ex_u, ey_u, ez_u;
    unpackLeafKey(ray_start_key, sx_u, sy_u, sz_u);
    unpackLeafKey(ray_end_keys[tid], ex_u, ey_u, ez_u);

    int x = static_cast<int>(sx_u);
    int y = static_cast<int>(sy_u);
    int z = static_cast<int>(sz_u);
    const int ex = static_cast<int>(ex_u);
    const int ey = static_cast<int>(ey_u);
    const int ez = static_cast<int>(ez_u);

    const int dx = ex - x;
    const int dy = ey - y;
    const int dz = ez - z;

    const int step_x = (dx > 0) - (dx < 0);
    const int step_y = (dy > 0) - (dy < 0);
    const int step_z = (dz > 0) - (dz < 0);

    const double inf = 1.0 / 0.0;
    const double t_delta_x = step_x == 0 ? inf : 1.0 / fabs(static_cast<double>(dx));
    const double t_delta_y = step_y == 0 ? inf : 1.0 / fabs(static_cast<double>(dy));
    const double t_delta_z = step_z == 0 ? inf : 1.0 / fabs(static_cast<double>(dz));

    double t_max_x = step_x == 0 ? inf : t_delta_x;
    double t_max_y = step_y == 0 ? inf : t_delta_y;
    double t_max_z = step_z == 0 ? inf : t_delta_z;

    auto emit = [&](uint64_t key, int32_t delta) {
        int idx = atomicAdd(update_count, 1);
        if (idx < max_updates) {
            update_keys[idx] = key;
            update_deltas[idx] = delta;
        } else {
            *overflow_flag = 1;
        }
    };

    if (x == ex && y == ey && z == ez) {
        emit(packLeafKey(static_cast<uint16_t>(x), static_cast<uint16_t>(y), static_cast<uint16_t>(z)), LOG_OCC_DELTA);
        return;
    }

    const int max_steps = abs(dx) + abs(dy) + abs(dz) + 3;

    for (int i = 0; i < max_steps; ++i) {
        if (x == ex && y == ey && z == ez) {
            emit(packLeafKey(static_cast<uint16_t>(x), static_cast<uint16_t>(y), static_cast<uint16_t>(z)), LOG_OCC_DELTA);
            break;
        }

        emit(packLeafKey(static_cast<uint16_t>(x), static_cast<uint16_t>(y), static_cast<uint16_t>(z)), LOG_FREE_DELTA);

        if (t_max_x <= t_max_y && t_max_x <= t_max_z) {
            x += step_x;
            t_max_x += t_delta_x;
        } else if (t_max_y <= t_max_x && t_max_y <= t_max_z) {
            y += step_y;
            t_max_y += t_delta_y;
        } else {
            z += step_z;
            t_max_z += t_delta_z;
        }
    }
}

__global__ void extractChunkKeysKernel(
    const uint64_t* leaf_keys,
    int num_keys,
    uint64_t* chunk_keys_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_keys) {
        return;
    }
    uint16_t kx, ky, kz;
    unpackLeafKey(leaf_keys[tid], kx, ky, kz);
    chunk_keys_out[tid] = chunkKeyFromLeaf(kx, ky, kz);
}

__global__ void compactUniqueChunkKeysKernel(
    const uint64_t* sorted_leaf_keys,
    int num_unique,
    uint64_t* chunk_keys_out,
    int* num_chunk_keys_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_unique) {
        return;
    }

    uint16_t kx, ky, kz;
    unpackLeafKey(sorted_leaf_keys[tid], kx, ky, kz);
    const uint64_t ck = chunkKeyFromLeaf(kx, ky, kz);

    if (tid == 0) {
        const int out_idx = atomicAdd(num_chunk_keys_out, 1);
        chunk_keys_out[out_idx] = ck;
        return;
    }

    uint16_t pkx, pky, pkz;
    unpackLeafKey(sorted_leaf_keys[tid - 1], pkx, pky, pkz);
    if (chunkKeyFromLeaf(pkx, pky, pkz) != ck) {
        const int out_idx = atomicAdd(num_chunk_keys_out, 1);
        chunk_keys_out[out_idx] = ck;
    }
}

__global__ void applyReducedUpdatesKernel(
    const uint64_t* unique_keys,
    const int32_t* unique_deltas,
    int num_unique,
    const DeviceChunkHashEntry* chunk_table,
    int table_capacity,
    int32_t* chunk_voxels,
    uint8_t* dirty_flags,
    int* dropped_updates
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_unique) return;

    uint16_t kx, ky, kz;
    unpackLeafKey(unique_keys[tid], kx, ky, kz);

    uint64_t ck = chunkKeyFromLeaf(kx, ky, kz);
    int chunk_index = findChunkIndex(chunk_table, table_capacity, ck);
    if (chunk_index < 0) {
        if (dropped_updates) {
            atomicAdd(dropped_updates, 1);
        }
        return;
    }

    uint16_t local = localIndexFromLeaf(kx, ky, kz);
    int offset = chunk_index * static_cast<int>(VOXELS_PER_CHUNK) + static_cast<int>(local);

    int old_value = chunk_voxels[offset];
    int new_value = clampInt(old_value + unique_deltas[tid], LOG_MIN, LOG_MAX);
    chunk_voxels[offset] = new_value;
    dirty_flags[chunk_index] = 1;
}

__global__ void shiftChunkPoolKernel(
    const int32_t* src_voxels,
    int32_t* dst_voxels,
    const uint8_t* src_dirty,
    uint8_t* dst_dirty,
    int nx,
    int ny,
    int nz,
    int shift_i,
    int shift_j,
    int shift_k
) {
    const int dst_slot = blockIdx.x;
    const int total = nx * ny * nz;
    if (dst_slot >= total) {
        return;
    }

    const int k = dst_slot % nz;
    const int j = (dst_slot / nz) % ny;
    const int i = dst_slot / (ny * nz);

    const int si = i + shift_i;
    const int sj = j + shift_j;
    const int sk = k + shift_k;

    int32_t* dst_chunk = dst_voxels + static_cast<size_t>(dst_slot) * VOXELS_PER_CHUNK;
    const bool in_bounds =
        si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz;

    if (threadIdx.x == 0) {
        if (in_bounds) {
            const int src_slot = si * ny * nz + sj * nz + sk;
            dst_dirty[dst_slot] = src_dirty[src_slot];
        } else {
            dst_dirty[dst_slot] = 0;
        }
    }

    if (in_bounds) {
        const int src_slot = si * ny * nz + sj * nz + sk;
        const int32_t* src_chunk = src_voxels + static_cast<size_t>(src_slot) * VOXELS_PER_CHUNK;
        for (int t = threadIdx.x; t < static_cast<int>(VOXELS_PER_CHUNK); t += blockDim.x) {
            dst_chunk[t] = src_chunk[t];
        }
    } else {
        for (int t = threadIdx.x; t < static_cast<int>(VOXELS_PER_CHUNK); t += blockDim.x) {
            dst_chunk[t] = 0;
        }
    }
}

}  // namespace cuda_octomap
