#pragma once

#include "cuda_octomap/types.h"

#include <cstdint>

namespace cuda_octomap {

__device__ int findChunkIndex(
    const DeviceChunkHashEntry* table,
    int capacity,
    uint64_t chunk_key);

__global__ void raycastEmitKernel(
    uint64_t ray_start_key,
    const uint64_t* ray_end_keys,
    int num_rays,
    uint64_t* update_keys,
    int32_t* update_deltas,
    int* update_count,
    int* overflow_flag,
    int max_updates);

__global__ void extractChunkKeysKernel(
    const uint64_t* leaf_keys,
    int num_keys,
    uint64_t* chunk_keys_out);

__global__ void compactUniqueChunkKeysKernel(
    const uint64_t* sorted_leaf_keys,
    int num_unique,
    uint64_t* chunk_keys_out,
    int* num_chunk_keys_out);

__global__ void applyReducedUpdatesKernel(
    const uint64_t* unique_keys,
    const int32_t* unique_deltas,
    int num_unique,
    const DeviceChunkHashEntry* chunk_table,
    int table_capacity,
    int32_t* chunk_voxels,
    uint8_t* dirty_flags,
    int* dropped_updates);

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
    int shift_k);

}  // namespace cuda_octomap
