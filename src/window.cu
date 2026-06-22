#include "cuda_octomap/window.h"

#include "cuda_octomap/chunk_kernels.cuh"
#include "cuda_octomap/constants.h"
#include "cuda_octomap/cuda_check.h"
#include "cuda_octomap/key_packing.cuh"
#include "cuda_octomap/leaf_key.h"

#include <octomap/OcTree.h>
#include <octomap/OcTreeNode.h>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cuda_octomap {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsedMs(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

CudaOctomapSortReduceWindow::CudaOctomapSortReduceWindow(
    octomap::OcTree& global_tree,
    double resolution,
    double retention_x_m,
    double retention_y_m,
    double retention_z_m,
    double max_range_m,
    int export_every_n_center_moves,
    int update_inner_every_n_export_batches,
    int export_pending_chunk_limit
) : global_tree_(global_tree),
    resolution_(resolution),
    retention_x_m_(retention_x_m),
    retention_y_m_(retention_y_m),
    retention_z_m_(retention_z_m),
    max_range_m_(max_range_m),
    export_every_n_center_moves_(std::max(1, export_every_n_center_moves)),
    update_inner_every_n_export_batches_(std::max(1, update_inner_every_n_export_batches)),
    export_pending_chunk_limit_(std::max(1, export_pending_chunk_limit)),
    leaf_key_params_(makeLeafKeyParams(global_tree, resolution))
{
    if (resolution_ <= 0.0) {
        throw std::runtime_error("resolution must be positive");
    }
    updateRetentionGrid();
}

CudaOctomapSortReduceWindow::~CudaOctomapSortReduceWindow() {
    freeDeviceBuffers();
}

bool CudaOctomapSortReduceWindow::worldToLeafKey(const Vec3& p, uint64_t& packed) const {
    return worldToLeafKeyFast(p, leaf_key_params_, packed);
}

void CudaOctomapSortReduceWindow::insertPointCloud(
    const Pose& sensor_pose,
    const std::vector<Vec3>& points_world
) {
    last_timing_ = InsertTimingMs{};
    const auto t_total0 = SteadyClock::now();

    ++epoch_;

    auto t0 = SteadyClock::now();
    updateWindow(sensor_pose);
    last_timing_.window_ms = elapsedMs(t0, SteadyClock::now());

    Vec3 origin{sensor_pose.x, sensor_pose.y, sensor_pose.z};
    uint64_t origin_key = 0;
    if (!worldToLeafKey(origin, origin_key)) {
        std::cerr << "Sensor origin outside OctoMap key range; scan skipped.\n";
        last_timing_.total_ms = elapsedMs(t_total0, SteadyClock::now());
        return;
    }

    t0 = SteadyClock::now();
    std::vector<uint64_t> h_end_keys;
    packRayEndKeysParallel(points_world, origin, max_range_m_, leaf_key_params_, h_end_keys);
    last_timing_.key_pack_ms = elapsedMs(t0, SteadyClock::now());

    const int num_rays = static_cast<int>(h_end_keys.size());
    if (num_rays == 0) {
        last_timing_.total_ms = elapsedMs(t_total0, SteadyClock::now());
        return;
    }

    int max_updates_per_ray = static_cast<int>(std::ceil(3.2 * max_range_m_ / resolution_)) + 16;
    int max_updates = std::max(1, num_rays * max_updates_per_ray);

    thrust::device_vector<uint64_t> d_end_keys = h_end_keys;
    thrust::device_vector<uint64_t> d_update_keys(max_updates);
    thrust::device_vector<int32_t> d_update_deltas(max_updates);

    int* d_update_count = nullptr;
    int* d_overflow_flag = nullptr;
    CUDA_CHECK(cudaMalloc(&d_update_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_overflow_flag, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_update_count, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_overflow_flag, 0, sizeof(int)));

    const int block = 256;
    const int grid = (num_rays + block - 1) / block;

    t0 = SteadyClock::now();
    raycastEmitKernel<<<grid, block>>>(
        origin_key,
        thrust::raw_pointer_cast(d_end_keys.data()),
        num_rays,
        thrust::raw_pointer_cast(d_update_keys.data()),
        thrust::raw_pointer_cast(d_update_deltas.data()),
        d_update_count,
        d_overflow_flag,
        max_updates);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_update_count = 0;
    int h_overflow = 0;
    CUDA_CHECK(cudaMemcpy(&h_update_count, d_update_count, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_overflow, d_overflow_flag, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_update_count));
    CUDA_CHECK(cudaFree(d_overflow_flag));
    last_timing_.raycast_ms = elapsedMs(t0, SteadyClock::now());

    if (h_overflow) {
        std::cerr << "Warning: update buffer overflow; increase max_updates_per_ray. "
                  << "Kept " << max_updates << " records, requested " << h_update_count << ".\n";
        h_update_count = max_updates;
    }
    if (h_update_count <= 0) {
        last_timing_.total_ms = elapsedMs(t_total0, SteadyClock::now());
        return;
    }

    t0 = SteadyClock::now();
    thrust::sort_by_key(
        thrust::device,
        d_update_keys.begin(), d_update_keys.begin() + h_update_count,
        d_update_deltas.begin());
    CUDA_CHECK(cudaDeviceSynchronize());
    last_timing_.sort_ms = elapsedMs(t0, SteadyClock::now());

    thrust::device_vector<uint64_t> d_unique_keys(h_update_count);
    thrust::device_vector<int32_t> d_unique_deltas(h_update_count);

    t0 = SteadyClock::now();
    auto new_end = thrust::reduce_by_key(
        thrust::device,
        d_update_keys.begin(), d_update_keys.begin() + h_update_count,
        d_update_deltas.begin(),
        d_unique_keys.begin(),
        d_unique_deltas.begin());
    CUDA_CHECK(cudaDeviceSynchronize());
    last_timing_.reduce_ms = elapsedMs(t0, SteadyClock::now());

    int num_unique = static_cast<int>(new_end.first - d_unique_keys.begin());
    if (num_unique <= 0) {
        last_timing_.total_ms = elapsedMs(t_total0, SteadyClock::now());
        return;
    }

    const auto t_gpu0 = SteadyClock::now();
    thrust::device_vector<uint64_t> d_chunk_keys(static_cast<size_t>(num_unique));

    int* d_num_chunk_keys = nullptr;
    CUDA_CHECK(cudaMalloc(&d_num_chunk_keys, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_num_chunk_keys, 0, sizeof(int)));

    const int chunk_key_grid = (num_unique + block - 1) / block;
    compactUniqueChunkKeysKernel<<<chunk_key_grid, block>>>(
        thrust::raw_pointer_cast(d_unique_keys.data()),
        num_unique,
        thrust::raw_pointer_cast(d_chunk_keys.data()),
        d_num_chunk_keys);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int num_unique_chunks = 0;
    CUDA_CHECK(cudaMemcpy(&num_unique_chunks, d_num_chunk_keys, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_num_chunk_keys));

    std::vector<uint64_t> h_unique_chunk_keys(static_cast<size_t>(num_unique_chunks));
    if (num_unique_chunks > 0) {
        CUDA_CHECK(cudaMemcpy(
            h_unique_chunk_keys.data(),
            thrust::raw_pointer_cast(d_chunk_keys.data()),
            static_cast<size_t>(num_unique_chunks) * sizeof(uint64_t),
            cudaMemcpyDeviceToHost));
    }

    const auto t_import0 = SteadyClock::now();
    ensureChunksForChunkKeys(h_unique_chunk_keys);
    buildActiveOrder();
    const auto t_import1 = SteadyClock::now();
    last_timing_.import_ms = elapsedMs(t_import0, t_import1);
    syncGpuChunksAndHashTable();
    const auto t_gpu1 = SteadyClock::now();
    last_timing_.gpu_upload_ms = elapsedMs(t_gpu0, t_gpu1);
    last_timing_.upload_ms = last_timing_.import_ms + last_timing_.gpu_upload_ms;

    const int apply_grid = (num_unique + block - 1) / block;

    int* d_dropped_updates = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dropped_updates, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_dropped_updates, 0, sizeof(int)));

    t0 = SteadyClock::now();
    applyReducedUpdatesKernel<<<apply_grid, block>>>(
        thrust::raw_pointer_cast(d_unique_keys.data()),
        thrust::raw_pointer_cast(d_unique_deltas.data()),
        num_unique,
        d_chunk_table_,
        chunk_table_capacity_,
        d_chunk_voxels_,
        d_dirty_flags_,
        d_dropped_updates);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    last_timing_.apply_ms = elapsedMs(t0, SteadyClock::now());

    int h_dropped_updates = 0;
    CUDA_CHECK(cudaMemcpy(&h_dropped_updates, d_dropped_updates, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_dropped_updates));
    last_dropped_updates_ = h_dropped_updates;
    last_applied_updates_ = num_unique - h_dropped_updates;

    t0 = SteadyClock::now();
    evictOutOfRetentionChunks();
    last_timing_.download_ms = elapsedMs(t0, SteadyClock::now());

    last_num_rays_ = num_rays;
    last_raw_updates_ = h_update_count;
    last_unique_updates_ = num_unique;
    last_timing_.total_ms = elapsedMs(t_total0, SteadyClock::now());
}

void CudaOctomapSortReduceWindow::flushAllToOctomap() {
    if (d_chunk_voxels_ && d_dirty_flags_) {
        downloadDirtyChunksOnly();
    }
    flushPendingExports(true);
    for (auto& item : chunks_) {
        exportChunk(item.second);
    }
    chunks_.clear();
    active_order_.clear();
    pending_export_chunks_.clear();
    gpu_hash_stale_ = true;
    global_tree_.updateInnerOccupancy();
}

void CudaOctomapSortReduceWindow::printStats(const std::string& label) const {
    std::cout << "\n--- " << label << " ---\n";
    std::cout << "epoch:                 " << epoch_ << "\n";
    if (has_center_) {
        uint16_t cx, cy, cz;
        unpackChunkCoord(center_chunk_, cx, cy, cz);
        std::cout << "center chunk:          (" << cx << ", " << cy << ", " << cz << ")\n";
    }
    std::cout << "active chunks:         " << chunks_.size() << "\n";
    std::cout << "rays:                  " << last_num_rays_ << "\n";
    std::cout << "raw update records:    " << last_raw_updates_ << "\n";
    std::cout << "unique voxel updates:  " << last_unique_updates_ << "\n";
    std::cout << "imported total:        " << imported_total_ << "\n";
    std::cout << "exported total:        " << exported_total_ << "\n";
    std::cout << "pending export chunks: " << pending_export_chunks_.size() << "\n";
    std::cout << "global tree nodes:     " << global_tree_.size() << "\n";
}

int CudaOctomapSortReduceWindow::lastNumRays() const { return last_num_rays_; }
int CudaOctomapSortReduceWindow::lastRawUpdates() const { return last_raw_updates_; }
int CudaOctomapSortReduceWindow::lastUniqueUpdates() const { return last_unique_updates_; }
int CudaOctomapSortReduceWindow::lastDroppedUpdates() const { return last_dropped_updates_; }
int CudaOctomapSortReduceWindow::lastAppliedUpdates() const { return last_applied_updates_; }
size_t CudaOctomapSortReduceWindow::activeChunkCount() const { return chunks_.size(); }
const InsertTimingMs& CudaOctomapSortReduceWindow::lastInsertTiming() const { return last_timing_; }

const char* CudaOctomapSortReduceWindow::libraryBuildId() {
    return "cuda_octomap_sort_reduce 2025-06-12-host-export-throttle-v3";
}

int CudaOctomapSortReduceWindow::estimateGpuPoolSlots() const {
    const int rm = radiusChunks(max_range_m_);
    int64_t est = static_cast<int64_t>(rm) * rm * rm;
    est = (est * 3) / 2;
    est = std::min<int64_t>(std::max<int64_t>(est, 8192), 32768);
    return static_cast<int>(est);
}

void CudaOctomapSortReduceWindow::reserveZeroGpuPool(int slots) {
    if (slots <= 0) {
        return;
    }

    if (slots > device_chunk_capacity_) {
        growDeviceBuffers(slots);
        gpu_pool_zeroed_ = true;
        return;
    }

    if (gpu_pool_zeroed_ || !d_chunk_voxels_) {
        gpu_pool_zeroed_ = true;
        return;
    }

    const size_t voxel_bytes =
        static_cast<size_t>(device_chunk_capacity_) * VOXELS_PER_CHUNK * sizeof(int32_t);
    const size_t dirty_bytes = static_cast<size_t>(device_chunk_capacity_) * sizeof(uint8_t);
    CUDA_CHECK(cudaMemset(d_chunk_voxels_, 0, voxel_bytes));
    CUDA_CHECK(cudaMemset(d_dirty_flags_, 0, dirty_bytes));
    gpu_pool_zeroed_ = true;
}

void CudaOctomapSortReduceWindow::initializeEmptyGpuWindow(const Pose& initial_pose) {
    updateWindow(initial_pose);
    reserveZeroGpuPool(estimateGpuPoolSlots());
}

void CudaOctomapSortReduceWindow::initializeDenseRetentionWindow(const Pose& initial_pose) {
    updateRetentionGrid();
    chunks_.clear();
    active_order_.clear();
    next_gpu_slot_ = 0;
    fixed_gpu_pool_ = true;
    dense_window_slot_count_ = 0;
    dense_window_initialized_ = false;
    gpu_hash_stale_ = true;

    updateWindow(initial_pose);
    if (!has_center_) {
        return;
    }

    uint16_t ccx, ccy, ccz;
    unpackChunkCoord(center_chunk_, ccx, ccy, ccz);

    const int rx = retention_rx_;
    const int ry = retention_ry_;
    const int rz = retention_rz_;
    const int nx = retention_nx_;
    const int ny = retention_ny_;
    const int nz = retention_nz_;
    const int total_slots = fixed_pool_capacity_;
    if (total_slots <= 0) {
        return;
    }

    chunks_.reserve(static_cast<size_t>(total_slots));

    auto slot_index = [nx, ny, nz, rx, ry, rz](int dx, int dy, int dz) {
        return (dx + rx) * ny * nz + (dy + ry) * nz + (dz + rz);
    };

    for (int dz = -rz; dz <= rz; ++dz) {
        for (int dy = -ry; dy <= ry; ++dy) {
            for (int dx = -rx; dx <= rx; ++dx) {
                const int cx_i = static_cast<int>(ccx) + dx;
                const int cy_i = static_cast<int>(ccy) + dy;
                const int cz_i = static_cast<int>(ccz) + dz;
                if (cx_i < 0 || cy_i < 0 || cz_i < 0 ||
                    cx_i > 0x0FFF || cy_i > 0x0FFF || cz_i > 0x0FFF) {
                    continue;
                }
                const uint64_t key = packChunkCoord(
                    static_cast<uint16_t>(cx_i),
                    static_cast<uint16_t>(cy_i),
                    static_cast<uint16_t>(cz_i));
                LocalChunk chunk = LocalChunk::CreateGpuRegistered(key);
                chunk.gpu_slot = slot_index(dx, dy, dz);
                chunk.gpu_uploaded = true;
                chunks_.emplace(key, std::move(chunk));
            }
        }
    }

    dense_window_slot_count_ = static_cast<size_t>(total_slots);
    imported_total_ += chunks_.size();

    growDeviceBuffers(total_slots);
    gpu_pool_zeroed_ = true;
    buildDeviceHashTableFromChunks();
    dense_window_initialized_ = true;
}

size_t CudaOctomapSortReduceWindow::gpuPoolSlotCapacity() const {
    return static_cast<size_t>(device_chunk_capacity_);
}

size_t CudaOctomapSortReduceWindow::denseWindowSlotCount() const {
    return dense_window_slot_count_;
}

int CudaOctomapSortReduceWindow::radiusChunks(double meters) const {
    double chunk_m = static_cast<double>(CHUNK_SIZE) * resolution_;
    return static_cast<int>(std::ceil(meters / chunk_m));
}

bool CudaOctomapSortReduceWindow::insideRetention(uint64_t ck) const {
    if (!has_center_) return true;
    uint16_t cx, cy, cz, tx, ty, tz;
    unpackChunkCoord(center_chunk_, cx, cy, cz);
    unpackChunkCoord(ck, tx, ty, tz);
    return std::abs(static_cast<int>(tx) - static_cast<int>(cx)) <= radiusChunks(retention_x_m_) &&
           std::abs(static_cast<int>(ty) - static_cast<int>(cy)) <= radiusChunks(retention_y_m_) &&
           std::abs(static_cast<int>(tz) - static_cast<int>(cz)) <= radiusChunks(retention_z_m_);
}

void CudaOctomapSortReduceWindow::updateWindow(const Pose& pose) {
    uint64_t robot_leaf = 0;
    if (!worldToLeafKey({pose.x, pose.y, pose.z}, robot_leaf)) {
        std::cerr << "Robot outside OctoMap key range; keeping previous window.\n";
        return;
    }
    uint16_t kx, ky, kz;
    unpackLeafKey(robot_leaf, kx, ky, kz);
    uint64_t new_center = chunkKeyFromLeaf(kx, ky, kz);

    if (has_center_ && new_center == center_chunk_) {
        return;
    }
    const bool center_moved = has_center_;
    const uint64_t old_center = center_chunk_;
    center_chunk_ = new_center;
    has_center_ = true;

    std::vector<uint64_t> to_remove;
    for (auto& item : chunks_) {
        if (!insideRetention(item.first)) {
            queueEvictedChunk(item.second);
            to_remove.push_back(item.first);
        }
    }
    for (uint64_t key : to_remove) {
        chunks_.erase(key);
    }
    if (!to_remove.empty()) {
        gpu_hash_stale_ = true;
        if (export_every_n_center_moves_ <= 1) {
            requestInnerOccupancyUpdate();
        }
    }

    if (center_moved) {
        ++center_moves_since_last_export_;
        maybeFlushPendingExports();
    }

    if (fixed_gpu_pool_ && center_moved) {
        uint16_t ocx, ocy, ocz, ncx, ncy, ncz;
        unpackChunkCoord(old_center, ocx, ocy, ocz);
        unpackChunkCoord(center_chunk_, ncx, ncy, ncz);
        const int dcx = static_cast<int>(ncx) - static_cast<int>(ocx);
        const int dcy = static_cast<int>(ncy) - static_cast<int>(ocy);
        const int dcz = static_cast<int>(ncz) - static_cast<int>(ocz);
        shiftGpuPoolByCenterDelta(dcx, dcy, dcz);
        for (auto& item : chunks_) {
            item.second.gpu_slot = denseSlotFromChunkKey(item.first);
            item.second.gpu_uploaded = true;
        }
        gpu_hash_stale_ = true;
    }
}

LocalChunk CudaOctomapSortReduceWindow::importChunkEmpty(uint64_t ck) const {
    return LocalChunk::CreateGpuRegistered(ck);
}

LocalChunk CudaOctomapSortReduceWindow::importChunkFromOctomap(uint64_t ck) const {
    LocalChunk chunk(ck);

    const uint64_t min_leaf = leafKeyFromChunkAndLocal(ck, 0);
    const uint64_t max_leaf = leafKeyFromChunkAndLocal(ck, static_cast<uint16_t>(VOXELS_PER_CHUNK - 1));
    const octomap::OcTreeKey min_key = toOctoKeyFromLeafPacked(min_leaf);
    const octomap::OcTreeKey max_key = toOctoKeyFromLeafPacked(max_leaf);

    for (octomap::OcTree::leaf_bbx_iterator it = global_tree_.begin_leafs_bbx(min_key, max_key),
                                              end = global_tree_.end_leafs_bbx();
         it != end;
         ++it) {
        const octomap::OcTreeKey& ok = it.getKey();
        if (chunkKeyFromLeaf(
                static_cast<uint16_t>(ok[0]),
                static_cast<uint16_t>(ok[1]),
                static_cast<uint16_t>(ok[2])) != ck) {
            continue;
        }
        const uint16_t local = localIndexFromLeaf(
            static_cast<uint16_t>(ok[0]),
            static_cast<uint16_t>(ok[1]),
            static_cast<uint16_t>(ok[2]));
        const int32_t val = static_cast<int32_t>(std::lrint(it->getLogOdds() * LOG_ODDS_SCALE));
        chunk.base[local] = val;
        chunk.current[local] = val;
    }
    return chunk;
}

void CudaOctomapSortReduceWindow::exportChunk(LocalChunk& chunk) {
    if (!chunk.dirty) return;
    chunk.materializeCpuStorage();
    bool any = false;
    for (uint16_t local = 0; local < VOXELS_PER_CHUNK; ++local) {
        int32_t delta_i = chunk.current[local] - chunk.base[local];
        if (delta_i == 0) continue;
        uint64_t leaf = leafKeyFromChunkAndLocal(chunk.key, local);
        float delta_f = static_cast<float>(delta_i) / static_cast<float>(LOG_ODDS_SCALE);
        global_tree_.updateNode(toOctoKeyFromLeafPacked(leaf), delta_f, true);
        chunk.base[local] = chunk.current[local];
        any = true;
    }
    if (any) {
        ++exported_total_;
        octomap_seeded_chunks_.insert(chunk.key);
    }
    chunk.dirty = false;
}

void CudaOctomapSortReduceWindow::queueEvictedChunk(LocalChunk& chunk) {
    syncChunkFromGpuIfDirty(chunk);
    if (fixed_gpu_pool_ && chunk.gpu_slot >= 0) {
        clearGpuSlot(chunk.gpu_slot);
    }

    if (export_every_n_center_moves_ <= 1) {
        exportChunk(chunk);
        return;
    }

    if (chunk.dirty) {
        pending_export_chunks_.push_back(std::move(chunk));
    }
}

void CudaOctomapSortReduceWindow::requestInnerOccupancyUpdate() {
    ++export_batches_since_inner_update_;
    if (export_batches_since_inner_update_ >= update_inner_every_n_export_batches_) {
        global_tree_.updateInnerOccupancy();
        export_batches_since_inner_update_ = 0;
    }
}

void CudaOctomapSortReduceWindow::flushPendingExports(bool force_inner_update) {
    if (pending_export_chunks_.empty()) {
        if (force_inner_update) {
            global_tree_.updateInnerOccupancy();
            export_batches_since_inner_update_ = 0;
        }
        return;
    }

    for (LocalChunk& chunk : pending_export_chunks_) {
        exportChunk(chunk);
    }
    pending_export_chunks_.clear();
    center_moves_since_last_export_ = 0;

    if (force_inner_update) {
        global_tree_.updateInnerOccupancy();
        export_batches_since_inner_update_ = 0;
    } else {
        requestInnerOccupancyUpdate();
    }
}

void CudaOctomapSortReduceWindow::maybeFlushPendingExports() {
    if (export_every_n_center_moves_ <= 1) {
        return;
    }

    const bool center_batch_ready =
        center_moves_since_last_export_ >= export_every_n_center_moves_;
    const bool pending_limit_reached =
        static_cast<int>(pending_export_chunks_.size()) >= export_pending_chunk_limit_;

    if (!center_batch_ready && !pending_limit_reached) {
        return;
    }
    if (pending_export_chunks_.empty()) {
        center_moves_since_last_export_ = 0;
        return;
    }

    flushPendingExports(false);
}

int CudaOctomapSortReduceWindow::nextPow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

void CudaOctomapSortReduceWindow::buildActiveOrder() {
    active_order_.clear();
    active_order_.reserve(chunks_.size());
    for (auto& item : chunks_) {
        active_order_.push_back({item.first, &item.second});
    }
    std::sort(active_order_.begin(), active_order_.end(), [](const LocalChunkRef& a, const LocalChunkRef& b) {
        return a.key < b.key;
    });
}

void CudaOctomapSortReduceWindow::freeDeviceBuffers() {
    if (d_chunk_voxels_) CUDA_CHECK(cudaFree(d_chunk_voxels_));
    if (d_dirty_flags_) CUDA_CHECK(cudaFree(d_dirty_flags_));
    if (d_chunk_table_) CUDA_CHECK(cudaFree(d_chunk_table_));
    d_chunk_voxels_ = nullptr;
    d_dirty_flags_ = nullptr;
    d_chunk_table_ = nullptr;
    device_chunk_capacity_ = 0;
    chunk_table_capacity_ = 0;
    gpu_bytes_used_ = 0;
    gpu_pool_zeroed_ = false;
}

void CudaOctomapSortReduceWindow::updateRetentionGrid() {
    retention_rx_ = radiusChunks(retention_x_m_);
    retention_ry_ = radiusChunks(retention_y_m_);
    retention_rz_ = radiusChunks(retention_z_m_);
    retention_nx_ = 2 * retention_rx_ + 1;
    retention_ny_ = 2 * retention_ry_ + 1;
    retention_nz_ = 2 * retention_rz_ + 1;
    fixed_pool_capacity_ = retention_nx_ * retention_ny_ * retention_nz_;
}

int CudaOctomapSortReduceWindow::denseSlotFromChunkKey(uint64_t ck) const {
    if (!has_center_ || fixed_pool_capacity_ <= 0) {
        return -1;
    }
    uint16_t cx, cy, cz, tx, ty, tz;
    unpackChunkCoord(center_chunk_, cx, cy, cz);
    unpackChunkCoord(ck, tx, ty, tz);
    const int dx = static_cast<int>(tx) - static_cast<int>(cx);
    const int dy = static_cast<int>(ty) - static_cast<int>(cy);
    const int dz = static_cast<int>(tz) - static_cast<int>(cz);
    if (std::abs(dx) > retention_rx_ || std::abs(dy) > retention_ry_ || std::abs(dz) > retention_rz_) {
        return -1;
    }
    return (dx + retention_rx_) * retention_ny_ * retention_nz_ +
           (dy + retention_ry_) * retention_nz_ + (dz + retention_rz_);
}

void CudaOctomapSortReduceWindow::clearGpuSlot(int slot) {
    if (slot < 0 || !d_chunk_voxels_ || slot >= device_chunk_capacity_) {
        return;
    }
    const size_t chunk_bytes = static_cast<size_t>(VOXELS_PER_CHUNK) * sizeof(int32_t);
    CUDA_CHECK(cudaMemset(
        d_chunk_voxels_ + static_cast<size_t>(slot) * VOXELS_PER_CHUNK,
        0,
        chunk_bytes));
    CUDA_CHECK(cudaMemset(d_dirty_flags_ + slot, 0, sizeof(uint8_t)));
}

void CudaOctomapSortReduceWindow::shiftGpuPoolByCenterDelta(
    int shift_i,
    int shift_j,
    int shift_k
) {
    if (!fixed_gpu_pool_ || !d_chunk_voxels_ || fixed_pool_capacity_ <= 0) {
        return;
    }
    if (shift_i == 0 && shift_j == 0 && shift_k == 0) {
        return;
    }

    const size_t voxel_bytes =
        static_cast<size_t>(fixed_pool_capacity_) * VOXELS_PER_CHUNK * sizeof(int32_t);
    const size_t dirty_bytes = static_cast<size_t>(fixed_pool_capacity_) * sizeof(uint8_t);

    int32_t* d_temp_voxels = nullptr;
    uint8_t* d_temp_dirty = nullptr;
    CUDA_CHECK(cudaMalloc(&d_temp_voxels, voxel_bytes));
    CUDA_CHECK(cudaMalloc(&d_temp_dirty, dirty_bytes));

    const int block = 256;
    shiftChunkPoolKernel<<<fixed_pool_capacity_, block>>>(
        d_chunk_voxels_,
        d_temp_voxels,
        d_dirty_flags_,
        d_temp_dirty,
        retention_nx_,
        retention_ny_,
        retention_nz_,
        shift_i,
        shift_j,
        shift_k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(d_chunk_voxels_, d_temp_voxels, voxel_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_dirty_flags_, d_temp_dirty, dirty_bytes, cudaMemcpyDeviceToDevice));

    CUDA_CHECK(cudaFree(d_temp_voxels));
    CUDA_CHECK(cudaFree(d_temp_dirty));
}

void CudaOctomapSortReduceWindow::ensureGpuSlots() {
    if (fixed_gpu_pool_) {
        for (auto& item : chunks_) {
            LocalChunk& chunk = item.second;
            const int slot = denseSlotFromChunkKey(item.first);
            if (slot < 0) {
                continue;
            }
            if (chunk.gpu_slot != slot) {
                chunk.gpu_slot = slot;
                chunk.gpu_uploaded = false;
            } else if (chunk.gpu_slot < 0) {
                chunk.gpu_slot = slot;
                chunk.gpu_uploaded = false;
            }
        }
        return;
    }

    for (auto& item : chunks_) {
        LocalChunk& chunk = item.second;
        if (chunk.gpu_slot < 0) {
            chunk.gpu_slot = next_gpu_slot_++;
        }
    }
}

bool CudaOctomapSortReduceWindow::growDeviceBuffers(int required_slots) {
    if (fixed_gpu_pool_) {
        required_slots = std::min(required_slots, fixed_pool_capacity_);
        if (required_slots <= device_chunk_capacity_) {
            return false;
        }
        required_slots = fixed_pool_capacity_;
    } else if (required_slots <= device_chunk_capacity_) {
        return false;
    }

    const size_t voxel_bytes = static_cast<size_t>(required_slots) * VOXELS_PER_CHUNK * sizeof(int32_t);
    const size_t dirty_bytes = static_cast<size_t>(required_slots) * sizeof(uint8_t);

    int32_t* new_voxels = nullptr;
    uint8_t* new_dirty = nullptr;
    CUDA_CHECK(cudaMalloc(&new_voxels, voxel_bytes));
    CUDA_CHECK(cudaMalloc(&new_dirty, dirty_bytes));

    if (d_chunk_voxels_ && device_chunk_capacity_ > 0) {
        const size_t old_voxel_bytes =
            static_cast<size_t>(device_chunk_capacity_) * VOXELS_PER_CHUNK * sizeof(int32_t);
        const size_t old_dirty_bytes = static_cast<size_t>(device_chunk_capacity_) * sizeof(uint8_t);
        CUDA_CHECK(cudaMemcpy(new_voxels, d_chunk_voxels_, old_voxel_bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(new_dirty, d_dirty_flags_, old_dirty_bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(
            reinterpret_cast<char*>(new_voxels) + old_voxel_bytes,
            0,
            voxel_bytes - old_voxel_bytes));
        CUDA_CHECK(cudaMemset(new_dirty + device_chunk_capacity_, 0, dirty_bytes - old_dirty_bytes));
    } else {
        CUDA_CHECK(cudaMemset(new_voxels, 0, voxel_bytes));
        CUDA_CHECK(cudaMemset(new_dirty, 0, dirty_bytes));
    }

    if (d_chunk_voxels_) CUDA_CHECK(cudaFree(d_chunk_voxels_));
    if (d_dirty_flags_) CUDA_CHECK(cudaFree(d_dirty_flags_));

    d_chunk_voxels_ = new_voxels;
    d_dirty_flags_ = new_dirty;
    device_chunk_capacity_ = required_slots;
    gpu_bytes_used_ = voxel_bytes + dirty_bytes;
    gpu_hash_stale_ = true;
    return true;
}

void CudaOctomapSortReduceWindow::ensureChunksForChunkKeys(
    const std::vector<uint64_t>& chunk_keys
) {
    std::vector<uint64_t> missing;
    missing.reserve(chunk_keys.size());
    for (uint64_t ck : chunk_keys) {
        if (chunks_.find(ck) != chunks_.end()) {
            continue;
        }
        if (fixed_gpu_pool_ && has_center_ && !insideRetention(ck)) {
            continue;
        }
        missing.push_back(ck);
    }
    if (missing.empty()) {
        return;
    }

    struct PendingImport {
        uint64_t key = 0;
        bool from_octomap = false;
    };

    std::vector<PendingImport> pending;
    pending.reserve(missing.size());
    for (uint64_t ck : missing) {
        const bool from_octomap = octomap_seeded_chunks_.find(ck) != octomap_seeded_chunks_.end();
        pending.push_back({ck, from_octomap});
    }

    std::vector<LocalChunk> imported(pending.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(pending.size() > 8)
#endif
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(pending.size()); ++i) {
        if (pending[static_cast<size_t>(i)].from_octomap) {
            imported[static_cast<size_t>(i)] =
                importChunkFromOctomap(pending[static_cast<size_t>(i)].key);
        } else {
            imported[static_cast<size_t>(i)] =
                importChunkEmpty(pending[static_cast<size_t>(i)].key);
        }
    }

    for (size_t i = 0; i < pending.size(); ++i) {
        chunks_.emplace(pending[i].key, std::move(imported[i]));
        gpu_hash_stale_ = true;
        if (pending[i].from_octomap) {
            ++last_timing_.chunks_octomap_imported;
        } else {
            ++last_timing_.chunks_fast_imported;
        }
    }
    imported_total_ += pending.size();
}

void CudaOctomapSortReduceWindow::evictOutOfRetentionChunks() {
    if (!has_center_) {
        return;
    }

    std::vector<uint64_t> to_remove;
    for (auto& item : chunks_) {
        if (!insideRetention(item.first)) {
            queueEvictedChunk(item.second);
            to_remove.push_back(item.first);
        }
    }
    for (uint64_t key : to_remove) {
        chunks_.erase(key);
    }
    if (!to_remove.empty()) {
        gpu_hash_stale_ = true;
        if (export_every_n_center_moves_ <= 1) {
            requestInnerOccupancyUpdate();
        } else {
            maybeFlushPendingExports();
        }
    }
}

void CudaOctomapSortReduceWindow::syncGpuChunksAndHashTable() {
    if (chunks_.empty()) {
        return;
    }

    ensureGpuSlots();

    int required_slots = fixed_gpu_pool_ ? fixed_pool_capacity_ : 0;
    if (!fixed_gpu_pool_) {
        int max_slot = 0;
        for (const auto& item : chunks_) {
            max_slot = std::max(max_slot, item.second.gpu_slot);
        }
        required_slots = max_slot + 1;
    }
    growDeviceBuffers(required_slots);

    const size_t chunk_bytes = static_cast<size_t>(VOXELS_PER_CHUNK) * sizeof(int32_t);
    for (auto& item : chunks_) {
        LocalChunk& chunk = item.second;
        if (chunk.gpu_uploaded) {
            continue;
        }
        if (gpu_pool_zeroed_ && chunk.canSkipGpuHostUpload() &&
            chunk.gpu_slot < device_chunk_capacity_) {
            CUDA_CHECK(cudaMemset(d_dirty_flags_ + chunk.gpu_slot, 0, sizeof(uint8_t)));
            chunk.gpu_uploaded = true;
            continue;
        }
        chunk.materializeCpuStorage();
        CUDA_CHECK(cudaMemcpy(
            d_chunk_voxels_ + static_cast<size_t>(chunk.gpu_slot) * VOXELS_PER_CHUNK,
            chunk.current.data(),
            chunk_bytes,
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_dirty_flags_ + chunk.gpu_slot, 0, sizeof(uint8_t)));
        chunk.gpu_uploaded = true;
        ++last_timing_.chunks_uploaded;
        last_timing_.bytes_uploaded += chunk_bytes;
    }

    const int n = static_cast<int>(chunks_.size());
    const int needed_table_cap = nextPow2(std::max(4, n * 2));
    if (needed_table_cap != chunk_table_capacity_) {
        if (d_chunk_table_) CUDA_CHECK(cudaFree(d_chunk_table_));
        chunk_table_capacity_ = needed_table_cap;
        CUDA_CHECK(cudaMalloc(
            &d_chunk_table_,
            static_cast<size_t>(chunk_table_capacity_) * sizeof(DeviceChunkHashEntry)));
        gpu_hash_stale_ = true;
    }

    if (!gpu_hash_stale_) {
        return;
    }

    buildDeviceHashTableFromChunks();
}

void CudaOctomapSortReduceWindow::buildDeviceHashTableFromChunks() {
    const int n = static_cast<int>(chunks_.size());
    const int needed_table_cap = nextPow2(std::max(4, n * 2));
    if (needed_table_cap != chunk_table_capacity_) {
        if (d_chunk_table_) {
            CUDA_CHECK(cudaFree(d_chunk_table_));
        }
        chunk_table_capacity_ = needed_table_cap;
        CUDA_CHECK(cudaMalloc(
            &d_chunk_table_,
            static_cast<size_t>(chunk_table_capacity_) * sizeof(DeviceChunkHashEntry)));
    }

    std::vector<DeviceChunkHashEntry> h_table(static_cast<size_t>(chunk_table_capacity_), {EMPTY_CHUNK_KEY, -1});
    for (const auto& item : chunks_) {
        const LocalChunk& chunk = item.second;
        int slot = static_cast<int>(hostMix64(chunk.key) & static_cast<uint64_t>(chunk_table_capacity_ - 1));
        while (h_table[slot].key != EMPTY_CHUNK_KEY) {
            slot = (slot + 1) & (chunk_table_capacity_ - 1);
        }
        h_table[slot] = {chunk.key, chunk.gpu_slot};
    }
    CUDA_CHECK(cudaMemcpy(
        d_chunk_table_,
        h_table.data(),
        h_table.size() * sizeof(DeviceChunkHashEntry),
        cudaMemcpyHostToDevice));
    gpu_hash_stale_ = false;
}

uint64_t CudaOctomapSortReduceWindow::hostMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void CudaOctomapSortReduceWindow::syncChunkFromGpuIfDirty(LocalChunk& chunk) {
    if (!d_chunk_voxels_ || !d_dirty_flags_ || chunk.gpu_slot < 0 ||
        chunk.gpu_slot >= device_chunk_capacity_) {
        return;
    }

    uint8_t dirty = 0;
    CUDA_CHECK(cudaMemcpy(
        &dirty,
        d_dirty_flags_ + chunk.gpu_slot,
        sizeof(uint8_t),
        cudaMemcpyDeviceToHost));
    if (!dirty) {
        return;
    }

    const size_t chunk_bytes = static_cast<size_t>(VOXELS_PER_CHUNK) * sizeof(int32_t);
    chunk.materializeCpuStorage();
    CUDA_CHECK(cudaMemcpy(
        chunk.current.data(),
        d_chunk_voxels_ + static_cast<size_t>(chunk.gpu_slot) * VOXELS_PER_CHUNK,
        chunk_bytes,
        cudaMemcpyDeviceToHost));
    chunk.dirty = true;
    CUDA_CHECK(cudaMemset(d_dirty_flags_ + chunk.gpu_slot, 0, sizeof(uint8_t)));

    ++last_timing_.chunks_downloaded;
    last_timing_.bytes_downloaded += chunk_bytes;
}

void CudaOctomapSortReduceWindow::downloadDirtyChunksOnly() {
    if (!d_chunk_voxels_ || !d_dirty_flags_ || chunks_.empty()) {
        return;
    }

    const size_t chunk_bytes = static_cast<size_t>(VOXELS_PER_CHUNK) * sizeof(int32_t);

    int max_slot = 0;
    for (const auto& item : chunks_) {
        max_slot = std::max(max_slot, item.second.gpu_slot);
    }
    if (max_slot < 0) {
        return;
    }

    std::vector<uint8_t> dirty_slots(static_cast<size_t>(max_slot) + 1);
    CUDA_CHECK(cudaMemcpy(
        dirty_slots.data(),
        d_dirty_flags_,
        dirty_slots.size() * sizeof(uint8_t),
        cudaMemcpyDeviceToHost));

    for (auto& item : chunks_) {
        LocalChunk& chunk = item.second;
        if (chunk.gpu_slot < 0) {
            continue;
        }
        if (!dirty_slots[static_cast<size_t>(chunk.gpu_slot)]) {
            continue;
        }

        chunk.materializeCpuStorage();
        CUDA_CHECK(cudaMemcpy(
            chunk.current.data(),
            d_chunk_voxels_ + static_cast<size_t>(chunk.gpu_slot) * VOXELS_PER_CHUNK,
            chunk_bytes,
            cudaMemcpyDeviceToHost));
        chunk.dirty = true;
        CUDA_CHECK(cudaMemset(d_dirty_flags_ + chunk.gpu_slot, 0, sizeof(uint8_t)));

        ++last_timing_.chunks_downloaded;
        last_timing_.bytes_downloaded += chunk_bytes;
    }
}

void CudaOctomapSortReduceWindow::uploadChunksAndHashTable() {
    buildActiveOrder();
    syncGpuChunksAndHashTable();
}

void CudaOctomapSortReduceWindow::downloadChunksAndDirtyFlags() {
    downloadDirtyChunksOnly();
}

}  // namespace cuda_octomap
