#pragma once

#include "cuda_octomap/export.h"
#include "cuda_octomap/local_chunk.h"
#include "cuda_octomap/types.h"

#include <octomap/OcTree.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cuda_octomap {

struct CUDA_OCTOMAP_API InsertTimingMs {
    double window_ms = 0.0;
    double key_pack_ms = 0.0;
    double upload_ms = 0.0;
    double import_ms = 0.0;
    double gpu_upload_ms = 0.0;
    double raycast_ms = 0.0;
    double sort_ms = 0.0;
    double reduce_ms = 0.0;
    double apply_ms = 0.0;
    double download_ms = 0.0;
    double total_ms = 0.0;
    int chunks_uploaded = 0;
    int chunks_downloaded = 0;
    int chunks_fast_imported = 0;
    int chunks_octomap_imported = 0;
    size_t bytes_uploaded = 0;
    size_t bytes_downloaded = 0;
};

class CUDA_OCTOMAP_API CudaOctomapSortReduceWindow {
public:
    CudaOctomapSortReduceWindow(
        octomap::OcTree& global_tree,
        double resolution,
        double retention_x_m,
        double retention_y_m,
        double retention_z_m,
        double max_range_m,
        int export_every_n_center_moves = 4,
        int update_inner_every_n_export_batches = 2,
        int export_pending_chunk_limit = 1024);

    ~CudaOctomapSortReduceWindow();

    CudaOctomapSortReduceWindow(const CudaOctomapSortReduceWindow&) = delete;
    CudaOctomapSortReduceWindow& operator=(const CudaOctomapSortReduceWindow&) = delete;

    bool worldToLeafKey(const Vec3& p, uint64_t& packed) const;

    // Pre-allocate a zero-filled GPU chunk pool for an empty map (call before first insert).
    void initializeEmptyGpuWindow(const Pose& initial_pose);

    // Pre-fill every chunk in the retention AABB with lazy entries, zero GPU slots, and hash table.
    void initializeDenseRetentionWindow(const Pose& initial_pose);

    size_t gpuPoolSlotCapacity() const;
    size_t denseWindowSlotCount() const;

    void insertPointCloud(const Pose& sensor_pose, const std::vector<Vec3>& points_world);

    void flushAllToOctomap();

    void printStats(const std::string& label) const;

    int lastNumRays() const;
    int lastRawUpdates() const;
    int lastUniqueUpdates() const;
    int lastDroppedUpdates() const;
    int lastAppliedUpdates() const;
    size_t activeChunkCount() const;
    const InsertTimingMs& lastInsertTiming() const;

    static const char* libraryBuildId();

private:
    int radiusChunks(double meters) const;
    bool insideRetention(uint64_t ck) const;
    void updateWindow(const Pose& pose);
    LocalChunk importChunkEmpty(uint64_t ck) const;
    LocalChunk importChunkFromOctomap(uint64_t ck) const;
    void exportChunk(LocalChunk& chunk);
    void queueEvictedChunk(LocalChunk& chunk);
    void flushPendingExports(bool force_inner_update);
    void maybeFlushPendingExports();
    void requestInnerOccupancyUpdate();
    static int nextPow2(int x);
    void buildActiveOrder();
    void freeDeviceBuffers();
    void updateRetentionGrid();
    int denseSlotFromChunkKey(uint64_t ck) const;
    void clearGpuSlot(int slot);
    void shiftGpuPoolByCenterDelta(int shift_i, int shift_j, int shift_k);
    void ensureGpuSlots();
    bool growDeviceBuffers(int required_slots);
    void ensureChunksForChunkKeys(const std::vector<uint64_t>& chunk_keys);
    void evictOutOfRetentionChunks();
    void syncGpuChunksAndHashTable();
    void buildDeviceHashTableFromChunks();
    int estimateGpuPoolSlots() const;
    void reserveZeroGpuPool(int slots);
    static uint64_t hostMix64(uint64_t x);
    void syncChunkFromGpuIfDirty(LocalChunk& chunk);
    void downloadDirtyChunksOnly();
    void uploadChunksAndHashTable();
    void downloadChunksAndDirtyFlags();

    octomap::OcTree& global_tree_;
    double resolution_ = 0.2;
    double retention_x_m_ = 8.0;
    double retention_y_m_ = 8.0;
    double retention_z_m_ = 2.0;
    double max_range_m_ = 6.0;
    int export_every_n_center_moves_ = 4;
    int update_inner_every_n_export_batches_ = 2;
    int export_pending_chunk_limit_ = 1024;
    int center_moves_since_last_export_ = 0;
    int export_batches_since_inner_update_ = 0;
    LeafKeyParams leaf_key_params_;
    uint32_t epoch_ = 0;

    bool has_center_ = false;
    uint64_t center_chunk_ = 0;

    std::unordered_map<uint64_t, LocalChunk> chunks_;
    std::unordered_set<uint64_t> octomap_seeded_chunks_;
    std::vector<LocalChunk> pending_export_chunks_;
    std::vector<LocalChunkRef> active_order_;

    int32_t* d_chunk_voxels_ = nullptr;
    uint8_t* d_dirty_flags_ = nullptr;
    DeviceChunkHashEntry* d_chunk_table_ = nullptr;
    int device_chunk_capacity_ = 0;
    int chunk_table_capacity_ = 0;
    int next_gpu_slot_ = 0;
    int retention_rx_ = 0;
    int retention_ry_ = 0;
    int retention_rz_ = 0;
    int retention_nx_ = 0;
    int retention_ny_ = 0;
    int retention_nz_ = 0;
    int fixed_pool_capacity_ = 0;
    bool fixed_gpu_pool_ = false;
    bool gpu_hash_stale_ = true;
    bool gpu_pool_zeroed_ = false;
    bool dense_window_initialized_ = false;
    size_t dense_window_slot_count_ = 0;
    size_t gpu_bytes_used_ = 0;

    size_t imported_total_ = 0;
    size_t exported_total_ = 0;
    int last_num_rays_ = 0;
    int last_raw_updates_ = 0;
    int last_unique_updates_ = 0;
    int last_dropped_updates_ = 0;
    int last_applied_updates_ = 0;
    InsertTimingMs last_timing_;
};

}  // namespace cuda_octomap
