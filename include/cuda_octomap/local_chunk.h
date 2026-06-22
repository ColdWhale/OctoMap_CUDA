#pragma once

#include "cuda_octomap/constants.h"

#include <cstdint>
#include <vector>

namespace cuda_octomap {

struct LocalChunk {
    uint64_t key = 0;
    std::vector<int32_t> base;
    std::vector<int32_t> current;
    bool dirty = false;
    int gpu_slot = -1;
    bool gpu_uploaded = false;
    bool cpu_lazy = false;

    explicit LocalChunk(uint64_t k = 0)
        : key(k), base(VOXELS_PER_CHUNK, 0), current(VOXELS_PER_CHUNK, 0) {}

    static LocalChunk CreateGpuRegistered(uint64_t k) {
        LocalChunk chunk;
        chunk.key = k;
        chunk.cpu_lazy = true;
        return chunk;
    }

    void materializeCpuStorage() {
        if (base.size() == VOXELS_PER_CHUNK) {
            return;
        }
        base.assign(VOXELS_PER_CHUNK, 0);
        current.assign(VOXELS_PER_CHUNK, 0);
        cpu_lazy = false;
    }

    bool canSkipGpuHostUpload() const {
        return cpu_lazy && base.empty();
    }
};

struct LocalChunkRef {
    uint64_t key;
    LocalChunk* chunk;
};

}  // namespace cuda_octomap
