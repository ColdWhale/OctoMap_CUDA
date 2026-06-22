#include "bag_pose.h"
#include "cuda_octomap/cuda_check.h"
#include "cuda_octomap/fake_scan.h"
#include "cuda_octomap/window.h"
#include "simulated_scan.h"

#include <octomap/OcTree.h>

#include <geometry_msgs/TransformStamped.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace {

using cuda_octomap::CudaOctomapSortReduceWindow;
using cuda_octomap::Pose;
using cuda_octomap::Vec3;

struct RosDemoConfig {
    double resolution = 0.20;//0.05;
    double max_range = 20.0;//7.0;
    // retention_*_m are half-widths from center (total AABB = 2x per axis).
    double retention_x_m = 51.2;
    double retention_y_m = 51.2;
    double retention_z_m = 25.6;
    std::string map_frame = "world";//"map";
    std::string sensor_frame;
    //std::string lidar_topic = "/points";
    std::string lidar_topic = "/kitti/velo/pointcloud4";
    std::string output_map_path = "cuda_sort_reduce_global_result.bt";
    bool print_stats = true;
    int decimate_stride = 1;
    bool use_fake_scan = false;
    bool run_benchmark = false;
    int sim_points = 1 << 17;
    int benchmark_frames = 9;
    double fake_scan_radius = 5.0;
    int fake_points_per_layer = 240;
    bool benchmark_stationary = false;
    bool use_dense_window_init = true;
    bool run_bag_benchmark = false;
    std::string bag_path;
    bool use_bag_init_pose = true;
    bool test_bag_pose = false;
    double idle_timeout_sec = 2.0;
    // Host-side OctoMap writeback throttling (GPU insert path unchanged).
    int export_every_n_center_moves = 4;
    int update_inner_every_n_export_batches = 2;
    int export_pending_chunk_limit = 1024;
};

RosDemoConfig loadConfig(ros::NodeHandle& pnh) {
    RosDemoConfig cfg;
    pnh.param("resolution", cfg.resolution, cfg.resolution);
    pnh.param("max_range", cfg.max_range, cfg.max_range);
    pnh.param("retention_x_m", cfg.retention_x_m, cfg.retention_x_m);
    pnh.param("retention_y_m", cfg.retention_y_m, cfg.retention_y_m);
    pnh.param("retention_z_m", cfg.retention_z_m, cfg.retention_z_m);
    pnh.param("map_frame", cfg.map_frame, cfg.map_frame);
    pnh.param("sensor_frame", cfg.sensor_frame, cfg.sensor_frame);
    pnh.param("lidar_topic", cfg.lidar_topic, cfg.lidar_topic);
    pnh.param("output_map_path", cfg.output_map_path, cfg.output_map_path);
    pnh.param("print_stats", cfg.print_stats, cfg.print_stats);
    pnh.param("decimate_stride", cfg.decimate_stride, cfg.decimate_stride);
    pnh.param("use_fake_scan", cfg.use_fake_scan, cfg.use_fake_scan);
    pnh.param("run_benchmark", cfg.run_benchmark, cfg.run_benchmark);
    pnh.param("sim_points", cfg.sim_points, cfg.sim_points);
    pnh.param("benchmark_frames", cfg.benchmark_frames, cfg.benchmark_frames);
    pnh.param("fake_scan_radius", cfg.fake_scan_radius, cfg.fake_scan_radius);
    pnh.param("fake_points_per_layer", cfg.fake_points_per_layer, cfg.fake_points_per_layer);
    pnh.param("benchmark_stationary", cfg.benchmark_stationary, cfg.benchmark_stationary);
    pnh.param("use_dense_window_init", cfg.use_dense_window_init, cfg.use_dense_window_init);
    pnh.param("run_bag_benchmark", cfg.run_bag_benchmark, cfg.run_bag_benchmark);
    pnh.param("bag_path", cfg.bag_path, cfg.bag_path);
    pnh.param("use_bag_init_pose", cfg.use_bag_init_pose, cfg.use_bag_init_pose);
    pnh.param("test_bag_pose", cfg.test_bag_pose, cfg.test_bag_pose);
    pnh.param("idle_timeout_sec", cfg.idle_timeout_sec, cfg.idle_timeout_sec);
    pnh.param("export_every_n_center_moves", cfg.export_every_n_center_moves, cfg.export_every_n_center_moves);
    pnh.param(
        "update_inner_every_n_export_batches",
        cfg.update_inner_every_n_export_batches,
        cfg.update_inner_every_n_export_batches);
    pnh.param("export_pending_chunk_limit", cfg.export_pending_chunk_limit, cfg.export_pending_chunk_limit);
    return cfg;
}

CudaOctomapSortReduceWindow makeWindow(octomap::OcTree& tree, const RosDemoConfig& cfg) {
    return CudaOctomapSortReduceWindow(
        tree,
        cfg.resolution,
        cfg.retention_x_m,
        cfg.retention_y_m,
        cfg.retention_z_m,
        cfg.max_range,
        cfg.export_every_n_center_moves,
        cfg.update_inner_every_n_export_batches,
        cfg.export_pending_chunk_limit);
}

bool parseBagPathFromArgv(int argc, char** argv, std::string& bag_path_out) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.empty() || arg[0] == '_') {
            continue;
        }
        if (arg.find(":=") != std::string::npos) {
            continue;
        }
        if (arg.size() >= 4 && arg.compare(arg.size() - 4, 4, ".bag") == 0) {
            bag_path_out = arg;
            return true;
        }
    }
    return false;
}

Pose poseFromTransform(const geometry_msgs::Transform& t) {
    return {t.translation.x, t.translation.y, t.translation.z};
}

Vec3 transformPoint(const geometry_msgs::Transform& t, float x, float y, float z) {
    geometry_msgs::PointStamped in;
    in.point.x = x;
    in.point.y = y;
    in.point.z = z;

    geometry_msgs::TransformStamped tf;
    tf.transform = t;

    geometry_msgs::PointStamped out;
    tf2::doTransform(in, out, tf);
    return {out.point.x, out.point.y, out.point.z};
}

bool cloudToMapPoints(
    const sensor_msgs::PointCloud2& cloud,
    const geometry_msgs::Transform& cloud_to_map,
    int decimate_stride,
    std::vector<Vec3>& points_out
) {
    if (decimate_stride < 1) {
        decimate_stride = 1;
    }

    sensor_msgs::PointCloud2ConstIterator<float> iter_x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iter_y(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iter_z(cloud, "z");

    points_out.clear();
    points_out.reserve(cloud.width * cloud.height / static_cast<size_t>(decimate_stride));

    size_t idx = 0;
    for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z, ++idx) {
        if (idx % static_cast<size_t>(decimate_stride) != 0) {
            continue;
        }
        if (!std::isfinite(*iter_x) || !std::isfinite(*iter_y) || !std::isfinite(*iter_z)) {
            continue;
        }
        points_out.push_back(transformPoint(cloud_to_map, *iter_x, *iter_y, *iter_z));
    }
    return !points_out.empty();
}

struct ScanSanity {
    double min_range_m = 0.0;
    double max_range_m = 0.0;
    double mean_range_m = 0.0;
    size_t out_of_range = 0;
};

ScanSanity checkSimulatedScan(
    const std::vector<Vec3>& cloud,
    const Pose& pose,
    double max_range_m,
    double min_range_fraction
) {
    ScanSanity sanity;
    if (cloud.empty()) {
        return sanity;
    }

    const double min_allowed = std::max(0.0, min_range_fraction) * max_range_m;
    const double max_allowed = max_range_m + 1e-3;
    double sum = 0.0;

    sanity.min_range_m = std::numeric_limits<double>::max();
    sanity.max_range_m = 0.0;

    for (const Vec3& p : cloud) {
        const double dx = p.x - pose.x;
        const double dy = p.y - pose.y;
        const double dz = p.z - pose.z;
        const double range = std::sqrt(dx * dx + dy * dy + dz * dz);
        sanity.min_range_m = std::min(sanity.min_range_m, range);
        sanity.max_range_m = std::max(sanity.max_range_m, range);
        sum += range;
        if (range + 1e-6 < min_allowed || range > max_allowed) {
            ++sanity.out_of_range;
        }
    }

    sanity.mean_range_m = sum / static_cast<double>(cloud.size());
    return sanity;
}

bool insertStatsLookValid(
    const CudaOctomapSortReduceWindow& window,
    const cuda_octomap::InsertTimingMs& timing,
    int expected_rays
) {
    if (timing.total_ms <= 0.0) {
        return false;
    }
    if (window.lastNumRays() != expected_rays) {
        return false;
    }
    if (window.lastRawUpdates() <= 0 || window.lastUniqueUpdates() <= 0) {
        return false;
    }
    if (window.lastUniqueUpdates() > window.lastRawUpdates()) {
        return false;
    }
    if (window.lastDroppedUpdates() < 0 || window.lastAppliedUpdates() < 0) {
        return false;
    }
    return window.lastAppliedUpdates() + window.lastDroppedUpdates() == window.lastUniqueUpdates();
}

double percentOf(double part, double whole) {
    return whole > 0.0 ? 100.0 * part / whole : 0.0;
}

void logInsertTiming(
    size_t frame,
    size_t num_points,
    const CudaOctomapSortReduceWindow& window
) {
    const cuda_octomap::InsertTimingMs& t = window.lastInsertTiming();
    ROS_INFO(
        "cloud %zu: points=%zu insert_ms=%.2f (upload=%.2f raycast=%.2f sort=%.2f reduce=%.2f "
        "apply=%.2f download=%.2f window=%.2f key_pack=%.2f) dropped=%d applied=%d active=%zu",
        frame,
        num_points,
        t.total_ms,
        t.upload_ms,
        t.raycast_ms,
        t.sort_ms,
        t.reduce_ms,
        t.apply_ms,
        t.download_ms,
        t.window_ms,
        t.key_pack_ms,
        window.lastDroppedUpdates(),
        window.lastAppliedUpdates(),
        window.activeChunkCount());
}

void flushMap(CudaOctomapSortReduceWindow& window, octomap::OcTree& tree, const RosDemoConfig& cfg) {
    window.flushAllToOctomap();
    tree.writeBinary(cfg.output_map_path);
    ROS_INFO("Flushed map to %s (%zu nodes)", cfg.output_map_path.c_str(), tree.size());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void runFakeScanDemo(const RosDemoConfig& cfg) {
    ROS_WARN("use_fake_scan=true: running built-in fake trajectory instead of LiDAR subscription");

    octomap::OcTree tree(cfg.resolution);
    CudaOctomapSortReduceWindow window = makeWindow(tree, cfg);

    const std::vector<Pose> path = {
        {0.0, 0.0, 1.0},
        {0.8, 0.3, 1.0},
        {1.8, 0.9, 1.0},
        {3.2, 1.6, 1.0},
        {5.0, 2.7, 1.0},
        {7.5, 4.0, 1.0},
        {10.0, 6.0, 1.0},
        {7.0, 8.0, 1.0},
        {4.0, 7.0, 1.0}
    };

    for (size_t i = 0; i < path.size(); ++i) {
        auto cloud = cuda_octomap::makeFakeScan(path[i], cfg.fake_scan_radius, cfg.fake_points_per_layer);
        window.insertPointCloud(path[i], cloud);
        if (cfg.print_stats) {
            window.printStats("after fake scan " + std::to_string(i));
        }
    }

    flushMap(window, tree, cfg);
}

void runBenchmarkDemo(const RosDemoConfig& cfg) {
    const int num_points = std::max(1, cfg.sim_points);
    const int num_frames = std::max(1, cfg.benchmark_frames);

    ROS_WARN("run_benchmark=true: %d points/frame, max_range=%.1fm, frames=%d%s%s",
             num_points, cfg.max_range, num_frames,
             cfg.benchmark_stationary ? " (stationary pose)" : "",
             cfg.use_dense_window_init ? " (dense window init)" : "");
    std::cout << "library: " << CudaOctomapSortReduceWindow::libraryBuildId() << '\n';
    std::cout << "retention half-widths (m): "
              << cfg.retention_x_m << " x " << cfg.retention_y_m << " x " << cfg.retention_z_m
              << "  => AABB "
              << (2.0 * cfg.retention_x_m) << " x "
              << (2.0 * cfg.retention_y_m) << " x "
              << (2.0 * cfg.retention_z_m) << " m\n";
    std::cout << "host export throttle: export_every_n_center_moves="
              << cfg.export_every_n_center_moves
              << " update_inner_every_n_export_batches="
              << cfg.update_inner_every_n_export_batches
              << " export_pending_chunk_limit=" << cfg.export_pending_chunk_limit << '\n';

    octomap::OcTree tree(cfg.resolution);
    CudaOctomapSortReduceWindow window = makeWindow(tree, cfg);

    const std::vector<Pose> path = {
        {0.0, 0.0, 1.0},
        {0.8, 0.3, 1.0},
        {1.8, 0.9, 1.0},
        {3.2, 1.6, 1.0},
        {5.0, 2.7, 1.0},
        {7.5, 4.0, 1.0},
        {10.0, 6.0, 1.0},
        {7.0, 8.0, 1.0},
        {4.0, 7.0, 1.0}
    };

    double total_ms = 0.0;
    double min_ms = std::numeric_limits<double>::max();
    double max_ms = 0.0;

    cuda_octomap::InsertTimingMs avg{};
    ScanSanity scan_sanity{};
    int64_t total_dropped = 0;
    int64_t total_applied = 0;
    int64_t sum_chunks_uploaded = 0;
    int64_t sum_chunks_downloaded = 0;
    uint64_t sum_bytes_uploaded = 0;
    uint64_t sum_bytes_downloaded = 0;
    int64_t sum_chunks_fast_imported = 0;
    int64_t sum_chunks_octomap_imported = 0;
    size_t final_active_chunks = 0;
    bool last_frame_valid = false;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "frame\tpoints\ttotal_ms\twindow_ms\tkey_pack_ms\tupload_ms\t"
              << "raycast_ms\tsort_ms\treduce_ms\tapply_ms\tdownload_ms\t"
              << "up_ch\tdn_ch\tactive\tdrop\tapply\trays\traw\tunique\n";

    const Pose& warmup_pose = cfg.benchmark_stationary ? path.front() : path[0];
    const auto warmup_start = std::chrono::steady_clock::now();
    if (cfg.use_dense_window_init) {
        window.initializeDenseRetentionWindow(warmup_pose);
    } else {
        window.initializeEmptyGpuWindow(warmup_pose);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double warmup_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - warmup_start)
                                 .count();
    if (cfg.use_dense_window_init) {
        std::cout << "Dense window init: " << warmup_ms << " ms, slots="
                  << window.denseWindowSlotCount() << ", active_chunks="
                  << window.activeChunkCount() << ", pool_capacity="
                  << window.gpuPoolSlotCapacity() << '\n';
    } else {
        std::cout << "GPU warmup: " << warmup_ms << " ms, pool_slots="
                  << window.gpuPoolSlotCapacity() << '\n';
    }

    for (int frame = 0; frame < num_frames; ++frame) {
        const Pose& pose = cfg.benchmark_stationary
            ? path.front()
            : path[static_cast<size_t>(frame % static_cast<int>(path.size()))];
        const auto cloud = cuda_octomap::makeSimulatedScan(
            pose, cfg.max_range, static_cast<std::size_t>(num_points));
        if (frame == 0) {
            scan_sanity = checkSimulatedScan(cloud, pose, cfg.max_range, 0.05);
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        window.insertPointCloud(pose, cloud);
        CUDA_CHECK(cudaDeviceSynchronize());

        const cuda_octomap::InsertTimingMs& t = window.lastInsertTiming();
        total_ms += t.total_ms;
        min_ms = std::min(min_ms, t.total_ms);
        max_ms = std::max(max_ms, t.total_ms);

        avg.window_ms += t.window_ms;
        avg.key_pack_ms += t.key_pack_ms;
        avg.upload_ms += t.upload_ms;
        avg.import_ms += t.import_ms;
        avg.gpu_upload_ms += t.gpu_upload_ms;
        avg.raycast_ms += t.raycast_ms;
        avg.sort_ms += t.sort_ms;
        avg.reduce_ms += t.reduce_ms;
        avg.apply_ms += t.apply_ms;
        avg.download_ms += t.download_ms;
        avg.total_ms += t.total_ms;
        avg.chunks_uploaded += t.chunks_uploaded;
        avg.chunks_downloaded += t.chunks_downloaded;
        sum_chunks_uploaded += t.chunks_uploaded;
        sum_chunks_downloaded += t.chunks_downloaded;
        sum_bytes_uploaded += t.bytes_uploaded;
        sum_bytes_downloaded += t.bytes_downloaded;
        sum_chunks_fast_imported += t.chunks_fast_imported;
        sum_chunks_octomap_imported += t.chunks_octomap_imported;
        total_dropped += window.lastDroppedUpdates();
        total_applied += window.lastAppliedUpdates();
        final_active_chunks = window.activeChunkCount();
        last_frame_valid = insertStatsLookValid(window, t, num_points);

        const double phase_sum = t.window_ms + t.key_pack_ms + t.upload_ms + t.raycast_ms +
                                 t.sort_ms + t.reduce_ms + t.apply_ms + t.download_ms;

        std::cout << frame << '\t'
                  << cloud.size() << '\t'
                  << t.total_ms << '\t'
                  << t.window_ms << '\t'
                  << t.key_pack_ms << '\t'
                  << t.upload_ms << '\t'
                  << t.raycast_ms << '\t'
                  << t.sort_ms << '\t'
                  << t.reduce_ms << '\t'
                  << t.apply_ms << '\t'
                  << t.download_ms << '\t'
                  << t.chunks_uploaded << '\t'
                  << t.chunks_downloaded << '\t'
                  << window.activeChunkCount() << '\t'
                  << window.lastDroppedUpdates() << '\t'
                  << window.lastAppliedUpdates() << '\t'
                  << window.lastNumRays() << '\t'
                  << window.lastRawUpdates() << '\t'
                  << window.lastUniqueUpdates() << '\t'
                  << "  (phase_sum=" << phase_sum << ")\n";
    }

    const double n = static_cast<double>(num_frames);
    avg.window_ms /= n;
    avg.key_pack_ms /= n;
    avg.upload_ms /= n;
    avg.import_ms /= n;
    avg.gpu_upload_ms /= n;
    avg.raycast_ms /= n;
    avg.sort_ms /= n;
    avg.reduce_ms /= n;
    avg.apply_ms /= n;
    avg.download_ms /= n;
    avg.total_ms /= n;
    const int avg_chunks_uploaded = static_cast<int>(static_cast<double>(sum_chunks_uploaded) / n + 0.5);
    const int avg_chunks_downloaded = static_cast<int>(static_cast<double>(sum_chunks_downloaded) / n + 0.5);
    const int avg_chunks_fast_imported = static_cast<int>(static_cast<double>(sum_chunks_fast_imported) / n + 0.5);
    const int avg_chunks_octomap_imported =
        static_cast<int>(static_cast<double>(sum_chunks_octomap_imported) / n + 0.5);
    const uint64_t avg_bytes_uploaded = static_cast<uint64_t>(static_cast<double>(sum_bytes_uploaded) / n + 0.5);
    const uint64_t avg_bytes_downloaded = static_cast<uint64_t>(static_cast<double>(sum_bytes_downloaded) / n + 0.5);

    const double avg_ms = total_ms / n;
    const double other_ms = avg.total_ms - avg.raycast_ms;

    std::cout << "\nSummary: frames=" << num_frames
              << " points/frame=" << num_points
              << " max_range=" << cfg.max_range << "m"
              << " resolution=" << cfg.resolution << "m\n";
    std::cout << "total insert: avg=" << avg_ms
              << "ms min=" << min_ms
              << "ms max=" << max_ms << "ms\n";
    std::cout << "\nPer-phase average (ms):\n";
    std::cout << "  window (evict/sync):           " << avg.window_ms << '\n';
    std::cout << "  key_pack (CPU end keys):       " << avg.key_pack_ms << '\n';
    std::cout << "  upload (import + GPU):         " << avg.upload_ms << '\n';
    std::cout << "    CPU import (parallel):       " << avg.import_ms
              << "  (fast=" << avg_chunks_fast_imported
              << " octomap=" << avg_chunks_octomap_imported << " chunks/frame)\n";
    std::cout << "    GPU chunk sync (H2D+hash):   " << avg.gpu_upload_ms
              << "  (" << avg_chunks_uploaded << " chunks, "
              << (avg_bytes_uploaded / (1024 * 1024)) << " MiB/frame avg)\n";
    std::cout << "  raycast (GPU emit):            " << avg.raycast_ms
              << "  (" << percentOf(avg.raycast_ms, avg.total_ms) << "%)\n";
    std::cout << "  sort:                          " << avg.sort_ms
              << "  (" << percentOf(avg.sort_ms, avg.total_ms) << "%)\n";
    std::cout << "  reduce:                        " << avg.reduce_ms
              << "  (" << percentOf(avg.reduce_ms, avg.total_ms) << "%)\n";
    std::cout << "  apply (GPU):                   " << avg.apply_ms
              << "  (" << percentOf(avg.apply_ms, avg.total_ms) << "%)\n";
    std::cout << "  download (dirty chunks D2H):   " << avg.download_ms
              << "  (" << percentOf(avg.download_ms, avg.total_ms) << "%, "
              << avg_chunks_downloaded << " chunks, "
              << (avg_bytes_downloaded / (1024 * 1024)) << " MiB/frame avg)\n";
    std::cout << "  non-raycast total:             " << other_ms
              << "  (" << percentOf(other_ms, avg.total_ms) << "%)\n";

    const int expected_rays = num_points;
    const double expected_voxels_per_ray = 3.2 * cfg.max_range / cfg.resolution;
    const double expected_raw = static_cast<double>(expected_rays) * expected_voxels_per_ray;

    std::cout << "\nVerification:\n";
    std::cout << "  simulated scan points:         " << num_points
              << " (requested " << cfg.sim_points << ")\n";
    std::cout << "  scan range [m]:                "
              << scan_sanity.min_range_m << " .. " << scan_sanity.max_range_m
              << " mean=" << scan_sanity.mean_range_m
              << " out_of_range=" << scan_sanity.out_of_range << '\n';
    std::cout << "  rays packed:                   " << window.lastNumRays()
              << " (expect " << expected_rays << ")\n";
    std::cout << "  raw updates last frame:        " << window.lastRawUpdates()
              << " (~" << static_cast<int>(expected_raw) << " upper-ish bound)\n";
    std::cout << "  unique updates last frame:     " << window.lastUniqueUpdates() << '\n';
    std::cout << "  applied updates last frame:    " << window.lastAppliedUpdates()
              << "  dropped=" << window.lastDroppedUpdates() << '\n';
    std::cout << "  active GPU chunks last frame:  " << final_active_chunks << '\n';
    std::cout << "  total applied / dropped:       " << total_applied << " / " << total_dropped << '\n';

    if (!last_frame_valid) {
        std::cout << "  ERROR: insert stats look corrupt or incomplete.\n";
        std::cout << "         Rebuild BOTH targets from a clean tree:\n";
        std::cout << "           cd build && cmake .. && cmake --build . -j\n";
        std::cout << "         Then run ./cuda_octomap_sort_reduce_demo from build/.\n";
        std::cout << "         (Stale libcuda_octomap_sort_reduce.so causes zero/negative garbage.)\n";
    } else if (window.lastDroppedUpdates() > 0) {
        std::cout << "  WARNING: dropped updates > 0 — GPU hash missed chunks (should be 0).\n";
    } else {
        std::cout << "  OK: all unique updates applied (drop=0 on last frame).\n";
    }
    if (cfg.retention_x_m < cfg.max_range || cfg.retention_y_m < cfg.max_range ||
        cfg.retention_z_m < cfg.max_range) {
        std::cout << "  NOTE: retention (" << cfg.retention_x_m << "x" << cfg.retention_y_m
                  << "x" << cfg.retention_z_m << " m) < max_range (" << cfg.max_range
                  << " m): out-of-window voxels are exported then evicted each frame.\n";
    }
    if (last_frame_valid &&
        window.lastNumRays() == expected_rays &&
        scan_sanity.out_of_range == 0 &&
        window.lastDroppedUpdates() == 0) {
        std::cout << "  Overall: simulation + insert pipeline look consistent.\n";
    }

    std::cout << "\nNotes on patterns that look odd but are expected:\n";
    std::cout << "  - raw/unique counts repeat each frame: the simulated LiDAR is body-fixed;\n";
    std::cout << "    only the world translation changes, so voxel-step counts stay the same.\n";
    std::cout << "  - dn_ch > up_ch after frame 0: GPU keeps chunks resident; download touches\n";
    std::cout << "    all dirty chunks while upload only sends newly imported ones.\n";
    std::cout << "  - upload_ms = CPU import + GPU H2D/hash; fast import skips OctoMap reads.\n";
    std::cout << "  - octomap=N chunks re-imported from global tree after prior export.\n";
    std::cout << "  - phase_sum < total_ms: Thrust buffer allocation/sync is outside timed phases.\n";
    std::cout << "  - Use _benchmark_stationary:=true to see upload drop to ~0 after warmup.\n";

    ROS_INFO("Benchmark: raycast avg %.2f ms (%.1f%%), non-raycast avg %.2f ms, dropped(last)=%d",
             avg.raycast_ms, percentOf(avg.raycast_ms, avg.total_ms), other_ms,
             window.lastDroppedUpdates());
}

void runBagBenchmarkDemo(const RosDemoConfig& cfg) {
    const int num_frames = std::max(1, cfg.benchmark_frames);

    Pose init_pose{};
    std::string error;
    if (!cuda_octomap::readInitialSensorPoseFromBag(
            cfg.bag_path, cfg.map_frame, cfg.sensor_frame, init_pose, &error)) {
        throw std::runtime_error("readInitialSensorPoseFromBag: " + error);
    }

    ROS_WARN("run_bag_benchmark=true: bag=%s topic=%s frames=%d max_range=%.1fm%s",
             cfg.bag_path.c_str(),
             cfg.lidar_topic.c_str(),
             num_frames,
             cfg.max_range,
             cfg.use_dense_window_init ? " (dense window init)" : "");
    std::cout << "library: " << CudaOctomapSortReduceWindow::libraryBuildId() << '\n';
    std::cout << "retention half-widths (m): "
              << cfg.retention_x_m << " x " << cfg.retention_y_m << " x " << cfg.retention_z_m
              << "  => AABB "
              << (2.0 * cfg.retention_x_m) << " x "
              << (2.0 * cfg.retention_y_m) << " x "
              << (2.0 * cfg.retention_z_m) << " m\n";
    std::cout << "host export throttle: export_every_n_center_moves="
              << cfg.export_every_n_center_moves
              << " update_inner_every_n_export_batches="
              << cfg.update_inner_every_n_export_batches
              << " export_pending_chunk_limit=" << cfg.export_pending_chunk_limit << '\n';
    std::cout << std::fixed << std::setprecision(6)
              << "initial pose (first /tf): x=" << init_pose.x
              << " y=" << init_pose.y << " z=" << init_pose.z << '\n';

    octomap::OcTree tree(cfg.resolution);
    CudaOctomapSortReduceWindow window = makeWindow(tree, cfg);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "frame\tpoints\ttotal_ms\twindow_ms\tkey_pack_ms\tupload_ms\t"
              << "raycast_ms\tsort_ms\treduce_ms\tapply_ms\tdownload_ms\t"
              << "up_ch\tdn_ch\tactive\tdrop\tapply\trays\traw\tunique\n";

    const auto warmup_start = std::chrono::steady_clock::now();
    if (cfg.use_dense_window_init) {
        window.initializeDenseRetentionWindow(init_pose);
    } else {
        window.initializeEmptyGpuWindow(init_pose);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double warmup_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - warmup_start)
                                 .count();
    if (cfg.use_dense_window_init) {
        std::cout << "Dense window init: " << warmup_ms << " ms, slots="
                  << window.denseWindowSlotCount() << ", active_chunks="
                  << window.activeChunkCount() << ", pool_capacity="
                  << window.gpuPoolSlotCapacity() << '\n';
    } else {
        std::cout << "GPU warmup: " << warmup_ms << " ms, pool_slots="
                  << window.gpuPoolSlotCapacity() << '\n';
    }

    tf2_ros::Buffer tf_buffer(ros::Duration(0.0));
    if (!cuda_octomap::loadBagTfBuffer(cfg.bag_path, tf_buffer, &error)) {
        throw std::runtime_error("loadBagTfBuffer: " + error);
    }

    rosbag::Bag bag;
    bag.open(cfg.bag_path, rosbag::bagmode::Read);
    rosbag::View cloud_view(bag, rosbag::TopicQuery(cfg.lidar_topic));

    double total_ms = 0.0;
    double min_ms = std::numeric_limits<double>::max();
    double max_ms = 0.0;
    cuda_octomap::InsertTimingMs avg{};
    int64_t total_dropped = 0;
    int64_t total_applied = 0;
    int64_t sum_chunks_uploaded = 0;
    int64_t sum_chunks_downloaded = 0;
    uint64_t sum_bytes_uploaded = 0;
    uint64_t sum_bytes_downloaded = 0;
    int64_t sum_chunks_fast_imported = 0;
    int64_t sum_chunks_octomap_imported = 0;
    size_t final_active_chunks = 0;
    bool last_frame_valid = false;
    int last_point_count = 0;

    int frame = 0;
    for (const rosbag::MessageInstance& instance : cloud_view) {
        if (frame >= num_frames) {
            break;
        }

        const sensor_msgs::PointCloud2ConstPtr cloud_msg = instance.instantiate<sensor_msgs::PointCloud2>();
        if (!cloud_msg) {
            continue;
        }

        const std::string sensor_frame = cfg.sensor_frame.empty()
            ? cloud_msg->header.frame_id
            : cfg.sensor_frame;

        geometry_msgs::TransformStamped cloud_to_map_tf;
        geometry_msgs::TransformStamped sensor_to_map_tf;
        try {
            cloud_to_map_tf = tf_buffer.lookupTransform(
                cfg.map_frame,
                cloud_msg->header.frame_id,
                cloud_msg->header.stamp);
            sensor_to_map_tf = tf_buffer.lookupTransform(
                cfg.map_frame,
                sensor_frame,
                cloud_msg->header.stamp);
        } catch (const tf2::TransformException& ex) {
            ROS_WARN("Skipping cloud at t=%.3f: %s", cloud_msg->header.stamp.toSec(), ex.what());
            continue;
        }

        std::vector<Vec3> points_world;
        if (!cloudToMapPoints(
                *cloud_msg, cloud_to_map_tf.transform, cfg.decimate_stride, points_world)) {
            ROS_WARN("Skipping empty cloud at t=%.3f", cloud_msg->header.stamp.toSec());
            continue;
        }

        const Pose sensor_pose = poseFromTransform(sensor_to_map_tf.transform);
        last_point_count = static_cast<int>(points_world.size());

        CUDA_CHECK(cudaDeviceSynchronize());
        window.insertPointCloud(sensor_pose, points_world);
        CUDA_CHECK(cudaDeviceSynchronize());

        const cuda_octomap::InsertTimingMs& t = window.lastInsertTiming();
        total_ms += t.total_ms;
        min_ms = std::min(min_ms, t.total_ms);
        max_ms = std::max(max_ms, t.total_ms);

        avg.window_ms += t.window_ms;
        avg.key_pack_ms += t.key_pack_ms;
        avg.upload_ms += t.upload_ms;
        avg.import_ms += t.import_ms;
        avg.gpu_upload_ms += t.gpu_upload_ms;
        avg.raycast_ms += t.raycast_ms;
        avg.sort_ms += t.sort_ms;
        avg.reduce_ms += t.reduce_ms;
        avg.apply_ms += t.apply_ms;
        avg.download_ms += t.download_ms;
        avg.total_ms += t.total_ms;
        avg.chunks_uploaded += t.chunks_uploaded;
        avg.chunks_downloaded += t.chunks_downloaded;
        sum_chunks_uploaded += t.chunks_uploaded;
        sum_chunks_downloaded += t.chunks_downloaded;
        sum_bytes_uploaded += t.bytes_uploaded;
        sum_bytes_downloaded += t.bytes_downloaded;
        sum_chunks_fast_imported += t.chunks_fast_imported;
        sum_chunks_octomap_imported += t.chunks_octomap_imported;
        total_dropped += window.lastDroppedUpdates();
        total_applied += window.lastAppliedUpdates();
        final_active_chunks = window.activeChunkCount();
        last_frame_valid = insertStatsLookValid(window, t, last_point_count);

        const double phase_sum = t.window_ms + t.key_pack_ms + t.upload_ms + t.raycast_ms +
                                 t.sort_ms + t.reduce_ms + t.apply_ms + t.download_ms;

        std::cout << frame << '\t'
                  << points_world.size() << '\t'
                  << t.total_ms << '\t'
                  << t.window_ms << '\t'
                  << t.key_pack_ms << '\t'
                  << t.upload_ms << '\t'
                  << t.raycast_ms << '\t'
                  << t.sort_ms << '\t'
                  << t.reduce_ms << '\t'
                  << t.apply_ms << '\t'
                  << t.download_ms << '\t'
                  << t.chunks_uploaded << '\t'
                  << t.chunks_downloaded << '\t'
                  << window.activeChunkCount() << '\t'
                  << window.lastDroppedUpdates() << '\t'
                  << window.lastAppliedUpdates() << '\t'
                  << window.lastNumRays() << '\t'
                  << window.lastRawUpdates() << '\t'
                  << window.lastUniqueUpdates() << '\t'
                  << "  (phase_sum=" << phase_sum << ")\n";
        ++frame;
    }
    bag.close();

    if (frame == 0) {
        throw std::runtime_error("no point clouds processed from bag topic " + cfg.lidar_topic);
    }

    const double n = static_cast<double>(frame);
    avg.window_ms /= n;
    avg.key_pack_ms /= n;
    avg.upload_ms /= n;
    avg.import_ms /= n;
    avg.gpu_upload_ms /= n;
    avg.raycast_ms /= n;
    avg.sort_ms /= n;
    avg.reduce_ms /= n;
    avg.apply_ms /= n;
    avg.download_ms /= n;
    avg.total_ms /= n;
    const int avg_chunks_uploaded = static_cast<int>(static_cast<double>(sum_chunks_uploaded) / n + 0.5);
    const int avg_chunks_downloaded = static_cast<int>(static_cast<double>(sum_chunks_downloaded) / n + 0.5);
    const int avg_chunks_fast_imported = static_cast<int>(static_cast<double>(sum_chunks_fast_imported) / n + 0.5);
    const int avg_chunks_octomap_imported =
        static_cast<int>(static_cast<double>(sum_chunks_octomap_imported) / n + 0.5);
    const uint64_t avg_bytes_uploaded = static_cast<uint64_t>(static_cast<double>(sum_bytes_uploaded) / n + 0.5);
    const uint64_t avg_bytes_downloaded = static_cast<uint64_t>(static_cast<double>(sum_bytes_downloaded) / n + 0.5);

    const double avg_ms = total_ms / n;
    const double other_ms = avg.total_ms - avg.raycast_ms;

    std::cout << "\nSummary: frames=" << frame
              << " topic=" << cfg.lidar_topic
              << " max_range=" << cfg.max_range << "m"
              << " resolution=" << cfg.resolution << "m\n";
    std::cout << "total insert: avg=" << avg_ms
              << "ms min=" << min_ms
              << "ms max=" << max_ms << "ms\n";
    std::cout << "\nPer-phase average (ms):\n";
    std::cout << "  window (evict/sync):           " << avg.window_ms << '\n';
    std::cout << "  key_pack (CPU end keys):       " << avg.key_pack_ms << '\n';
    std::cout << "  upload (import + GPU):         " << avg.upload_ms << '\n';
    std::cout << "    CPU import (parallel):       " << avg.import_ms
              << "  (fast=" << avg_chunks_fast_imported
              << " octomap=" << avg_chunks_octomap_imported << " chunks/frame)\n";
    std::cout << "    GPU chunk sync (H2D+hash):   " << avg.gpu_upload_ms
              << "  (" << avg_chunks_uploaded << " chunks, "
              << (avg_bytes_uploaded / (1024 * 1024)) << " MiB/frame avg)\n";
    std::cout << "  raycast (GPU emit):            " << avg.raycast_ms
              << "  (" << percentOf(avg.raycast_ms, avg.total_ms) << "%)\n";
    std::cout << "  sort:                          " << avg.sort_ms
              << "  (" << percentOf(avg.sort_ms, avg.total_ms) << "%)\n";
    std::cout << "  reduce:                        " << avg.reduce_ms
              << "  (" << percentOf(avg.reduce_ms, avg.total_ms) << "%)\n";
    std::cout << "  apply (GPU):                   " << avg.apply_ms
              << "  (" << percentOf(avg.apply_ms, avg.total_ms) << "%)\n";
    std::cout << "  download (dirty chunks D2H):   " << avg.download_ms
              << "  (" << percentOf(avg.download_ms, avg.total_ms) << "%, "
              << avg_chunks_downloaded << " chunks, "
              << (avg_bytes_downloaded / (1024 * 1024)) << " MiB/frame avg)\n";
    std::cout << "  non-raycast total:             " << other_ms
              << "  (" << percentOf(other_ms, avg.total_ms) << "%)\n";

    std::cout << "\nVerification:\n";
    std::cout << "  points last frame:             " << last_point_count << '\n';
    std::cout << "  rays packed:                   " << window.lastNumRays() << '\n';
    std::cout << "  raw updates last frame:        " << window.lastRawUpdates() << '\n';
    std::cout << "  unique updates last frame:     " << window.lastUniqueUpdates() << '\n';
    std::cout << "  applied updates last frame:    " << window.lastAppliedUpdates()
              << "  dropped=" << window.lastDroppedUpdates() << '\n';
    std::cout << "  active GPU chunks last frame:  " << final_active_chunks << '\n';
    std::cout << "  total applied / dropped:       " << total_applied << " / " << total_dropped << '\n';

    if (!last_frame_valid) {
        std::cout << "  ERROR: insert stats look corrupt or incomplete.\n";
    } else if (window.lastDroppedUpdates() > 0) {
        std::cout << "  WARNING: dropped updates > 0 — GPU hash missed chunks (should be 0).\n";
    } else {
        std::cout << "  OK: all unique updates applied (drop=0 on last frame).\n";
    }

    flushMap(window, tree, cfg);

    ROS_INFO("Bag benchmark: raycast avg %.2f ms (%.1f%%), non-raycast avg %.2f ms, dropped(last)=%d",
             avg.raycast_ms, percentOf(avg.raycast_ms, avg.total_ms), other_ms,
             window.lastDroppedUpdates());
}

class LidarMapNode {
public:
    LidarMapNode(ros::NodeHandle& nh, const RosDemoConfig& cfg)
        : nh_(nh),
          cfg_(cfg),
          tree_(cfg.resolution),
          window_(makeWindow(tree_, cfg)),
          tf_buffer_(),
          tf_listener_(tf_buffer_)
    {
        if (!cfg_.bag_path.empty() && cfg_.use_bag_init_pose) {
            Pose init_pose{};
            std::string error;
            if (!cuda_octomap::readInitialSensorPoseFromBag(
                    cfg_.bag_path,
                    cfg_.map_frame,
                    cfg_.sensor_frame,
                    init_pose,
                    &error)) {
                throw std::runtime_error("bag init pose: " + error);
            }

            const auto t0 = std::chrono::steady_clock::now();
            if (cfg_.use_dense_window_init) {
                window_.initializeDenseRetentionWindow(init_pose);
            } else {
                window_.initializeEmptyGpuWindow(init_pose);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            const double init_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t0)
                                       .count();

            ROS_INFO(
                "Initialized from bag %s: pose=(%.3f, %.3f, %.3f) init_ms=%.1f slots=%zu active=%zu",
                cfg_.bag_path.c_str(),
                init_pose.x,
                init_pose.y,
                init_pose.z,
                init_ms,
                cfg_.use_dense_window_init ? window_.denseWindowSlotCount() : window_.gpuPoolSlotCapacity(),
                window_.activeChunkCount());
        }

        cloud_sub_ = nh_.subscribe(cfg_.lidar_topic, 50, &LidarMapNode::pointCloudCallback, this);
        ROS_INFO(
            "Host export throttle: export_every_n_center_moves=%d "
            "update_inner_every_n_export_batches=%d export_pending_chunk_limit=%d",
            cfg_.export_every_n_center_moves,
            cfg_.update_inner_every_n_export_batches,
            cfg_.export_pending_chunk_limit);

        ROS_INFO("Subscribed to %s (queue=50, waiting for point clouds)", cfg_.lidar_topic.c_str());
        ROS_INFO("map_frame=%s resolution=%.3f max_range=%.2f decimate_stride=%d",
                 cfg_.map_frame.c_str(), cfg_.resolution, cfg_.max_range, cfg_.decimate_stride);
        if (!cfg_.bag_path.empty() && cfg_.use_bag_init_pose) {
            ROS_INFO("Start rosbag AFTER this line: rosbag play --clock %s", cfg_.bag_path.c_str());
        }
        if (cfg_.idle_timeout_sec > 0.0) {
            ROS_INFO(
                "Idle shutdown enabled: %.2f s wall-clock without live %s after first message "
                "(WallRate; rosbag/--clock stop does not block exit)",
                cfg_.idle_timeout_sec,
                cfg_.lidar_topic.c_str());
        }
    }

    void warmUpTfListener(int max_iterations = 100) {
        ros::WallRate rate(100.0);
        for (int i = 0; i < max_iterations && ros::ok(); ++i) {
            ros::spinOnce();
            rate.sleep();
        }
    }

    void checkIdleTimeout() {
        if (cfg_.idle_timeout_sec <= 0.0) {
            return;
        }

        bool idle_expired = false;
        size_t frames = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!idle_timer_active_) {
                return;
            }
            const double idle_sec = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - last_topic_activity_wall_)
                                        .count();
            if (idle_sec < cfg_.idle_timeout_sec) {
                return;
            }
            idle_expired = true;
            frames = frame_count_;
            should_shutdown_ = true;
        }
        if (idle_expired) {
            if (frames == 0) {
                ROS_INFO(
                    "No live publisher on %s for %.2f s; shutting down.",
                    cfg_.lidar_topic.c_str(),
                    cfg_.idle_timeout_sec);
            } else {
                ROS_INFO(
                    "No live point clouds on %s for %.2f s (processed %zu frames); shutting down.",
                    cfg_.lidar_topic.c_str(),
                    cfg_.idle_timeout_sec,
                    frames);
            }
            ros::shutdown();
        }
    }

    bool shouldShutdown() const { return should_shutdown_; }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (flushed_) {
            return;
        }
        flushMap(window_, tree_, cfg_);
        flushed_ = true;
    }

private:
    void pointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& cloud_msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!idle_timer_active_) {
            idle_timer_active_ = true;
            last_topic_activity_wall_ = std::chrono::steady_clock::now();
        } else if (cloud_sub_.getNumPublishers() > 0) {
            last_topic_activity_wall_ = std::chrono::steady_clock::now();
        }

        try {
            const std::string sensor_frame = cfg_.sensor_frame.empty()
                ? cloud_msg->header.frame_id
                : cfg_.sensor_frame;

            geometry_msgs::TransformStamped cloud_to_map_tf;
            geometry_msgs::TransformStamped sensor_to_map_tf;
            try {
                cloud_to_map_tf = tf_buffer_.lookupTransform(
                    cfg_.map_frame,
                    cloud_msg->header.frame_id,
                    cloud_msg->header.stamp,
                    ros::Duration(0.5));
                sensor_to_map_tf = tf_buffer_.lookupTransform(
                    cfg_.map_frame,
                    sensor_frame,
                    cloud_msg->header.stamp,
                    ros::Duration(0.5));
            } catch (const tf2::TransformException& ex) {
                ROS_WARN_THROTTLE(2.0, "TF lookup failed: %s", ex.what());
                return;
            }

            std::vector<Vec3> points_world;
            if (!cloudToMapPoints(*cloud_msg, cloud_to_map_tf.transform, cfg_.decimate_stride, points_world)) {
                ROS_WARN_THROTTLE(2.0, "Point cloud has no valid points after filtering");
                return;
            }

            const Pose sensor_pose = poseFromTransform(sensor_to_map_tf.transform);
            window_.insertPointCloud(sensor_pose, points_world);
            ++frame_count_;
            got_first_cloud_ = true;

            logInsertTiming(frame_count_, points_world.size(), window_);
            if (cfg_.print_stats) {
                window_.printStats("after cloud " + std::to_string(frame_count_));
            }
        } catch (const std::exception& ex) {
            ROS_ERROR("Point cloud insert failed: %s", ex.what());
        }
    }

    ros::NodeHandle nh_;
    RosDemoConfig cfg_;
    octomap::OcTree tree_;
    CudaOctomapSortReduceWindow window_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    ros::Subscriber cloud_sub_;
    std::mutex mutex_;
    size_t frame_count_ = 0;
    bool flushed_ = false;
    bool got_first_cloud_ = false;
    bool idle_timer_active_ = false;
    bool should_shutdown_ = false;
    std::chrono::steady_clock::time_point last_topic_activity_wall_{};
};

}  // namespace

int main(int argc, char** argv) {
    try {
        ros::init(argc, argv, "cuda_octomap_sort_reduce_demo", ros::init_options::AnonymousName);
        ros::NodeHandle nh;
        ros::NodeHandle pnh("~");

        RosDemoConfig active_cfg = loadConfig(pnh);

        std::string argv_bag_path;
        if (parseBagPathFromArgv(argc, argv, argv_bag_path)) {
            if (active_cfg.bag_path.empty()) {
                active_cfg.bag_path = argv_bag_path;
            }
        }

        if (active_cfg.test_bag_pose) {
            if (active_cfg.bag_path.empty()) {
                ROS_FATAL("test_bag_pose requires bag_path (argv .bag or _bag_path:=...)");
                return EXIT_FAILURE;
            }
            Pose initial_pose{};
            std::string error;
            if (!cuda_octomap::readInitialSensorPoseFromBag(
                    active_cfg.bag_path,
                    active_cfg.map_frame,
                    active_cfg.sensor_frame,
                    initial_pose,
                    &error)) {
                ROS_FATAL("test_bag_pose failed: %s", error.c_str());
                return EXIT_FAILURE;
            }
            std::cout << std::fixed << std::setprecision(6)
                      << "bag_pose: " << active_cfg.bag_path << '\n'
                      << "map_frame: " << active_cfg.map_frame << '\n'
                      << "sensor: "
                      << (active_cfg.sensor_frame.empty() ? "velo_link4" : active_cfg.sensor_frame)
                      << '\n'
                      << "x=" << initial_pose.x << " y=" << initial_pose.y << " z=" << initial_pose.z
                      << '\n';
            return EXIT_SUCCESS;
        }

        if (active_cfg.run_bag_benchmark) {
            if (active_cfg.bag_path.empty()) {
                ROS_FATAL("run_bag_benchmark requires bag_path (argv .bag or _bag_path:=...)");
                return EXIT_FAILURE;
            }
            runBagBenchmarkDemo(active_cfg);
            return EXIT_SUCCESS;
        }

        if (active_cfg.run_benchmark) {
            runBenchmarkDemo(active_cfg);
            return EXIT_SUCCESS;
        }

        if (active_cfg.use_fake_scan) {
            runFakeScanDemo(active_cfg);
            return EXIT_SUCCESS;
        }

        if (!ros::master::check()) {
            ROS_FATAL("roscore is not running. Start roscore before launching LiDAR mode.");
            return EXIT_FAILURE;
        }

        if (!active_cfg.bag_path.empty()) {
            ros::param::set("/use_sim_time", true);
            ROS_WARN(
                "bag_path provided: set /use_sim_time=true. "
                "Play with: rosbag play --clock %s",
                active_cfg.bag_path.c_str());
        }

        LidarMapNode node(nh, active_cfg);
        node.warmUpTfListener();
        ros::WallRate idle_poll(50.0);
        while (ros::ok() && !node.shouldShutdown()) {
            ros::spinOnce();
            node.checkIdleTimeout();
            idle_poll.sleep();
        }
        node.shutdown();
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        ROS_FATAL("Exception: %s", e.what());
        return EXIT_FAILURE;
    }
}
