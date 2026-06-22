#pragma once

#include "cuda_octomap/types.h"

#include <tf2_ros/buffer.h>

#include <string>

namespace cuda_octomap {

// Load /tf_static and all /tf from a bag into a TF buffer.
bool loadBagTfBuffer(
    const std::string& bag_path,
    tf2_ros::Buffer& buffer,
    std::string* error_out = nullptr);

// Read the first sensor pose in map_frame from a rosbag (/tf_static + first /tf).
bool readInitialSensorPoseFromBag(
    const std::string& bag_path,
    const std::string& map_frame,
    const std::string& sensor_frame,
    Pose& out_pose,
    std::string* error_out = nullptr);

}  // namespace cuda_octomap
