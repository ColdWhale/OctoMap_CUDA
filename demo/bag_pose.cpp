#include "bag_pose.h"

#include <ros/time.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <tf2_msgs/TFMessage.h>
#include <tf2_ros/buffer.h>

#include <stdexcept>

namespace cuda_octomap {

namespace {

bool setError(std::string* error_out, const std::string& msg) {
    if (error_out) {
        *error_out = msg;
    }
    return false;
}

void loadStaticTransforms(tf2_ros::Buffer& buffer, rosbag::Bag& bag) {
    rosbag::View view(bag, rosbag::TopicQuery("/tf_static"));
    if (view.begin() == view.end()) {
        throw std::runtime_error("bag has no /tf_static messages");
    }

    for (const rosbag::MessageInstance& instance : view) {
        const auto msg = instance.instantiate<tf2_msgs::TFMessage>();
        if (!msg) {
            continue;
        }
        for (const geometry_msgs::TransformStamped& tr : msg->transforms) {
            buffer.setTransform(tr, "bag_static", true);
        }
    }
}

void loadDynamicTransforms(tf2_ros::Buffer& buffer, rosbag::Bag& bag) {
    rosbag::View view(bag, rosbag::TopicQuery("/tf"));
    for (const rosbag::MessageInstance& instance : view) {
        const auto msg = instance.instantiate<tf2_msgs::TFMessage>();
        if (!msg) {
            continue;
        }
        for (const geometry_msgs::TransformStamped& tr : msg->transforms) {
            buffer.setTransform(tr, "bag_tf", false);
        }
    }
}

ros::Time firstMapTfStamp(tf2_ros::Buffer& buffer, rosbag::Bag& bag, const std::string& map_frame) {
    rosbag::View view(bag, rosbag::TopicQuery("/tf"));
    if (view.begin() == view.end()) {
        throw std::runtime_error("bag has no /tf messages");
    }

    for (const rosbag::MessageInstance& instance : view) {
        const auto msg = instance.instantiate<tf2_msgs::TFMessage>();
        if (!msg || msg->transforms.empty()) {
            continue;
        }
        for (const geometry_msgs::TransformStamped& tr : msg->transforms) {
            if (tr.header.frame_id == map_frame) {
                buffer.setTransform(tr, "bag_tf", false);
                return tr.header.stamp;
            }
        }
    }

    const auto msg = view.begin()->instantiate<tf2_msgs::TFMessage>();
    if (!msg || msg->transforms.empty()) {
        throw std::runtime_error("failed to parse first /tf");
    }
    buffer.setTransform(msg->transforms.front(), "bag_tf", false);
    return msg->transforms.front().header.stamp;
}

}  // namespace

bool loadBagTfBuffer(
    const std::string& bag_path,
    tf2_ros::Buffer& buffer,
    std::string* error_out
) {
    if (bag_path.empty()) {
        return setError(error_out, "bag_path is empty");
    }

    try {
        rosbag::Bag bag;
        bag.open(bag_path, rosbag::bagmode::Read);
        loadStaticTransforms(buffer, bag);
        loadDynamicTransforms(buffer, bag);
        bag.close();
        return true;
    } catch (const std::exception& ex) {
        return setError(error_out, ex.what());
    }
}

bool readInitialSensorPoseFromBag(
    const std::string& bag_path,
    const std::string& map_frame,
    const std::string& sensor_frame,
    Pose& out_pose,
    std::string* error_out
) {
    if (bag_path.empty()) {
        return setError(error_out, "bag_path is empty");
    }

    try {
        rosbag::Bag bag;
        bag.open(bag_path, rosbag::bagmode::Read);

        tf2_ros::Buffer buffer(ros::Duration(0.0));
        loadStaticTransforms(buffer, bag);
        const ros::Time stamp = firstMapTfStamp(buffer, bag, map_frame);

        const std::string sensor = sensor_frame.empty() ? "velo_link4" : sensor_frame;
        const geometry_msgs::TransformStamped sensor_tf =
            buffer.lookupTransform(map_frame, sensor, stamp);

        out_pose.x = sensor_tf.transform.translation.x;
        out_pose.y = sensor_tf.transform.translation.y;
        out_pose.z = sensor_tf.transform.translation.z;
        bag.close();
        return true;
    } catch (const std::exception& ex) {
        return setError(error_out, ex.what());
    }
}

}  // namespace cuda_octomap
