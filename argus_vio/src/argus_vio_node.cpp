
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

#include <cv_bridge/cv_bridge.h>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <yaml-cpp/yaml.h>

#include "argus_vio/msckf.hpp"

namespace argus_vio {

class ArgusVioNode : public rclcpp::Node {
 public:
  ArgusVioNode() : Node("argus_vio_node") {
    declareParams();
    loadConfigFromYamlIfProvided();

    auto qos_imu = rclcpp::SensorDataQoS();
    auto qos_img = rclcpp::SensorDataQoS();

    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic_, qos_imu,
        std::bind(&ArgusVioNode::imuCb, this, std::placeholders::_1));
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
        image_topic_, qos_img,
        std::bind(&ArgusVioNode::imageCb, this, std::placeholders::_1));

    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(odom_topic_, 50);

    estimator_ = std::make_unique<Msckf>(intr_, cfg_, imu_noise_);

    RCLCPP_INFO(get_logger(),
                "Argus VIO running. image='%s' imu='%s' odom='%s' "
                "frames: '%s' -> '%s'",
                image_topic_.c_str(), imu_topic_.c_str(), odom_topic_.c_str(),
                global_frame_.c_str(), body_frame_.c_str());
  }

 private:
  void declareParams() {
    image_topic_ = declare_parameter<std::string>("image_topic", "/cam/image_raw");
    imu_topic_   = declare_parameter<std::string>("imu_topic",   "/imu");
    odom_topic_  = declare_parameter<std::string>("odom_topic",  "/vio/odometry");
    global_frame_ = declare_parameter<std::string>("global_frame", "global");
    body_frame_   = declare_parameter<std::string>("body_frame",   "imu");
    config_path_  = declare_parameter<std::string>("config_path",  "");

    intr_.fx = 460.0;
    intr_.fy = 460.0;
    intr_.cx = 320.0;
    intr_.cy = 240.0;
    intr_.dist.setZero();
    intr_.width = 640;
    intr_.height = 480;
    cfg_.max_clones = 15;
    cfg_.gravity = Vec3d(0.0, 0.0, -9.81);
  }

  void loadConfigFromYamlIfProvided() {
    if (config_path_.empty()) {
      RCLCPP_WARN(get_logger(),
                  "No config_path provided; using placeholder calibration. "
                  "Pass `-p config_path:=<file.yaml>` for real use.");
      return;
    }
    try {
      YAML::Node y = YAML::LoadFile(config_path_);
      auto cam = y["camera"];
      intr_.fx = cam["fx"].as<double>();
      intr_.fy = cam["fy"].as<double>();
      intr_.cx = cam["cx"].as<double>();
      intr_.cy = cam["cy"].as<double>();
      intr_.width  = cam["width"].as<int>(intr_.width);
      intr_.height = cam["height"].as<int>(intr_.height);
      auto d = cam["distortion"];
      for (int i = 0; i < 5 && i < static_cast<int>(d.size()); ++i)
        intr_.dist(i) = d[i].as<double>();

      if (cam["distortion_model"]) {
        const auto m = cam["distortion_model"].as<std::string>();
        if (m == "equidistant" || m == "fisheye" || m == "kb4") {
          intr_.dist_model = DistortionModel::kEquidistant;
        } else {
          intr_.dist_model = DistortionModel::kRadTan;
        }
      }

      auto in = y["imu"];
      imu_noise_.sigma_g  = in["gyro_noise"].as<double>(imu_noise_.sigma_g);
      imu_noise_.sigma_a  = in["accel_noise"].as<double>(imu_noise_.sigma_a);
      imu_noise_.sigma_bg = in["gyro_bias_walk"].as<double>(imu_noise_.sigma_bg);
      imu_noise_.sigma_ba = in["accel_bias_walk"].as<double>(imu_noise_.sigma_ba);

      auto ex = y["extrinsic"];
      if (ex && ex["q_ic"]) {
        auto q = ex["q_ic"];
        cfg_.q_ic = Quatd(q[0].as<double>(), q[1].as<double>(),
                          q[2].as<double>(), q[3].as<double>());
        cfg_.q_ic.normalize();
      }
      if (ex && ex["p_ic"]) {
        auto p = ex["p_ic"];
        cfg_.p_ic = Vec3d(p[0].as<double>(), p[1].as<double>(),
                          p[2].as<double>());
      }

      auto fp = y["filter"];
      if (fp) {
        cfg_.max_clones = fp["max_clones"].as<int>(cfg_.max_clones);
        cfg_.pix_noise  = fp["pixel_noise_norm"].as<double>(cfg_.pix_noise);
        cfg_.min_obs_for_update =
            fp["min_obs_for_update"].as<int>(cfg_.min_obs_for_update);
      }

      if (y["gravity"]) {
        auto g = y["gravity"];
        cfg_.gravity = Vec3d(g[0].as<double>(), g[1].as<double>(),
                             g[2].as<double>());
      }

      if (y["timeshift_cam_imu"]) {
        time_shift_cam_imu_ = y["timeshift_cam_imu"].as<double>();
      }
      RCLCPP_INFO(get_logger(), "Loaded calibration from %s", config_path_.c_str());
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "Failed to load config '%s': %s",
                   config_path_.c_str(), e.what());
    }
  }

  void imuCb(const sensor_msgs::msg::Imu::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mu_);
    ImuData m;
    m.t = rclcpp::Time(msg->header.stamp).seconds();
    m.gyro = Vec3d(msg->angular_velocity.x, msg->angular_velocity.y,
                   msg->angular_velocity.z);
    m.accel = Vec3d(msg->linear_acceleration.x, msg->linear_acceleration.y,
                    msg->linear_acceleration.z);
    estimator_->addImu(m);
  }

  void imageCb(const sensor_msgs::msg::Image::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mu_);
    cv::Mat gray;
    try {
      gray = cv_bridge::toCvCopy(msg, "mono8")->image;
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "cv_bridge: %s", e.what());
      return;
    }
    const double t = rclcpp::Time(msg->header.stamp).seconds() + time_shift_cam_imu_;
    estimator_->addImage(gray, t);
    if (estimator_->initialized()) publishOdometry();
  }

  void publishOdometry() {
    const auto out = estimator_->getOutput();
    const auto& imu_state = estimator_->imuState();
    const Eigen::Matrix<double, 15, 15> P = estimator_->imuCovariance();

    nav_msgs::msg::Odometry odom;
    odom.header.stamp = rclcpp::Time(static_cast<int64_t>(out.t * 1e9));
    odom.header.frame_id = global_frame_;
    odom.child_frame_id = body_frame_;

    odom.pose.pose.position.x = out.p_wb.x();
    odom.pose.pose.position.y = out.p_wb.y();
    odom.pose.pose.position.z = out.p_wb.z();
    odom.pose.pose.orientation.w = out.q_wb.w();
    odom.pose.pose.orientation.x = out.q_wb.x();
    odom.pose.pose.orientation.y = out.q_wb.y();
    odom.pose.pose.orientation.z = out.q_wb.z();

    Eigen::Matrix<double, 6, 6> Pose6 = Eigen::Matrix<double, 6, 6>::Zero();
    Pose6.block<3, 3>(0, 0) = P.block<3, 3>(3, 3);
    Pose6.block<3, 3>(0, 3) = P.block<3, 3>(3, 0);
    Pose6.block<3, 3>(3, 0) = P.block<3, 3>(0, 3);
    Pose6.block<3, 3>(3, 3) = P.block<3, 3>(0, 0);
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c)
        odom.pose.covariance[6 * r + c] = Pose6(r, c);

    const Mat3d R_wb = out.q_wb.toRotationMatrix();
    const Vec3d v_b = R_wb.transpose() * out.v_wb;

    const Vec3d w_b = estimator_->latestImu().gyro - imu_state.bg;

    odom.twist.twist.linear.x  = v_b.x();
    odom.twist.twist.linear.y  = v_b.y();
    odom.twist.twist.linear.z  = v_b.z();
    odom.twist.twist.angular.x = w_b.x();
    odom.twist.twist.angular.y = w_b.y();
    odom.twist.twist.angular.z = w_b.z();

    const Mat3d Cov_vw = P.block<3, 3>(6, 6);
    const Mat3d Cov_vb = R_wb.transpose() * Cov_vw * R_wb;

    const auto& noise = estimator_->imuNoise();
    constexpr double kAssumedImuRateHz = 200.0;
    const double gyro_var =
        noise.sigma_g * noise.sigma_g * kAssumedImuRateHz;
    Mat3d Cov_w = P.block<3, 3>(9, 9) + Mat3d::Identity() * gyro_var;

    Eigen::Matrix<double, 6, 6> Twist6 = Eigen::Matrix<double, 6, 6>::Zero();
    Twist6.block<3, 3>(0, 0) = Cov_vb;
    Twist6.block<3, 3>(3, 3) = Cov_w;
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 6; ++c)
        odom.twist.covariance[6 * r + c] = Twist6(r, c);

    odom_pub_->publish(odom);
  }

  std::mutex mu_;
  std::string image_topic_, imu_topic_, odom_topic_;
  std::string global_frame_, body_frame_, config_path_;
  double time_shift_cam_imu_{0.0};

  CameraIntrinsics intr_;
  ImuNoise imu_noise_;
  MsckfConfig cfg_;
  std::unique_ptr<Msckf> estimator_;

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
};

}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<argus_vio::ArgusVioNode>());
  rclcpp::shutdown();
  return 0;
}
