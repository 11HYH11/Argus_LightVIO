
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <deque>
#include <map>
#include <memory>
#include <vector>

namespace argus_vio {

using Vec2d = Eigen::Vector2d;
using Vec3d = Eigen::Vector3d;
using Vec4d = Eigen::Vector4d;
using VecXd = Eigen::VectorXd;
using Mat3d = Eigen::Matrix3d;
using Mat4d = Eigen::Matrix4d;
using MatXd = Eigen::MatrixXd;
using Quatd = Eigen::Quaterniond;
using Iso3d = Eigen::Isometry3d;

struct ImuData {
  double t{0.0};
  Vec3d gyro{Vec3d::Zero()};
  Vec3d accel{Vec3d::Zero()};
};

struct ImuNoise {
  double sigma_g{1.7e-4};
  double sigma_a{2.0e-3};
  double sigma_bg{1.9e-5};
  double sigma_ba{3.0e-3};
};

enum class DistortionModel {
  kRadTan = 0,
  kEquidistant = 1
};

struct CameraIntrinsics {
  double fx{0.0}, fy{0.0}, cx{0.0}, cy{0.0};

  Eigen::Matrix<double, 5, 1> dist{Eigen::Matrix<double, 5, 1>::Zero()};
  DistortionModel dist_model{DistortionModel::kRadTan};
  int width{640};
  int height{480};
};

struct ImuState {
  double t{0.0};
  Quatd q_wi{Quatd::Identity()};
  Vec3d p_wi{Vec3d::Zero()};
  Vec3d v_wi{Vec3d::Zero()};
  Vec3d bg{Vec3d::Zero()};
  Vec3d ba{Vec3d::Zero()};

  static constexpr int kErrSize = 15;
};

struct CamState {
  double t{0.0};
  Quatd q_wc{Quatd::Identity()};
  Vec3d p_wc{Vec3d::Zero()};
  size_t id{0};
};

struct Observation {
  size_t cam_state_id{0};
  Vec2d uv_n{Vec2d::Zero()};
  Vec2d uv_px{Vec2d::Zero()};
};

struct Feature {
  size_t id{0};

  std::vector<Observation> obs;
  Vec3d p_w{Vec3d::Zero()};
  bool triangulated{false};
};

struct VioOutput {
  double t{0.0};
  Quatd q_wb{Quatd::Identity()};
  Vec3d p_wb{Vec3d::Zero()};
  Vec3d v_wb{Vec3d::Zero()};
  bool valid{false};
};

}
