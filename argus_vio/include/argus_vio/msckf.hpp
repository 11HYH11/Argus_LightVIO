
#pragma once

#include <map>
#include <memory>

#include "argus_vio/feature_tracker.hpp"
#include "argus_vio/imu_processor.hpp"
#include "argus_vio/types.hpp"

namespace argus_vio {

struct MsckfConfig {
  int max_clones{15};
  int min_obs_for_update{4};
  double pix_noise{1.0 / 350.0};
  double chi2_thresh_factor{2.5};
  bool enable_qr_compression{true};
  Vec3d gravity{Vec3d(0.0, 0.0, -9.81)};

  Quatd q_ic{Quatd::Identity()};
  Vec3d p_ic{Vec3d::Zero()};
};

class Msckf {
 public:
  Msckf(const CameraIntrinsics& intr, const MsckfConfig& cfg,
        const ImuNoise& imu_noise);

  bool initialized() const { return initialized_; }

  void addImu(const ImuData& m);

  void addImage(const cv::Mat& gray, double timestamp);

  VioOutput getOutput() const;

  const ImuState& imuState() const { return imu_; }

  Eigen::Matrix<double, 15, 15> imuCovariance() const {
    if (cov_.rows() < 15) return Eigen::Matrix<double, 15, 15>::Zero();
    return cov_.topLeftCorner<15, 15>();
  }

  const ImuData& latestImu() const { return latest_imu_; }

  const ImuNoise& imuNoise() const { return imu_noise_; }

 private:

  void initializeIfPossible(double img_t);
  bool propagateTo(double t);
  void augmentCloneFromCurrentImu(double t);
  void marginalizeOldestClone();
  void manageWindow();

  bool triangulate(const Feature& f, Vec3d* p_w_out) const;

  bool buildFeatureBlock(const Feature& f, const Vec3d& p_w,
                         MatXd* Hx, MatXd* Hf, VecXd* r) const;

  void ekfUpdate(const MatXd& H, const VecXd& r);

  void injectErrorState(const VecXd& dx);

  size_t stateDim() const { return 15 + 6 * clones_.size(); }
  int cloneIndexInState(size_t cam_id) const;

  CameraIntrinsics intr_;
  MsckfConfig cfg_;
  ImuProcessor imu_proc_;
  std::unique_ptr<FeatureTracker> tracker_;

  bool initialized_{false};
  ImuState imu_;
  MatXd cov_;

  std::deque<ImuData> imu_buf_;
  std::deque<CamState> clones_;
  size_t next_clone_id_{1};
  ImuData latest_imu_{};
  ImuNoise imu_noise_{};

  std::map<size_t, Feature> features_;

  double last_imu_t_{-1.0};
};

}
