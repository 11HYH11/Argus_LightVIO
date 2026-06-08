
#pragma once

#include "argus_vio/types.hpp"

namespace argus_vio {

class ImuProcessor {
 public:
  explicit ImuProcessor(const ImuNoise& noise = ImuNoise{},
                        const Vec3d& gravity = Vec3d(0.0, 0.0, -9.81));

  void setNoise(const ImuNoise& n) { noise_ = n; }
  const Vec3d& gravity() const { return gravity_; }

  ImuState propagateMean(const ImuState& state_in,
                         const ImuData& m_prev,
                         const ImuData& m_curr) const;

  void propagateCovariance(const ImuState& state_prev,
                           const ImuData& m_prev,
                           const ImuData& m_curr,
                           Eigen::Matrix<double, 15, 15>* Phi_out,
                           Eigen::Matrix<double, 15, 15>* Qd_out) const;

 private:
  ImuNoise noise_;
  Vec3d gravity_;
};

}
