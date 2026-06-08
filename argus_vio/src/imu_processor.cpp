
#include "argus_vio/imu_processor.hpp"

#include "argus_vio/math_utils.hpp"

namespace argus_vio {

ImuProcessor::ImuProcessor(const ImuNoise& noise, const Vec3d& gravity)
    : noise_(noise), gravity_(gravity) {}

namespace {

struct Deriv {
  Vec3d dq_omega;
  Vec3d dp;
  Vec3d dv;
};

Deriv computeDeriv(const Mat3d& R_wi, const Vec3d& v_wi,
                   const Vec3d& gyro_unbiased,
                   const Vec3d& accel_unbiased,
                   const Vec3d& g_w) {
  Deriv d;
  d.dq_omega = gyro_unbiased;
  d.dp = v_wi;
  d.dv = R_wi * accel_unbiased + g_w;
  return d;
}

}

ImuState ImuProcessor::propagateMean(const ImuState& state_in,
                                     const ImuData& m_prev,
                                     const ImuData& m_curr) const {
  const double dt = m_curr.t - m_prev.t;
  if (dt <= 0.0) return state_in;

  const Vec3d gyro_avg = 0.5 * (m_prev.gyro + m_curr.gyro) - state_in.bg;
  const Vec3d accel_avg = 0.5 * (m_prev.accel + m_curr.accel) - state_in.ba;

  ImuState out = state_in;

  const Vec3d phi = gyro_avg * dt;
  const Mat3d dR = math::expSO3(phi);
  Mat3d R_old = math::quat2R(state_in.q_wi);
  Mat3d R_new = R_old * dR;

  const Vec3d a_old_w = R_old * (m_prev.accel - state_in.ba) + gravity_;
  const Vec3d a_new_w = R_new * (m_curr.accel - state_in.ba) + gravity_;
  const Vec3d a_avg_w = 0.5 * (a_old_w + a_new_w);

  out.p_wi = state_in.p_wi + state_in.v_wi * dt + 0.5 * a_avg_w * dt * dt;
  out.v_wi = state_in.v_wi + a_avg_w * dt;
  out.q_wi = Quatd(R_new);
  math::normalizeQuat(out.q_wi);
  out.t = m_curr.t;

  return out;
}

void ImuProcessor::propagateCovariance(const ImuState& state_prev,
                                       const ImuData& m_prev,
                                       const ImuData& m_curr,
                                       Eigen::Matrix<double, 15, 15>* Phi_out,
                                       Eigen::Matrix<double, 15, 15>* Qd_out) const {
  const double dt = m_curr.t - m_prev.t;
  using Mat15 = Eigen::Matrix<double, 15, 15>;
  Mat15 Phi = Mat15::Identity();
  Mat15 Qd = Mat15::Zero();
  if (dt <= 0.0) {
    if (Phi_out) *Phi_out = Phi;
    if (Qd_out) *Qd_out = Qd;
    return;
  }

  const Mat3d R = math::quat2R(state_prev.q_wi);
  const Vec3d a_b = 0.5 * (m_prev.accel + m_curr.accel) - state_prev.ba;

  const Mat3d R_a_skew = R * math::skew(a_b);

  Phi.block<3, 3>(0, 9) = -Mat3d::Identity() * dt;

  Phi.block<3, 3>(6, 0) = -R_a_skew * dt;
  Phi.block<3, 3>(6, 12) = -R * dt;

  Phi.block<3, 3>(3, 6) = Mat3d::Identity() * dt;
  Phi.block<3, 3>(3, 0) = -0.5 * R_a_skew * dt * dt;
  Phi.block<3, 3>(3, 12) = -0.5 * R * dt * dt;

  const double sg2 = noise_.sigma_g * noise_.sigma_g;
  const double sa2 = noise_.sigma_a * noise_.sigma_a;
  const double sbg2 = noise_.sigma_bg * noise_.sigma_bg;
  const double sba2 = noise_.sigma_ba * noise_.sigma_ba;

  Qd.block<3, 3>(0, 0) = Mat3d::Identity() * sg2 * dt;
  Qd.block<3, 3>(6, 6) = R * (sa2 * dt) * R.transpose();
  Qd.block<3, 3>(3, 3) = R * (sa2 * dt * dt * dt / 3.0) * R.transpose();
  Qd.block<3, 3>(9, 9) = Mat3d::Identity() * sbg2 * dt;
  Qd.block<3, 3>(12, 12) = Mat3d::Identity() * sba2 * dt;

  if (Phi_out) *Phi_out = Phi;
  if (Qd_out) *Qd_out = Qd;
}

}
