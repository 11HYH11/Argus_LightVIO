
#include "argus_vio/math_utils.hpp"

#include <cmath>

namespace argus_vio {
namespace math {

Mat3d expSO3(const Vec3d& phi) {
  const double theta = phi.norm();
  if (theta < 1e-10) {

    return Mat3d::Identity() + skew(phi) + 0.5 * skew(phi) * skew(phi);
  }
  const Vec3d a = phi / theta;
  const Mat3d S = skew(a);
  return Mat3d::Identity() + std::sin(theta) * S +
         (1.0 - std::cos(theta)) * S * S;
}

Vec3d logSO3(const Mat3d& R) {
  const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  if (theta < 1e-10) {
    Mat3d w = 0.5 * (R - R.transpose());
    return Vec3d(w(2, 1), w(0, 2), w(1, 0));
  }
  const double s = 0.5 * theta / std::sin(theta);
  Mat3d w = s * (R - R.transpose());
  return Vec3d(w(2, 1), w(0, 2), w(1, 0));
}

Mat3d rightJacobianSO3(const Vec3d& phi) {
  const double theta = phi.norm();
  if (theta < 1e-8) {
    return Mat3d::Identity() - 0.5 * skew(phi);
  }
  const Mat3d S = skew(phi);
  const double t2 = theta * theta;
  const double t3 = t2 * theta;
  return Mat3d::Identity() -
         (1.0 - std::cos(theta)) / t2 * S +
         (theta - std::sin(theta)) / t3 * S * S;
}

Quatd boxPlusQuat(const Quatd& q, const Vec3d& delta_theta) {
  const double half_norm = 0.5 * delta_theta.norm();
  Quatd dq;
  if (half_norm < 1e-8) {
    dq.w() = 1.0;
    dq.vec() = 0.5 * delta_theta;
  } else {
    const double s = std::sin(half_norm) / (2.0 * half_norm);
    dq.w() = std::cos(half_norm);
    dq.vec() = s * delta_theta;
  }
  Quatd out = q * dq;
  out.normalize();
  return out;
}

void normalizeQuat(Quatd& q) {
  q.normalize();
  if (q.w() < 0.0) q.coeffs() *= -1.0;
}

}
}
