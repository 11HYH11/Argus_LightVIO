
#pragma once

#include "argus_vio/types.hpp"

namespace argus_vio {
namespace math {

inline Mat3d skew(const Vec3d& v) {
  Mat3d S;
  S <<     0, -v.z(),  v.y(),
       v.z(),     0, -v.x(),
      -v.y(), v.x(),     0;
  return S;
}

Mat3d rightJacobianSO3(const Vec3d& phi);

Mat3d expSO3(const Vec3d& phi);

Vec3d logSO3(const Mat3d& R);

Quatd boxPlusQuat(const Quatd& q, const Vec3d& delta_theta);

void normalizeQuat(Quatd& q);

inline Mat3d quat2R(const Quatd& q) { return q.normalized().toRotationMatrix(); }

}
}
