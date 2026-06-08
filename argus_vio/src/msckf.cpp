
#include "argus_vio/msckf.hpp"

#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <set>

#include "argus_vio/math_utils.hpp"

namespace argus_vio {

namespace {

double chi2_95(int dof) {
  static const double table[] = {
      3.84,   5.99,   7.81,   9.49,   11.07,  12.59,  14.07,  15.51,
      16.92,  18.31,  19.68,  21.03,  22.36,  23.68,  25.00,  26.30,
      27.59,  28.87,  30.14,  31.41,  32.67,  33.92,  35.17,  36.42,
      37.65,  38.89,  40.11,  41.34,  42.56,  43.77,  44.99,  46.19,
      47.40,  48.60,  49.80,  51.00,  52.19,  53.38,  54.57,  55.76};
  if (dof >= 1 && dof <= 40) return table[dof - 1];

  const double k = static_cast<double>(dof);
  const double z = 1.6449;
  const double t = 1.0 - 2.0 / (9.0 * k) + z * std::sqrt(2.0 / (9.0 * k));
  return k * t * t * t;
}

}

Msckf::Msckf(const CameraIntrinsics& intr, const MsckfConfig& cfg,
             const ImuNoise& imu_noise)
    : intr_(intr),
      cfg_(cfg),
      imu_proc_(imu_noise, cfg.gravity),
      tracker_(std::make_unique<FeatureTracker>(intr, TrackerConfig{})),
      imu_noise_(imu_noise) {
  cov_ = MatXd::Identity(15, 15);

  cov_.block<3, 3>(0, 0) *= 1e-4;
  cov_.block<3, 3>(3, 3) *= 1e-4;
  cov_.block<3, 3>(6, 6) *= 1e-2;
  cov_.block<3, 3>(9, 9) *= 1e-4;
  cov_.block<3, 3>(12, 12) *= 1e-2;
}

void Msckf::addImu(const ImuData& m) {
  if (last_imu_t_ < 0.0 || m.t > last_imu_t_) {
    imu_buf_.push_back(m);
    last_imu_t_ = m.t;
    latest_imu_ = m;
  }
}

void Msckf::initializeIfPossible(double img_t) {
  if (initialized_) return;

  if (imu_buf_.size() < 30) return;
  if (imu_buf_.back().t < img_t) return;

  Vec3d sum_a = Vec3d::Zero();
  Vec3d sum_g = Vec3d::Zero();
  for (const auto& m : imu_buf_) {
    sum_a += m.accel;
    sum_g += m.gyro;
  }
  const double n = static_cast<double>(imu_buf_.size());
  const Vec3d a_mean = sum_a / n;
  const Vec3d g_mean = sum_g / n;

  imu_.bg = g_mean;

  const Vec3d g_world = -cfg_.gravity;
  const Vec3d a_dir = a_mean.normalized();
  const Vec3d g_dir = g_world.normalized();
  Quatd q;
  q.setFromTwoVectors(a_dir, g_dir);
  imu_.q_wi = q;
  imu_.p_wi.setZero();
  imu_.v_wi.setZero();
  imu_.ba.setZero();
  imu_.t = img_t;

  while (!imu_buf_.empty() && imu_buf_.front().t < img_t) {
    imu_buf_.pop_front();
  }

  ImuData anchor;
  anchor.t = img_t;
  anchor.accel = a_mean;
  anchor.gyro = g_mean;
  imu_buf_.push_front(anchor);

  initialized_ = true;
}

bool Msckf::propagateTo(double t) {
  if (!initialized_) return false;

  while (imu_buf_.size() >= 2 && imu_buf_[1].t <= t) {
    const ImuData& a = imu_buf_[0];
    const ImuData& b = imu_buf_[1];

    imu_ = imu_proc_.propagateMean(imu_, a, b);

    Eigen::Matrix<double, 15, 15> Phi, Qd;
    imu_proc_.propagateCovariance(imu_, a, b, &Phi, &Qd);

    const int N6 = static_cast<int>(6 * clones_.size());
    cov_.topLeftCorner(15, 15) =
        Phi * cov_.topLeftCorner(15, 15) * Phi.transpose() + Qd;
    if (N6 > 0) {
      cov_.topRightCorner(15, N6) = Phi * cov_.topRightCorner(15, N6);
      cov_.bottomLeftCorner(N6, 15) = cov_.topRightCorner(15, N6).transpose();
    }

    imu_buf_.pop_front();
  }

  if (!imu_buf_.empty() && imu_buf_.front().t < t) {
    ImuData a = imu_buf_.front();
    ImuData b = a;
    b.t = t;
    imu_ = imu_proc_.propagateMean(imu_, a, b);
    Eigen::Matrix<double, 15, 15> Phi, Qd;
    imu_proc_.propagateCovariance(imu_, a, b, &Phi, &Qd);
    const int N6 = static_cast<int>(6 * clones_.size());
    cov_.topLeftCorner(15, 15) =
        Phi * cov_.topLeftCorner(15, 15) * Phi.transpose() + Qd;
    if (N6 > 0) {
      cov_.topRightCorner(15, N6) = Phi * cov_.topRightCorner(15, N6);
      cov_.bottomLeftCorner(N6, 15) = cov_.topRightCorner(15, N6).transpose();
    }
    imu_buf_.front().t = t;
  }
  return true;
}

void Msckf::augmentCloneFromCurrentImu(double t) {

  CamState c;
  c.t = t;
  c.id = next_clone_id_++;
  const Mat3d R_wi = math::quat2R(imu_.q_wi);
  const Mat3d R_ic = math::quat2R(cfg_.q_ic);
  const Mat3d R_wc = R_wi * R_ic;
  c.q_wc = Quatd(R_wc);
  math::normalizeQuat(c.q_wc);
  c.p_wc = imu_.p_wi + R_wi * cfg_.p_ic;
  clones_.push_back(c);

  const int old_dim = static_cast<int>(cov_.rows());
  Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, old_dim);

  J.block<3, 3>(0, 0) = R_ic.transpose();

  J.block<3, 3>(3, 0) = -R_wi * math::skew(cfg_.p_ic);

  J.block<3, 3>(3, 3) = Mat3d::Identity();

  Eigen::MatrixXd new_cov = Eigen::MatrixXd::Zero(old_dim + 6, old_dim + 6);
  new_cov.topLeftCorner(old_dim, old_dim) = cov_;
  new_cov.bottomLeftCorner(6, old_dim) = J * cov_;
  new_cov.topRightCorner(old_dim, 6) = new_cov.bottomLeftCorner(6, old_dim).transpose();
  new_cov.bottomRightCorner(6, 6) = J * cov_ * J.transpose();
  cov_ = std::move(new_cov);
}

int Msckf::cloneIndexInState(size_t cam_id) const {
  int idx = 15;
  for (const auto& c : clones_) {
    if (c.id == cam_id) return idx;
    idx += 6;
  }
  return -1;
}

bool Msckf::triangulate(const Feature& f, Vec3d* p_w_out) const {
  if (f.obs.size() < static_cast<size_t>(cfg_.min_obs_for_update))
    return false;

  Eigen::Matrix<double, Eigen::Dynamic, 4> A(2 * f.obs.size(), 4);
  int row = 0;
  for (const auto& o : f.obs) {
    const CamState* cs = nullptr;
    for (const auto& c : clones_) {
      if (c.id == o.cam_state_id) {
        cs = &c;
        break;
      }
    }
    if (!cs) return false;
    const Mat3d Rcw = math::quat2R(cs->q_wc).transpose();
    const Vec3d tcw = -Rcw * cs->p_wc;
    Eigen::Matrix<double, 3, 4> P;
    P.block<3, 3>(0, 0) = Rcw;
    P.block<3, 1>(0, 3) = tcw;
    A.row(row++) = o.uv_n.x() * P.row(2) - P.row(0);
    A.row(row++) = o.uv_n.y() * P.row(2) - P.row(1);
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
  Vec4d X = svd.matrixV().col(3);
  if (std::abs(X(3)) < 1e-9) return false;
  Vec3d p_w = X.head<3>() / X(3);

  for (const auto& o : f.obs) {
    const CamState* cs = nullptr;
    for (const auto& c : clones_)
      if (c.id == o.cam_state_id) { cs = &c; break; }
    if (!cs) return false;
    const Vec3d p_c = math::quat2R(cs->q_wc).transpose() * (p_w - cs->p_wc);
    if (p_c.z() <= 0.05 || p_c.z() > 100.0) return false;
  }
  *p_w_out = p_w;
  return true;
}

bool Msckf::buildFeatureBlock(const Feature& f, const Vec3d& p_w,
                              MatXd* Hx, MatXd* Hf, VecXd* r) const {
  const int rows = static_cast<int>(2 * f.obs.size());
  *Hx = MatXd::Zero(rows, stateDim());
  *Hf = MatXd::Zero(rows, 3);
  *r = VecXd::Zero(rows);

  int row = 0;
  for (const auto& o : f.obs) {
    int clone_idx = cloneIndexInState(o.cam_state_id);
    if (clone_idx < 0) return false;
    const CamState* cs = nullptr;
    for (const auto& c : clones_)
      if (c.id == o.cam_state_id) { cs = &c; break; }
    if (!cs) return false;
    const Mat3d Rwc = math::quat2R(cs->q_wc);
    const Mat3d Rcw = Rwc.transpose();
    const Vec3d p_c = Rcw * (p_w - cs->p_wc);
    const double X = p_c.x(), Y = p_c.y(), Z = p_c.z();
    if (Z < 0.05) return false;
    const double inv_z = 1.0 / Z;
    const double inv_z2 = inv_z * inv_z;

    Eigen::Matrix<double, 2, 3> dproj;
    dproj << inv_z, 0, -X * inv_z2,
             0, inv_z, -Y * inv_z2;

    Eigen::Matrix<double, 2, 3> H_theta = dproj * math::skew(p_c);
    Eigen::Matrix<double, 2, 3> H_p_c = -dproj * Rcw;
    Eigen::Matrix<double, 2, 3> H_pf = dproj * Rcw;

    Hx->block<2, 3>(row, clone_idx) = H_theta;
    Hx->block<2, 3>(row, clone_idx + 3) = H_p_c;
    Hf->block<2, 3>(row, 0) = H_pf;

    Vec2d z_pred(X * inv_z, Y * inv_z);
    r->segment<2>(row) = o.uv_n - z_pred;
    row += 2;
  }
  return true;
}

void Msckf::ekfUpdate(const MatXd& H, const VecXd& r) {
  if (H.rows() == 0) return;
  const double R_var = cfg_.pix_noise * cfg_.pix_noise;

  MatXd PHt = cov_ * H.transpose();
  MatXd S = H * PHt;
  S.diagonal().array() += R_var;

  MatXd K = S.ldlt().solve(PHt.transpose()).transpose();
  VecXd dx = K * r;
  injectErrorState(dx);

  MatXd I_KH = MatXd::Identity(cov_.rows(), cov_.cols()) - K * H;
  cov_ = I_KH * cov_ * I_KH.transpose() + K * (R_var * MatXd::Identity(H.rows(), H.rows())) * K.transpose();
  cov_ = 0.5 * (cov_ + cov_.transpose());
}

void Msckf::injectErrorState(const VecXd& dx) {
  imu_.q_wi = math::boxPlusQuat(imu_.q_wi, dx.segment<3>(0));
  imu_.p_wi += dx.segment<3>(3);
  imu_.v_wi += dx.segment<3>(6);
  imu_.bg += dx.segment<3>(9);
  imu_.ba += dx.segment<3>(12);

  int idx = 15;
  for (auto& c : clones_) {
    c.q_wc = math::boxPlusQuat(c.q_wc, dx.segment<3>(idx));
    c.p_wc += dx.segment<3>(idx + 3);
    math::normalizeQuat(c.q_wc);
    idx += 6;
  }
  math::normalizeQuat(imu_.q_wi);
}

void Msckf::marginalizeOldestClone() {
  if (clones_.empty()) return;
  const size_t removed_id = clones_.front().id;

  const int n = static_cast<int>(cov_.rows());
  MatXd new_cov(n - 6, n - 6);

  new_cov.topLeftCorner(15, 15) = cov_.topLeftCorner(15, 15);

  if (n > 21) {
    new_cov.topRightCorner(15, n - 21) = cov_.block(0, 21, 15, n - 21);
    new_cov.bottomLeftCorner(n - 21, 15) =
        new_cov.topRightCorner(15, n - 21).transpose();
    new_cov.bottomRightCorner(n - 21, n - 21) =
        cov_.block(21, 21, n - 21, n - 21);
  }
  cov_ = std::move(new_cov);
  clones_.pop_front();

  for (auto it = features_.begin(); it != features_.end();) {
    auto& obs = it->second.obs;
    obs.erase(std::remove_if(obs.begin(), obs.end(),
                             [&](const Observation& o) {
                               return o.cam_state_id == removed_id;
                             }),
              obs.end());
    if (obs.empty()) {
      it = features_.erase(it);
    } else {
      ++it;
    }
  }
}

void Msckf::manageWindow() {
  while (static_cast<int>(clones_.size()) > cfg_.max_clones) {
    marginalizeOldestClone();
  }
}

void Msckf::addImage(const cv::Mat& gray, double timestamp) {
  if (!initialized_) {
    initializeIfPossible(timestamp);
    if (!initialized_) return;
  }

  propagateTo(timestamp);

  augmentCloneFromCurrentImu(timestamp);
  const size_t curr_clone_id = clones_.back().id;

  std::vector<size_t> removed_ids;
  auto tracked = tracker_->track(gray, timestamp, &removed_ids);
  std::set<size_t> currently_tracked;
  for (const auto& tf : tracked) currently_tracked.insert(tf.id);

  for (const auto& tf : tracked) {
    Observation o;
    o.cam_state_id = curr_clone_id;
    o.uv_n = tf.uv_n;
    o.uv_px = tf.uv_px;
    auto& f = features_[tf.id];
    f.id = tf.id;
    f.obs.push_back(o);
  }

  std::vector<size_t> features_to_use;
  for (auto& kv : features_) {
    const size_t fid = kv.first;
    Feature& f = kv.second;
    const bool lost = currently_tracked.find(fid) == currently_tracked.end();
    if (lost && f.obs.size() >= static_cast<size_t>(cfg_.min_obs_for_update)) {
      features_to_use.push_back(fid);
    }
  }

  if (static_cast<int>(clones_.size()) >= cfg_.max_clones) {
    for (auto& kv : features_) {
      Feature& f = kv.second;
      if (f.obs.size() >= static_cast<size_t>(cfg_.max_clones) &&
          std::find(features_to_use.begin(), features_to_use.end(), kv.first) ==
              features_to_use.end()) {
        features_to_use.push_back(kv.first);
      }
    }
  }

  std::vector<MatXd> H_blocks;
  std::vector<VecXd> r_blocks;
  std::vector<size_t> consumed;
  int total_rows = 0;
  for (size_t fid : features_to_use) {
    Feature& f = features_[fid];
    Vec3d p_w;
    if (!triangulate(f, &p_w)) {
      consumed.push_back(fid);
      continue;
    }
    f.p_w = p_w;
    f.triangulated = true;
    MatXd Hx, Hf;
    VecXd r;
    if (!buildFeatureBlock(f, p_w, &Hx, &Hf, &r)) {
      consumed.push_back(fid);
      continue;
    }

    Eigen::HouseholderQR<MatXd> qr(Hf);
    MatXd Q = qr.householderQ();
    const int rows = static_cast<int>(Hf.rows());
    if (rows <= 3) {
      consumed.push_back(fid);
      continue;
    }
    MatXd N = Q.rightCols(rows - 3);
    MatXd Hx_proj = N.transpose() * Hx;
    VecXd r_proj = N.transpose() * r;

    MatXd S = Hx_proj * cov_ * Hx_proj.transpose();
    S.diagonal().array() += cfg_.pix_noise * cfg_.pix_noise;
    const double gamma = r_proj.transpose() * S.ldlt().solve(r_proj);
    const double thresh =
        cfg_.chi2_thresh_factor * chi2_95(static_cast<int>(r_proj.size()));
    if (gamma > thresh) {
      consumed.push_back(fid);
      continue;
    }

    H_blocks.push_back(Hx_proj);
    r_blocks.push_back(r_proj);
    total_rows += static_cast<int>(r_proj.size());
    consumed.push_back(fid);
  }

  if (total_rows > 0) {
    MatXd H_big(total_rows, stateDim());
    VecXd r_big(total_rows);
    int off = 0;
    for (size_t i = 0; i < H_blocks.size(); ++i) {
      const int rr = static_cast<int>(r_blocks[i].size());
      H_big.middleRows(off, rr) = H_blocks[i];
      r_big.segment(off, rr) = r_blocks[i];
      off += rr;
    }

    if (cfg_.enable_qr_compression && H_big.rows() > H_big.cols()) {
      Eigen::HouseholderQR<MatXd> qr(H_big);
      MatXd Q = qr.householderQ();
      MatXd R_top = qr.matrixQR().triangularView<Eigen::Upper>();
      const int n = static_cast<int>(H_big.cols());
      H_big = R_top.topRows(n);
      r_big = (Q.transpose() * r_big).head(n);
    }
    ekfUpdate(H_big, r_big);
  }

  for (size_t fid : consumed) features_.erase(fid);

  for (auto it = features_.begin(); it != features_.end();) {
    if (currently_tracked.find(it->first) == currently_tracked.end()) {
      it = features_.erase(it);
    } else {
      ++it;
    }
  }

  manageWindow();
}

VioOutput Msckf::getOutput() const {
  VioOutput o;
  o.t = imu_.t;
  o.q_wb = imu_.q_wi;
  o.p_wb = imu_.p_wi;
  o.v_wb = imu_.v_wi;
  o.valid = initialized_;
  return o;
}

}
