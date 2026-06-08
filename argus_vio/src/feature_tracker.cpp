
#include "argus_vio/feature_tracker.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace argus_vio {

FeatureTracker::FeatureTracker(const CameraIntrinsics& intr,
                               const TrackerConfig& cfg)
    : intr_(intr), cfg_(cfg) {
  buildUndistortMap();
}

void FeatureTracker::setIntrinsics(const CameraIntrinsics& intr) {
  intr_ = intr;
  buildUndistortMap();
}

void FeatureTracker::buildUndistortMap() {
  K_ = (cv::Mat_<double>(3, 3) << intr_.fx, 0, intr_.cx, 0, intr_.fy, intr_.cy,
        0, 0, 1);
  if (intr_.dist_model == DistortionModel::kEquidistant) {

    D_ = (cv::Mat_<double>(4, 1) << intr_.dist(0), intr_.dist(1),
          intr_.dist(2), intr_.dist(3));
  } else {

    D_ = (cv::Mat_<double>(5, 1) << intr_.dist(0), intr_.dist(1),
          intr_.dist(2), intr_.dist(3), intr_.dist(4));
  }
}

Vec2d FeatureTracker::undistort(const Vec2d& uv_px) const {
  std::vector<cv::Point2f> in{cv::Point2f(static_cast<float>(uv_px.x()),
                                          static_cast<float>(uv_px.y()))};
  std::vector<cv::Point2f> out;
  if (intr_.dist_model == DistortionModel::kEquidistant) {
    cv::fisheye::undistortPoints(in, out, K_, D_);
  } else {
    cv::undistortPoints(in, out, K_, D_);
  }
  return Vec2d(out[0].x, out[0].y);
}

void FeatureTracker::reset() {
  prev_pts_.clear();
  prev_ids_.clear();
  prev_gray_.release();
  last_t_ = -1.0;
}

void FeatureTracker::detectNew(const cv::Mat& gray) {
  const int existing = static_cast<int>(prev_pts_.size());
  const int n_new = cfg_.max_features - existing;
  if (n_new <= 0) return;

  cv::Mat mask(gray.size(), CV_8UC1, cv::Scalar(255));
  for (const auto& p : prev_pts_) {
    cv::circle(mask, p, cfg_.min_distance, cv::Scalar(0), -1);
  }

  std::vector<cv::Point2f> new_pts;
  cv::goodFeaturesToTrack(gray, new_pts, n_new, cfg_.quality_level,
                          cfg_.min_distance, mask);
  for (const auto& p : new_pts) {
    prev_pts_.push_back(p);
    prev_ids_.push_back(next_id_++);
  }
}

std::vector<TrackedFeature> FeatureTracker::track(
    const cv::Mat& gray, double timestamp, std::vector<size_t>* removed_ids) {
  std::vector<TrackedFeature> out;
  if (gray.empty()) return out;

  cv::Mat gray_u8 = gray;
  if (gray.type() != CV_8UC1) {
    cv::cvtColor(gray, gray_u8, cv::COLOR_BGR2GRAY);
  }

  if (prev_gray_.empty()) {
    prev_gray_ = gray_u8.clone();
    detectNew(gray_u8);
    last_t_ = timestamp;

    out.reserve(prev_pts_.size());
    for (size_t i = 0; i < prev_pts_.size(); ++i) {
      TrackedFeature tf;
      tf.id = prev_ids_[i];
      tf.uv_px = Vec2d(prev_pts_[i].x, prev_pts_[i].y);
      tf.uv_n = undistort(tf.uv_px);
      out.push_back(tf);
    }
    return out;
  }

  std::vector<cv::Point2f> next_pts;
  std::vector<uchar> status;
  std::vector<float> err;
  if (!prev_pts_.empty()) {
    cv::calcOpticalFlowPyrLK(
        prev_gray_, gray_u8, prev_pts_, next_pts, status, err,
        cv::Size(cfg_.klt_window, cfg_.klt_window), cfg_.klt_pyramid_levels);
  }

  if (cfg_.enable_fb_check && !next_pts.empty()) {
    std::vector<cv::Point2f> back_pts = prev_pts_;
    std::vector<uchar> back_status;
    std::vector<float> back_err;
    cv::calcOpticalFlowPyrLK(
        gray_u8, prev_gray_, next_pts, back_pts, back_status, back_err,
        cv::Size(cfg_.klt_window, cfg_.klt_window), cfg_.klt_pyramid_levels,
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
        cv::OPTFLOW_USE_INITIAL_FLOW);
    const double thr2 = cfg_.fb_check_threshold * cfg_.fb_check_threshold;
    for (size_t i = 0; i < next_pts.size(); ++i) {
      if (!status[i]) continue;
      if (!back_status[i]) { status[i] = 0; continue; }
      const float dx = back_pts[i].x - prev_pts_[i].x;
      const float dy = back_pts[i].y - prev_pts_[i].y;
      if (static_cast<double>(dx * dx + dy * dy) > thr2) status[i] = 0;
    }
  }

  for (size_t i = 0; i < next_pts.size(); ++i) {
    if (status[i] && (next_pts[i].x < 1 || next_pts[i].y < 1 ||
                      next_pts[i].x >= gray_u8.cols - 1 ||
                      next_pts[i].y >= gray_u8.rows - 1)) {
      status[i] = 0;
    }
  }

  if (next_pts.size() >= 8) {
    std::vector<cv::Point2f> src, dst;
    std::vector<size_t> kept_indices;
    for (size_t i = 0; i < next_pts.size(); ++i) {
      if (!status[i]) continue;
      src.push_back(prev_pts_[i]);
      dst.push_back(next_pts[i]);
      kept_indices.push_back(i);
    }
    if (src.size() >= 8) {
      std::vector<uchar> inliers;
      cv::findFundamentalMat(src, dst, cv::FM_RANSAC, 1.0, 0.99, inliers);
      for (size_t k = 0; k < kept_indices.size(); ++k) {
        if (!inliers[k]) status[kept_indices[k]] = 0;
      }
    }
  }

  std::vector<cv::Point2f> kept_pts;
  std::vector<size_t> kept_ids;
  kept_pts.reserve(next_pts.size());
  kept_ids.reserve(next_pts.size());
  for (size_t i = 0; i < next_pts.size(); ++i) {
    if (status[i]) {
      kept_pts.push_back(next_pts[i]);
      kept_ids.push_back(prev_ids_[i]);
    } else if (removed_ids) {
      removed_ids->push_back(prev_ids_[i]);
    }
  }

  prev_pts_ = std::move(kept_pts);
  prev_ids_ = std::move(kept_ids);

  detectNew(gray_u8);

  out.reserve(prev_pts_.size());
  for (size_t i = 0; i < prev_pts_.size(); ++i) {
    TrackedFeature tf;
    tf.id = prev_ids_[i];
    tf.uv_px = Vec2d(prev_pts_[i].x, prev_pts_[i].y);
    tf.uv_n = undistort(tf.uv_px);
    out.push_back(tf);
  }

  prev_gray_ = gray_u8.clone();
  last_t_ = timestamp;
  return out;
}

}
