
#pragma once

#include <opencv2/opencv.hpp>

#include "argus_vio/types.hpp"

namespace argus_vio {

struct TrackerConfig {
  int max_features{150};
  int min_distance{20};
  double quality_level{0.01};
  int klt_window{21};
  int klt_pyramid_levels{3};
  double ransac_thresh_norm{0.003};
  bool enable_fb_check{true};
  double fb_check_threshold{0.5};
};

struct TrackedFeature {
  size_t id{0};
  Vec2d uv_px{Vec2d::Zero()};
  Vec2d uv_n{Vec2d::Zero()};
};

class FeatureTracker {
 public:
  FeatureTracker(const CameraIntrinsics& intr, const TrackerConfig& cfg);

  void setIntrinsics(const CameraIntrinsics& intr);
  void setConfig(const TrackerConfig& cfg) { cfg_ = cfg; }

  std::vector<TrackedFeature> track(const cv::Mat& gray, double timestamp,
                                    std::vector<size_t>* removed_ids = nullptr);

  void reset();

  Vec2d undistort(const Vec2d& uv_px) const;

 private:
  void detectNew(const cv::Mat& gray);
  void buildUndistortMap();

  CameraIntrinsics intr_;
  TrackerConfig cfg_;
  cv::Mat K_;
  cv::Mat D_;
  cv::Mat prev_gray_;
  std::vector<cv::Point2f> prev_pts_;
  std::vector<size_t> prev_ids_;
  size_t next_id_{1};
  double last_t_{-1.0};
};

}
