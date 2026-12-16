/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <random>
#include <vector>

namespace dawn {

struct PropVertex {
  float position[3];
  float normal[3];
};

constexpr float kBottleMouth = 0.236f;
constexpr float kBottleGrip = 0.085f;
constexpr float kMaxCurlRadius = 0.08f;
constexpr vec2 kOpenGrip = vec2(0.025f, 0.03f);

constexpr vec2 kBottleProfile[] = {
    {0.000f, 0.000f},
    {0.029f, 0.000f},
    {0.031f, 0.006f},
    {0.031f, 0.150f},
    {0.026f, 0.172f},
    {0.014f, 0.192f},
    {0.012f, 0.225f},
    {0.0145f, 0.229f},
    {0.0145f, 0.236f},
    {0.000f, 0.236f},
};

inline void makeBottle(std::vector<PropVertex>& outVertices, std::vector<uint32_t>& outIndices) {
  const vec2* profile = kBottleProfile;
  const uint32_t numRings = uint32_t(std::size(kBottleProfile));
  const uint32_t numSides = 24;
  outVertices.clear();
  outIndices.clear();
  for (uint32_t i = 0; i != numRings; i++) {
    const vec2 prev = profile[i ? i - 1 : i];
    const vec2 next = profile[i + 1 < numRings ? i + 1 : i];
    const vec2 tangent = glm::normalize(next - prev + vec2(0.0f, 1e-6f));
    const vec2 outward = vec2(tangent.y, -tangent.x);
    for (uint32_t k = 0; k <= numSides; k++) {
      const float a = 2.0f * glm::pi<float>() * float(k) / float(numSides);
      const vec3 radial = vec3(cosf(a), 0.0f, sinf(a));
      const vec3 p = radial * profile[i].x + vec3(0.0f, profile[i].y, 0.0f);
      const vec3 n = glm::normalize(radial * outward.x + vec3(0.0f, outward.y, 0.0f));
      outVertices.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
    }
  }
  for (uint32_t i = 0; i + 1 != numRings; i++) {
    for (uint32_t k = 0; k != numSides; k++) {
      const uint32_t a = i * (numSides + 1) + k;
      const uint32_t b = a + numSides + 1;
      outIndices.insert(outIndices.end(), {a, b, a + 1, a + 1, b, b + 1});
    }
  }
}

struct HandJoints {
  uint32_t wrist = 13;
  uint32_t index = 34;
  uint32_t middle = 37;
  uint32_t ring = 40;
  uint32_t pinky = 43;
  uint32_t thumb = 46;
};

inline vec3 getCircumcenter(const vec3& p0, const vec3& p1, const vec3& p2) {
  const vec3 a = p0 - p2;
  const vec3 b = p1 - p2;
  const vec3 n = glm::cross(a, b);
  if (glm::dot(n, n) < 1e-12f) {
    return vec3(1e6f);
  }
  return p2 + glm::cross(glm::dot(a, a) * b - glm::dot(b, b) * a, n) / (2.0f * glm::dot(n, n));
}

inline mat4 getBottleInHand(const std::vector<mat4>& joints, const std::vector<vec4>& pivots, const HandJoints& hand) {
  const auto at = [&](uint32_t j) { return vec3(joints[j] * vec4(vec3(pivots[j]), 1.0f)); };
  const auto curlCenter = [&](uint32_t j) { return getCircumcenter(at(j), at(j + 1), at(j + 2)); };
  const vec3 up = glm::normalize(at(hand.index) - at(hand.pinky));
  const vec3 fingers = glm::normalize(at(hand.middle) - at(hand.wrist));
  const vec3 palm = glm::normalize(glm::cross(up, fingers));
  const vec3 side = glm::normalize(glm::cross(up, palm));
  const vec3 open = 0.5f * (at(hand.index) + at(hand.pinky)) + fingers * kOpenGrip.x + palm * kOpenGrip.y;
  const vec3 curled = 0.25f * (curlCenter(hand.index) + curlCenter(hand.middle) + curlCenter(hand.ring) + curlCenter(hand.pinky));
  const bool isCurled = glm::distance(curled, at(hand.middle + 1)) < kMaxCurlRadius;
  const vec3 grip = isCurled ? curled : open;
  return mat4(vec4(side, 0.0f), vec4(up, 0.0f), vec4(glm::cross(side, up), 0.0f), vec4(grip - up * kBottleGrip, 1.0f));
}

constexpr float kLiquidInset = 0.9f;
constexpr uint32_t kLiquidSamples = 4096;
constexpr float kLiquidFrequency = 2.2f;
constexpr float kLiquidDamping = 0.35f;
constexpr float kLiquidMaxTilt = 0.2f;
constexpr float kGravity = 9.81f;

struct BottleData {
  mat4 model;
  vec4 liquidPlane;
};

inline float getBottleRadius(float y) {
  for (size_t i = 1; i < std::size(kBottleProfile); i++) {
    const vec2 a = kBottleProfile[i - 1];
    const vec2 b = kBottleProfile[i];
    if (y >= a.y && y <= b.y && b.y > a.y) {
      return glm::mix(a.x, b.x, (y - a.y) / (b.y - a.y));
    }
  }
  return 0.0f;
}

class BottleLiquid {
 public:
  BottleLiquid() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const float maxRadius = 0.031f;
    while (points_.size() != kLiquidSamples) {
      const vec3 p = vec3((2.0f * u(rng) - 1.0f) * maxRadius, u(rng) * kBottleMouth, (2.0f * u(rng) - 1.0f) * maxRadius);
      const float r = getBottleRadius(p.y) * kLiquidInset;
      if (p.x * p.x + p.z * p.z < r * r && p.y > 0.006f) {
        points_.push_back(p);
      }
    }
    heights_.resize(points_.size());
  }
  vec4 update(const mat4& model, float time, float fill) {
    const vec3 center = vec3(model * vec4(0.0f, 0.1f, 0.0f, 1.0f));
    const float dt = time - lastTime_;
    lastTime_ = time;
    const bool isStep = dt > 1e-4f && dt < 0.1f;
    if (!isStep) {
      if (dt != 0.0f) {
        tilt_ = vec2(0.0f);
        tiltVelocity_ = vec2(0.0f);
        hasVelocity_ = false;
      }
    } else {
      const vec3 velocity = (center - lastCenter_) / dt;
      const vec3 acceleration = hasVelocity_ ? (velocity - lastVelocity_) / dt : vec3(0.0f);
      lastVelocity_ = velocity;
      hasVelocity_ = true;
      const vec3 up = glm::normalize(vec3(0.0f, kGravity, 0.0f) + acceleration);
      const vec2 target = glm::clamp(vec2(up.x, up.z) / std::max(up.y, 0.2f), vec2(-kLiquidMaxTilt), vec2(kLiquidMaxTilt));
      const float omega = 2.0f * glm::pi<float>() * kLiquidFrequency;
      tiltVelocity_ += (omega * omega * (target - tilt_) - 2.0f * kLiquidDamping * omega * tiltVelocity_) * dt;
      tilt_ += tiltVelocity_ * dt;
    }
    lastCenter_ = center;
    const vec3 n = glm::normalize(vec3(tilt_.x, 1.0f, tilt_.y));
    for (size_t i = 0; i != points_.size(); i++) {
      heights_[i] = glm::dot(n, vec3(model * vec4(points_[i], 1.0f)));
    }
    const size_t k = std::min(size_t(glm::clamp(fill, 0.0f, 1.0f) * float(heights_.size())), heights_.size() - 1);
    std::nth_element(heights_.begin(), heights_.begin() + k, heights_.end());
    return vec4(n, -heights_[k]);
  }

 private:
  std::vector<vec3> points_;
  std::vector<float> heights_;
  vec2 tilt_ = vec2(0.0f);
  vec2 tiltVelocity_ = vec2(0.0f);
  vec3 lastCenter_ = vec3(0.0f);
  vec3 lastVelocity_ = vec3(0.0f);
  bool hasVelocity_ = false;
  float lastTime_ = -1.0f;
};

} // namespace dawn
