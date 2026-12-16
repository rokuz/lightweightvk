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
#include <cmath>
#include <vector>

namespace dawn {

struct CameraPose {
  vec3 position = vec3(0.0f);
  vec3 target = vec3(0.0f);
};

struct TrackKey {
  vec3 position = vec3(0.0f);
  vec3 target = vec3(0.0f);
  float hold = 0.0f;
};

inline vec3 catmullRom(const vec3& p0, const vec3& p1, const vec3& p2, const vec3& p3, float t) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return 0.5f * ((2.0f * p1) + (p2 - p0) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 + (3.0f * p1 - p0 - 3.0f * p2 + p3) * t3);
}

class CameraTrack {
 public:
  void build(const std::vector<TrackKey>& keys, float speed, float rampTime) {
    keys_ = keys;
    events_.clear();
    float time = 0.0f;
    if (!keys_.empty() && keys_[0].hold > 0.0f) {
      events_.push_back({.start = 0.0f, .end = keys_[0].hold, .first = 0, .last = 0, .isTurn = true});
      time = keys_[0].hold;
    }
    size_t i = 0;
    while (i + 1 < keys_.size()) {
      if (isTurn(i)) {
        const float duration = std::max(keys_[i + 1].hold, 0.5f);
        events_.push_back({.start = time, .end = time + duration, .first = uint32_t(i), .last = uint32_t(i + 1), .isTurn = true});
        time += duration;
        i++;
        continue;
      }
      size_t last = i + 1;
      while (last + 1 < keys_.size() && keys_[last].hold <= 0.0f && !isTurn(last)) {
        last++;
      }
      Event leg = {.start = time, .first = uint32_t(i), .last = uint32_t(last)};
      for (size_t k = i; k != last; k++) {
        vec3 previous = keys_[k].position;
        for (uint32_t j = 1; j <= kSamples; j++) {
          const vec3 p = getPosition(leg, k, float(j) / float(kSamples));
          leg.arc.push_back(leg.length += glm::length(p - previous));
          previous = p;
        }
      }
      leg.speed = std::min(speed, leg.length / rampTime);
      leg.ramp = rampTime;
      leg.end = time + leg.length / leg.speed + rampTime;
      time = leg.end;
      events_.push_back(leg);
      if (keys_[last].hold > 0.0f) {
        events_.push_back({.start = time, .end = time + keys_[last].hold, .first = uint32_t(last), .last = uint32_t(last), .isTurn = true});
        time += keys_[last].hold;
      }
      i = last;
    }
    duration_ = time;
  }
  float getDuration() const {
    return duration_;
  }
  CameraPose sample(float time) const {
    if (events_.empty()) {
      return keys_.empty() ? CameraPose{} : CameraPose{keys_.front().position, keys_.front().target};
    }
    const Event* e = &events_.back();
    for (const Event& candidate : events_) {
      if (time < candidate.end) {
        e = &candidate;
        break;
      }
    }
    const float tau = std::clamp(time - e->start, 0.0f, e->end - e->start);
    if (e->isTurn) {
      const vec3 eye = keys_[e->first].position;
      const vec3 from = keys_[e->first].target;
      const vec3 to = keys_[e->last].target;
      const float s = getHeadTurn(tau);
      const float dip = e->first != e->last ? kTurnDip * sinf(glm::pi<float>() * glm::clamp(tau / kTurnTime, 0.0f, 1.0f)) : 0.0f;
      const vec3 target = glm::mix(from, to, s) - vec3(0.0f, dip * glm::length(to - eye), 0.0f);
      return {eye, target + getSaccade(time, glm::length(target - eye))};
    }
    const float total = e->end - e->start;
    const float v = e->speed;
    const float r = e->ramp;
    const float d = tau < r           ? 0.5f * v * tau * tau / r
                    : tau > total - r ? e->length - 0.5f * v * (total - tau) * (total - tau) / r
                                      : v * (tau - 0.5f * r);
    const size_t n = e->arc.size();
    const size_t j = std::lower_bound(e->arc.begin(), e->arc.end(), d) - e->arc.begin();
    const size_t index = std::min(j, n - 1);
    const float before = index ? e->arc[index - 1] : 0.0f;
    const float frac = e->arc[index] > before ? glm::clamp((d - before) / (e->arc[index] - before), 0.0f, 1.0f) : 0.0f;
    const float param = (float(index) + frac) / float(kSamples);
    const size_t k = std::min(e->first + size_t(param), size_t(e->last) - 1);
    const float u = param - float(k - e->first);
    return {getPosition(*e, k, u), getTarget(*e, k, u)};
  }

 private:
  struct Event {
    float start = 0.0f;
    float end = 0.0f;
    uint32_t first = 0;
    uint32_t last = 0;
    bool isTurn = false;
    float length = 0.0f;
    float speed = 0.0f;
    float ramp = 0.0f;
    std::vector<float> arc;
  };
  bool isTurn(size_t i) const {
    return glm::length(keys_[i + 1].position - keys_[i].position) < kTurnDistance;
  }
  vec3 getPosition(const Event& leg, size_t k, float u) const {
    const vec3& p1 = keys_[k].position;
    const vec3& p2 = keys_[k + 1].position;
    const vec3 p0 = k > leg.first ? keys_[k - 1].position : p1;
    const vec3 p3 = k + 1 < leg.last ? keys_[k + 2].position : p2;
    return catmullRom(p0, p1, p2, p3, u);
  }
  vec3 getTarget(const Event& leg, size_t k, float u) const {
    const vec3& p1 = keys_[k].target;
    const vec3& p2 = keys_[k + 1].target;
    const vec3 p0 = k > leg.first ? keys_[k - 1].target : p1;
    const vec3 p3 = k + 1 < leg.last ? keys_[k + 2].target : p2;
    return catmullRom(p0, p1, p2, p3, u);
  }

  static float getHeadTurn(float t) {
    const float u = glm::clamp((t - kTurnLatency) / kTurnTime, 0.0f, 3.0f);
    const float wd = kTurnOmega * sqrtf(1.0f - kTurnDamping * kTurnDamping);
    const float x = u * kTurnTime;
    return 1.0f -
           expf(-kTurnDamping * kTurnOmega * x) * (cosf(wd * x) + kTurnDamping / sqrtf(1.0f - kTurnDamping * kTurnDamping) * sinf(wd * x));
  }
  static vec3 getSaccade(float time, float distance) {
    const float slot = floorf(time / kSaccadePeriod);
    const auto hash = [](float x) { return glm::fract(sinf(x * 12.9898f) * 43758.5453f) * 2.0f - 1.0f; };
    const auto offset = [&](float k) { return vec3(hash(k), 0.6f * hash(k + 7.31f), hash(k + 3.17f)) * (kSaccade * distance); };
    const float blend = glm::smoothstep(0.0f, kSaccadeTime, time - slot * kSaccadePeriod);
    return glm::mix(offset(slot - 1.0f), offset(slot), blend);
  }

  static constexpr float kTurnLatency = 0.12f;
  static constexpr float kTurnTime = 0.7f;
  static constexpr float kTurnOmega = 6.5f;
  static constexpr float kTurnDamping = 0.62f;
  static constexpr float kTurnDip = 0.06f;
  static constexpr float kSaccade = 0.008f;
  static constexpr float kSaccadePeriod = 0.9f;
  static constexpr float kSaccadeTime = 0.08f;
  static constexpr uint32_t kSamples = 64;
  static constexpr float kTurnDistance = 0.05f;
  std::vector<TrackKey> keys_;
  std::vector<Event> events_;
  float duration_ = 0.0f;
};

template<typename HipsAt>
CameraPose followCamera(const HipsAt& hipsAt, float time, float distance, float height) {
  constexpr float kStep = 1.0f / 30.0f;
  constexpr float kMaxBack = 30.0f;
  constexpr float kSmoothing = 0.6f;
  constexpr int kTaps = 9;
  const auto smooth = [&](float t) {
    vec3 sum = vec3(0.0f);
    for (int i = 0; i != kTaps; i++) {
      sum += hipsAt(t + kSmoothing * (float(i) / float(kTaps - 1) - 0.5f));
    }
    return sum / float(kTaps);
  };
  const auto away = [&](const vec3& a, const vec3& b) { return glm::length(vec2(a.x - b.x, a.z - b.z)); };
  const vec3 now = smooth(time);
  float lo = 0.0f;
  float hi = kStep;
  while (hi < kMaxBack && away(smooth(time - hi), now) < distance) {
    lo = hi;
    hi += kStep;
  }
  for (int i = 0; i != 12; i++) {
    const float mid = 0.5f * (lo + hi);
    (away(smooth(time - mid), now) < distance ? lo : hi) = mid;
  }
  const vec3 trail = smooth(time - hi);
  vec3 forward = vec3(now.x - trail.x, 0.0f, now.z - trail.z);
  const float length = glm::length(forward);
  forward = length > 1e-3f ? forward / length : vec3(0.0f, 0.0f, 1.0f);
  return {.position = vec3(trail.x, now.y + height, trail.z), .target = now + vec3(0.0f, 0.35f, 0.0f) + forward * 2.0f};
}

struct HeadOffset {
  vec3 position = vec3(0.0f);
  float yaw = 0.0f;
  float pitch = 0.0f;
  float roll = 0.0f;
};

class HeadMotion {
 public:
  template<typename PositionAt>
  void build(const PositionAt& positionAt, float duration) {
    const uint32_t n = uint32_t(duration / kStep) + 2;
    distance_.assign(n, 0.0f);
    vec3 last = positionAt(0.0f);
    for (uint32_t i = 1; i != n; i++) {
      const vec3 p = positionAt(float(i) * kStep);
      distance_[i] = distance_[i - 1] + glm::length(vec2(p.x - last.x, p.z - last.z));
      last = p;
    }
  }
  float getDistance(float time) const {
    const float x = std::clamp(time / kStep, 0.0f, float(distance_.size() - 1));
    const size_t i = std::min(size_t(x), distance_.size() - 2);
    return glm::mix(distance_[i], distance_[i + 1], x - float(i));
  }
  HeadOffset sample(float time, float walking, float handheld) const {
    const float speed = (getDistance(time + kSpeedWindow) - getDistance(time - kSpeedWindow)) / (2.0f * kSpeedWindow);
    const float walk = walking * glm::smoothstep(0.15f, kWalkSpeed, speed) * std::min(speed / kWalkSpeed, 1.3f);
    const float phase = glm::pi<float>() * getDistance(time) / kStride;
    const float step = fabsf(sinf(phase));
    const float breath = sinf(2.0f * glm::pi<float>() * kBreathRate * time);
    const float wobbleYaw = 0.6f * sinf(0.71f * time + 1.3f) + 0.4f * sinf(1.93f * time + 0.4f);
    const float wobblePitch = 0.6f * sinf(0.53f * time + 2.1f) + 0.4f * sinf(1.37f * time + 5.0f);
    const float wobbleRoll = 0.7f * sinf(0.41f * time + 0.7f) + 0.3f * sinf(1.13f * time + 3.3f);
    return {
        .position = vec3(walk * kSway * sinf(phase), walk * kBob * (0.6366f - step) + walking * kBreath * breath, 0.0f),
        .yaw = glm::radians(handheld * 0.3f * wobbleYaw + walk * 0.25f * sinf(phase)),
        .pitch = glm::radians(handheld * 0.25f * wobblePitch + walk * 0.35f * cosf(2.0f * phase) + walking * 0.12f * breath),
        .roll = glm::radians(handheld * 0.15f * wobbleRoll + walk * 0.6f * sinf(phase)),
    };
  }

 private:
  static constexpr float kStep = 1.0f / 120.0f;
  static constexpr float kSpeedWindow = 0.25f;
  static constexpr float kWalkSpeed = 1.3f;
  static constexpr float kStride = 0.74f;
  static constexpr float kBob = 0.032f;
  static constexpr float kSway = 0.02f;
  static constexpr float kBreath = 0.004f;
  static constexpr float kBreathRate = 0.27f;
  std::vector<float> distance_;
};

} // namespace dawn
