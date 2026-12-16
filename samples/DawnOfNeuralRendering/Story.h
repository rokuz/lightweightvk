/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "CloudSky.h"
#include "Hero.h"
#include "Scene.h"
#include "Skin.h"
#include "Sky.h"
#include "Timeline.h"

namespace dawn {

inline vec3 bistro(float x, float z, float y) {
  return vec3(x * kWorldScale, y, z * kWorldScale);
}

constexpr float kEyeOutside = 0.18f + 1.62f;
constexpr float kEyeInside = 0.34f + 1.62f;

constexpr float kWalkSpeed = 1.3f;
constexpr float kWalkRamp = 0.9f;

inline CameraTrack walkTrack() {
  const std::vector<TrackKey> keys = {
      {bistro(3905, 3655, kEyeOutside), bistro(4300, 2750, 2.6f), 1.5f},
      {bistro(3775, 3425, kEyeOutside), bistro(3600, 2600, 1.8f)},
      {bistro(3790, 3220, kEyeOutside), bistro(3400, 2300, 1.7f)},
      {bistro(3555, 2455, kEyeOutside), bistro(3000, 2000, 1.7f)},
      {bistro(3345, 2275, kEyeOutside), bistro(2500, 1850, 1.7f)},
      {bistro(2425, 1840, kEyeOutside), bistro(1500, 1405, 1.7f)},
      {bistro(1505, 1405, kEyeOutside), bistro(950, 1000, 1.7f)},
      {bistro(940, 1005, kEyeOutside), bistro(455, 885, 1.7f)},
      {bistro(455, 885, kEyeOutside), bistro(-275, 555, 1.6f)},
      {bistro(-285, 585, kEyeOutside), bistro(-460, 30, 1.0f)},
      {bistro(-400, 420, kEyeOutside), bistro(-470, 40, 0.7f), 0.3f},
      {bistro(-400, 420, kEyeOutside), bistro(-120, -250, 2.8f), 2.0f},
      {bistro(-375, 285, kEyeOutside), bistro(-150, -117, 1.6f)},
      {bistro(-295, 60, kEyeOutside), bistro(-92, -117, 1.6f)},
      {bistro(-295, -117, kEyeOutside), bistro(100, -117, 1.6f)},
      {bistro(-90, -117, 0.5f * (kEyeOutside + kEyeInside)), bistro(400, -130, 1.5f)},
      {bistro(150, -117, kEyeInside), bistro(781, -158, 1.4f), 0.1f},
  };
  CameraTrack track;
  track.build(keys, kWalkSpeed, kWalkRamp);
  return track;
}

constexpr float kSipDelay = 0.3f;
constexpr float kStepAsideTime = 1.2f;
constexpr float kFollowBlend = 1.5f;
constexpr float kFollowDistance = 3.2f;
constexpr float kFollowHeight = 0.7f;
constexpr float kFinalHold = 7.0f;
constexpr float kFaceAboveHips = 0.62f;
constexpr float kShoulderBlend = 2.5f;

constexpr float kFaceShotDelay = 0.3f;
constexpr vec3 kFaceShotPosition = vec3(6.52f, 1.66f, -2.19f);
constexpr vec3 kFaceShotTarget = vec3(7.05f, 1.78f, -1.35f);

struct Story {
  CameraTrack walk = walkTrack();
  float heroStart = 0.0f;
  float looksUp = 0.0f;
  float standUp = 0.0f;
  float attach = 0.0f;
  float exitTime = 0.0f;
  float stopTime = 0.0f;
  float lookUpTime = 0.0f;
  float duration = 0.0f;
  float faceStart = 0.0f;
  float faceEnd = 0.0f;
  CameraPose face;
};

inline bool isFaceShot(const Story& s, float time) {
  return time >= s.faceStart && time < s.faceEnd;
}

inline Story withFaceShot(Story s, const HeroMotion& hero) {
  s.faceStart = s.walk.getDuration() + kFaceShotDelay;
  s.faceEnd = s.heroStart + hero.getKeyFrame("lower") / 30.0f;
  s.face = {kFaceShotPosition, kFaceShotTarget};
  return s;
}

inline Story makeStory(const HeroMotion& hero) {
  Story s;
  s.heroStart = s.walk.getDuration() + kSipDelay - hero.getKeyFrame("wait") / 30.0f;
  s.looksUp = s.heroStart + hero.getKeyFrame("look") / 30.0f;
  s.standUp = s.heroStart + hero.getKeyFrame("stand") / 30.0f;
  const vec3 camera = s.walk.sample(s.walk.getDuration()).position;
  float closest = 1e9f;
  for (uint32_t f = uint32_t(hero.getKeyFrame("stand")); f < hero.numFrames(); f++) {
    const vec3 h = hero.getHips(float(f));
    const float d = glm::length(vec2(h.x - camera.x, h.z - camera.z));
    if (d < closest) {
      closest = d;
      s.attach = s.heroStart + float(f) / 30.0f;
    }
  }
  for (uint32_t f = uint32_t(hero.getKeyFrame("stand")); f < hero.numFrames() && !s.exitTime; f++) {
    if (hero.getHips(float(f)).x < kDoorMin.x * kWorldScale) {
      s.exitTime = s.heroStart + float(f) / 30.0f;
    }
  }
  s.stopTime = s.heroStart + hero.getKeyFrame("stop") / 30.0f;
  s.lookUpTime = s.heroStart + hero.getKeyFrame("look up") / 30.0f;
  s.duration = s.heroStart + float(hero.numFrames() - 1) / 30.0f + kFinalHold;
  return s;
}

inline CameraPose sampleStory(const Story& s, const HeroMotion& hero, float time, bool hasCuts = true) {
  if (hasCuts && isFaceShot(s, time)) {
    return s.face;
  }
  const auto hipsAt = [&](float t) { return hero.getHips((t - s.heroStart) * 30.0f); };
  const CameraPose inside = s.walk.sample(time);
  if (time < s.standUp) {
    return inside;
  }
  const vec3 hips = hipsAt(time);
  const vec3 aside = inside.position + bistro(0, 80, 0.0f);
  const float a = glm::clamp((time - s.standUp) / kStepAsideTime, 0.0f, 1.0f);
  const float stepped = a * a * (3.0f - 2.0f * a);
  const CameraPose observer = {glm::mix(inside.position, aside, stepped),
                               glm::mix(inside.target, hips + vec3(0.0f, kFaceAboveHips, 0.0f), stepped)};
  if (time < s.attach) {
    return observer;
  }
  const CameraPose follow = followCamera(hipsAt, time, kFollowDistance, kFollowHeight);
  const float b = glm::clamp((time - s.attach) / kFollowBlend, 0.0f, 1.0f);
  const float blend = b * b * (3.0f - 2.0f * b);
  const CameraPose behind = {glm::mix(observer.position, follow.position, blend), glm::mix(observer.target, follow.target, blend)};
  if (time < s.stopTime - kShoulderBlend) {
    return behind;
  }
  const float frame = (time - s.heroStart) * 30.0f;
  const vec3 forward = hero.getForward(frame);
  const vec3 right = glm::normalize(glm::cross(forward, vec3(0.0f, 1.0f, 0.0f)));
  const vec3 head = hips + vec3(0.0f, kFaceAboveHips, 0.0f);
  const CameraPose shoulder = {head - forward * 1.3f + right * 0.5f + vec3(0.0f, 0.02f, 0.0f),
                               head + forward * 4.0f - vec3(0.0f, 0.2f, 0.0f)};
  const CameraPose sky = {head - forward * 1.5f + right * 0.55f - vec3(0.0f, 0.3f, 0.0f), head + forward * 5.0f + vec3(0.0f, 2.6f, 0.0f)};
  const float c = glm::smoothstep(s.stopTime - kShoulderBlend, s.stopTime + 0.5f, time);
  const float d = glm::smoothstep(s.lookUpTime - 1.5f, s.lookUpTime + 2.5f, time);
  const CameraPose close = {glm::mix(shoulder.position, sky.position, d), glm::mix(shoulder.target, sky.target, d)};
  return {glm::mix(behind.position, close.position, c), glm::mix(behind.target, close.target, c)};
}

inline float getFirstPerson(const Story& s, float time) {
  const float b = glm::clamp((time - s.attach) / kFollowBlend, 0.0f, 1.0f);
  return 1.0f - b * b * (3.0f - 2.0f * b);
}

constexpr float kNightElevation = -5.0f;
constexpr float kDawnPower = 5.0f;
constexpr vec2 kRiseStart = vec2(-125.3f, 24.0f);
constexpr vec2 kRiseEnd = vec2(-123.2f, 34.0f);
constexpr float kSkyColorElevation = 6.0f;
constexpr float kSkyEpsilon = 1e-4f;
constexpr float kTurbidity = 3.0f;
constexpr float kGroundAlbedo = 0.2f;
constexpr float kCloudHorizonDip = 1.3f;

inline std::vector<CloudPlace> getCloudPlaces() {
  const vec2 from = vec2(-3.4f, 2.0f);
  const vec2 ahead = glm::normalize(vec2(-0.70f, -0.72f));
  const vec2 side = vec2(-ahead.y, ahead.x);
  const auto at = [&](float forward, float lateral) { return from + ahead * forward + side * lateral; };
  const vec2 start = vec2(33.2f, 31.1f);
  const vec2 startAhead = glm::normalize(vec2(0.40f, -0.92f));
  const vec2 startSide = vec2(-startAhead.y, startAhead.x);
  const auto atStart = [&](float forward, float lateral) { return start + startAhead * forward + startSide * lateral; };
  return {
      {.cloud = 0, .center = at(1900.0f, 200.0f), .altitude = 1300.0f, .yaw = 20.0f},
      {.cloud = 3, .center = at(2600.0f, -1500.0f), .altitude = 1500.0f, .yaw = 75.0f},
      {.cloud = 5, .center = at(2800.0f, 1700.0f), .altitude = 1400.0f, .yaw = 140.0f},
      {.cloud = 1, .center = at(800.0f, -2600.0f), .altitude = 1300.0f, .yaw = 260.0f},
      {.cloud = 7, .center = at(-1800.0f, 900.0f), .altitude = 1600.0f, .yaw = 200.0f},
      {.cloud = 8, .center = at(-1500.0f, -2200.0f), .altitude = 1500.0f, .yaw = 310.0f},
      {.cloud = 2, .center = at(500.0f, 2400.0f), .altitude = 1450.0f, .yaw = 100.0f},
      {.cloud = 4, .center = atStart(5200.0f, -900.0f), .altitude = 1200.0f, .yaw = 45.0f},
      {.cloud = 6, .center = atStart(6400.0f, 1600.0f), .altitude = 1300.0f, .yaw = 160.0f},
      {.cloud = 9, .center = atStart(4600.0f, 3400.0f), .altitude = 1250.0f, .yaw = 290.0f},
      {.cloud = 0, .center = atStart(9000.0f, -2500.0f), .altitude = 1100.0f, .yaw = 200.0f},
      {.cloud = 3, .center = atStart(10500.0f, 1500.0f), .altitude = 1200.0f, .yaw = 120.0f},
  };
}

struct SunPosition {
  float elevation = 0.0f;
  float azimuth = 0.0f;
  float skyElevation = 0.0f;
};

inline SunPosition getSun(const Story& s, float time) {
  const float rise = glm::clamp((time - s.stopTime) / (s.duration - s.stopTime), 0.0f, 1.0f);
  const float elevation = time < s.stopTime
                              ? kNightElevation + (kRiseStart.y - kNightElevation) * powf(std::max(time, 0.0f) / s.stopTime, kDawnPower)
                              : glm::mix(kRiseStart.y, kRiseEnd.y, rise);
  const float azimuth = glm::mix(kRiseStart.x, kRiseEnd.x, rise);
  return {glm::radians(elevation), glm::radians(azimuth), glm::radians(std::min(elevation, kSkyColorElevation))};
}

struct DawnSky {
  SkyModel sky;
  vec3 cloudSun = vec3(0.0f);

  void update(const SunPosition& sun) {
    if (fabsf(sun.skyElevation - skyElevation_) > kSkyEpsilon) {
      const float cloudElevation = sun.skyElevation + glm::radians(kCloudHorizonDip);
      SkyModel horizon;
      horizon.compute(std::max(cloudElevation, 0.0f), sun.azimuth, kTurbidity, kGroundAlbedo);
      cloudSun = horizon.sunIlluminance * glm::smoothstep(-glm::radians(0.5f), glm::radians(0.5f), cloudElevation);
      sky.compute(sun.skyElevation, sun.azimuth, kTurbidity, kGroundAlbedo);
      skyElevation_ = sun.skyElevation;
    }
    sky.sunDirection = getSunDirection(sun);
  }
  static vec3 getSunDirection(const SunPosition& sun) {
    return vec3(cosf(sun.elevation) * sinf(sun.azimuth), sinf(sun.elevation), cosf(sun.elevation) * cosf(sun.azimuth));
  }

 private:
  float skyElevation_ = 1e9f;
};

} // namespace dawn
