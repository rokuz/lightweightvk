/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "Hero.h"
#include "RayTracing.h"

#include <algorithm>
#include <vector>

namespace dawn {

constexpr uint32_t kMaxRipples = 8;
constexpr float kRippleLife = 2.0f;
constexpr float kSkyCoverCell = 0.25f;
constexpr float kSkyCoverAbove = 20.0f;
constexpr float kNoSkyCover = -1000.0f;
constexpr uint32_t kFootJoints[2][2] = {{16, 17}, {20, 21}};
constexpr float kStanceSpeed = 0.3f;
constexpr float kSwingSpeed = 0.8f;
constexpr float kStepNearGround = 0.08f;
constexpr int kGroundWindow = 20;
constexpr float kSoleBelowJoints = 0.02f;

struct FootStep {
  vec3 position = vec3(0.0f);
  float time = 0.0f;
};

struct RippleData {
  vec4 now = vec4(0.0f);
  vec4 ripples[kMaxRipples] = {};
};

template<typename Motion>
std::vector<FootStep> findFootSteps(const Motion& motion, const std::vector<vec4>& pivots, float startTime) {
  const uint32_t numFrames = motion.numFrames();
  std::vector<vec3> soles[2];
  std::vector<mat4> joints;
  for (uint32_t f = 0; f != numFrames; f++) {
    motion.getJoints(float(f), pivots, joints);
    for (uint32_t foot = 0; foot != 2; foot++) {
      const vec3 heel = vec3(joints[kFootJoints[foot][0]] * vec4(vec3(pivots[kFootJoints[foot][0]]), 1.0f));
      const vec3 toes = vec3(joints[kFootJoints[foot][1]] * vec4(vec3(pivots[kFootJoints[foot][1]]), 1.0f));
      soles[foot].push_back(vec3(0.5f * (heel.x + toes.x), std::min(heel.y, toes.y), 0.5f * (heel.z + toes.z)));
    }
  }
  std::vector<FootStep> steps;
  for (uint32_t foot = 0; foot != 2; foot++) {
    const std::vector<vec3>& p = soles[foot];
    bool isSwinging = false;
    for (uint32_t f = 1; f < numFrames; f++) {
      const float speed = glm::length(vec2(p[f].x - p[f - 1].x, p[f].z - p[f - 1].z)) * 30.0f;
      if (speed > kSwingSpeed) {
        isSwinging = true;
        continue;
      }
      if (!isSwinging || speed > kStanceSpeed) {
        continue;
      }
      float ground = p[f].y;
      for (int k = std::max(int(f) - kGroundWindow, 0); k <= std::min(int(f) + kGroundWindow, int(numFrames) - 1); k++) {
        ground = std::min(ground, p[k].y);
      }
      if (p[f].y > ground + kStepNearGround) {
        continue;
      }
      isSwinging = false;
      steps.push_back({.position = vec3(p[f].x, ground - kSoleBelowJoints, p[f].z), .time = startTime + float(f) / 30.0f});
    }
  }
  std::sort(steps.begin(), steps.end(), [](const FootStep& a, const FootStep& b) { return a.time < b.time; });
  return steps;
}

inline RippleData getRipples(const std::vector<FootStep>& steps, float time) {
  RippleData data = {.now = vec4(time, 0.0f, 0.0f, 0.0f)};
  for (uint32_t i = 0; i != kMaxRipples; i++) {
    data.ripples[i] = vec4(0.0f, 0.0f, 0.0f, -1e6f);
  }
  uint32_t count = 0;
  for (auto it = steps.rbegin(); it != steps.rend() && count != kMaxRipples; ++it) {
    const float age = time - it->time;
    if (age < 0.0f) {
      continue;
    }
    if (age > kRippleLife) {
      break;
    }
    data.ripples[count++] = vec4(it->position, it->time);
  }
  return data;
}

struct SkyCoverPushConstants {
  SceneRefs scene;
  uint32_t texOut = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  float minX = 0.0f;
  float minZ = 0.0f;
  float cell = 0.0f;
  float top = 0.0f;
};
static_assert(offsetof(SkyCoverPushConstants, texOut) == 64);

const char* kCodePuddleGLSL = R"(
const float kPuddleScale = 0.4;
const float kPuddleLevel = 0.56;
const uint kMaxRipples = 8u;
const float kRippleLife = 2.0;
const float kNoSkyCover = -1000.0;
const float kSkyCoverTolerance = 0.3;

layout(std430, buffer_reference) readonly buffer Ripples {
  vec4 now;
  vec4 r[kMaxRipples];
};

float puddleHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float puddleNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(puddleHash(i), puddleHash(i + vec2(1.0, 0.0)), u.x), mix(puddleHash(i + vec2(0.0, 1.0)), puddleHash(i + vec2(1.0, 1.0)), u.x), u.y);
}

float puddleField(vec2 p) {
  return (0.5 * puddleNoise(p) + 0.3 * puddleNoise(p * 2.13 + 17.1) + 0.2 * puddleNoise(p * 4.37 + 41.7));
}

)";

const char* kCodeSkyCoverGLSL = R"(
const int kSkyOpenTaps = 2;
const float kSkyOpenSpacing = 0.25;

float getSkyCoverTop(Frame frame, vec2 xz) {
  vec2 uv = (xz - vec2(frame.skyCoverMinX, frame.skyCoverMinZ)) * vec2(frame.skyCoverScaleX, frame.skyCoverScaleZ);
  bool isInside = all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
  return isInside ? textureBindless2DLod(frame.texSkyCover, frame.sampler0, uv, 0.0).r : kNoSkyCover;
}

float getSkyOpenness(Frame frame, vec3 p) {
  float sum = 0.0;
  for (int y = -kSkyOpenTaps; y <= kSkyOpenTaps; y++) {
    for (int x = -kSkyOpenTaps; x <= kSkyOpenTaps; x++) {
      float top = getSkyCoverTop(frame, p.xz + vec2(x, y) * kSkyOpenSpacing);
      sum += smoothstep(-kSkyCoverTolerance, -kSkyCoverTolerance * 0.5, p.y - top);
    }
  }
  return sum / float((2 * kSkyOpenTaps + 1) * (2 * kSkyOpenTaps + 1));
}
)";

const char* kCodeSkyCoverPush = R"(
DISPATCH_GROUP_SIZE

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  uint texOut;
  uint width;
  uint height;
  float minX;
  float minZ;
  float cell;
  float top;
} pc;
)";

const char* kCodeSkyCoverBody = R"(
void main() {
  uvec2 c = DISPATCH_ID.xy;
  if (c.x >= pc.width || c.y >= pc.height) {
    return;
  }
  vec3 origin = vec3(pc.minX + (float(c.x) + 0.5) * pc.cell, pc.top, pc.minZ + (float(c.y) + 0.5) * pc.cell);
  uint triangle;
  vec2 bc;
  float t;
  bool hit = traceOpaque(origin, vec3(0.0, -1.0, 0.0), 1000.0, gl_RayFlagsNoneEXT, triangle, bc, t);
  imageStore(kTextures2DInOut[pc.texOut], ivec2(c), vec4(hit ? pc.top - t : kNoSkyCover));
}
)";

const char* kCodeRippleGLSL = R"(
const float kRippleSpeed = 0.35;
const float kRippleDecay = 20.0;
const float kRippleWaveNumber = 157.0;
const float kRippleAmplitude = 0.6;
const float kRippleSpread = 2.0;

vec2 rippleSlope(Ripples ripples, vec2 xz) {
  vec2 slope = vec2(0.0);
  float now = ripples.now.x;
  for (uint i = 0u; i != kMaxRipples; i++) {
    vec4 r = ripples.r[i];
    float age = now - r.w;
    if (age < 0.0 || age > kRippleLife) {
      continue;
    }
    vec2 d = xz - r.xz;
    float dist = length(d);
    float front = kRippleSpeed * age;
    if (dist < 1e-4 || dist > front) {
      continue;
    }
    float behind = front - dist;
    float envelope = exp(-behind * kRippleDecay) * (1.0 - age / kRippleLife) / (1.0 + dist * kRippleSpread);
    slope += cos(behind * kRippleWaveNumber) * kRippleAmplitude * envelope * d / dist;
  }
  return slope;
}
)";

class Puddles {
 public:
  bool create(lvk::IContext* ctx, const SceneRayTracing& rt, const LightGrid& grid, const vec3& regionMin, const vec3& regionMax) {
    regionMin_ = regionMin;
    top_ = regionMax.y + kSkyCoverAbove;
    width_ = uint32_t((regionMax.x - regionMin.x) / kSkyCoverCell);
    height_ = uint32_t((regionMax.z - regionMin.z) / kSkyCoverCell);
    const std::vector<float> initial(size_t(width_) * height_, kNoSkyCover);
    texSkyCover_ = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_R_F32,
        .dimensions = {width_, height_},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
        .data = initial.data(),
        .debugName = "Texture: sky cover",
    });
    bufRipples_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(RippleData),
        .debugName = "Buffer: ripples",
    });
    const bool hasSkyCover = skyCover_.create(
        ctx,
        rt,
        grid,
        std::string(kCodePuddleGLSL) + kCodeSkyCoverPush + kCodeTraceGLSL + kCodeGridProbes + kCodeGridTrace + kCodeSkyCoverBody,
        "Pipeline: sky cover");
    return texSkyCover_.valid() && bufRipples_.valid() && hasSkyCover;
  }

  void update(lvk::ICommandBuffer& buf, const std::vector<FootStep>& steps, float time) {
    const RippleData data = getRipples(steps, time);
    buf.cmdUpdateBuffer(bufRipples_, 0, sizeof(data), &data);
  }

  void recordSkyCover(lvk::ICommandBuffer& buf, const SceneRefs& scene) {
    if (isSkyCoverReady_) {
      return;
    }
    skyCover_.record(buf,
                     SkyCoverPushConstants{
                         .scene = scene,
                         .texOut = texSkyCover_.index(),
                         .width = width_,
                         .height = height_,
                         .minX = regionMin_.x,
                         .minZ = regionMin_.z,
                         .cell = kSkyCoverCell,
                         .top = top_,
                     },
                     width_,
                     height_,
                     {.storageImages = {texSkyCover_}});
    isSkyCoverReady_ = true;
  }

  SkyCoverFrame getSkyCover() const {
    return {
        .texture = texSkyCover_.index(),
        .minX = regionMin_.x,
        .minZ = regionMin_.z,
        .scaleX = 1.0f / (kSkyCoverCell * float(width_)),
        .scaleZ = 1.0f / (kSkyCoverCell * float(height_)),
    };
  }
  lvk::TextureHandle getSkyCoverTexture() const {
    return texSkyCover_;
  }
  lvk::BufferHandle getRippleBuffer() const {
    return bufRipples_;
  }

 private:
  vec3 regionMin_ = vec3(0.0f);
  float top_ = 0.0f;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  bool isSkyCoverReady_ = false;
  lvk::Holder<lvk::TextureHandle> texSkyCover_;
  lvk::Holder<lvk::BufferHandle> bufRipples_;
  TracedPass skyCover_;
};

} // namespace dawn
