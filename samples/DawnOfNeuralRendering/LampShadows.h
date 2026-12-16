/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "RayTracing.h"

#include <string>

namespace dawn {

constexpr uint32_t kKeyShadowTile = 4096;
constexpr uint32_t kKeyShadowTilesPerRow = 2;
constexpr uint32_t kFillShadowTile = 512;
constexpr uint32_t kFillShadowTilesPerRow = 8;

struct LampShadowPushConstants {
  SceneRefs scene;
  uint32_t texOut = 0;
  uint32_t firstRow = 0;
  uint32_t firstLamp = 0;
  uint32_t numTiles = 0;
  uint32_t tile = 0;
  uint32_t tilesPerRow = 0;
  uint32_t padding[2] = {};
};
static_assert(offsetof(LampShadowPushConstants, texOut) == 64 && sizeof(LampShadowPushConstants) == 96);

const char* kCodeLampShadows = R"(
const uint kKeyShadowTile = 4096u;
const uint kKeyShadowTilesPerRow = 2u;
const uint kFillShadowTile = 512u;
const uint kFillShadowTilesPerRow = 8u;
const float kShadowStart = 1.5;
const float kShadowRange = 40.0;
const float kShadowBias = 0.004;
const float kShadowNormalOffset = 1.0;
const float kShadowFacetOffset = 0.015;
const float kShadowFilterTexels = 2.5;
const float kShadowSlopeLimit = 10.0;

struct LampShadowMap {
  uint tex;
  uint index;
  uint tile;
  uint tilesPerRow;
};

LampShadowMap getLampShadowMap(Frame frame, uint lamp) {
  if (lamp < frame.numKeyShadowLamps) {
    return LampShadowMap(frame.texKeyLampShadows, lamp, kKeyShadowTile, kKeyShadowTilesPerRow);
  }
  return LampShadowMap(frame.texLampShadows, lamp - frame.numKeyShadowLamps, kFillShadowTile, kFillShadowTilesPerRow);
}

vec2 lampOctahedron(vec3 d) {
  d /= abs(d.x) + abs(d.y) + abs(d.z);
  vec2 e = d.y <= 0.0 ? d.xz : (1.0 - abs(d.zx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.z >= 0.0 ? 1.0 : -1.0);
  return e * 0.5 + 0.5;
}

vec3 lampDirection(vec2 uv) {
  vec2 e = uv * 2.0 - 1.0;
  vec3 d = vec3(e.x, abs(e.x) + abs(e.y) - 1.0, e.y);
  if (d.y > 0.0) {
    d.xz = (1.0 - abs(d.zx)) * vec2(d.x >= 0.0 ? 1.0 : -1.0, d.z >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(d);
}

float lampShadowDepth(LampShadowMap map, ivec2 texel) {
  ivec2 tile = ivec2(map.index % map.tilesPerRow, map.index / map.tilesPerRow) * int(map.tile);
  int size = int(map.tile);
  if (texel.x < 0 || texel.x >= size) {
    texel = ivec2(texel.x < 0 ? -1 - texel.x : 2 * size - 1 - texel.x, size - 1 - texel.y);
  }
  if (texel.y < 0 || texel.y >= size) {
    texel = ivec2(size - 1 - texel.x, texel.y < 0 ? -1 - texel.y : 2 * size - 1 - texel.y);
  }
  float depth = texelFetch(kTextures2D[map.tex], tile + clamp(texel, ivec2(0), ivec2(size) - 1), 0).r;
  return depth >= 1.0 ? 1e30 : depth * kShadowRange;
}

float lampShadowLimit(LampShadowMap map, Lamp lamp, vec3 p, vec3 n, out vec3 dir) {
  float texel = distance(p, lamp.position) * 3.14159265 / float(map.tile);
  vec3 d = p + n * (kShadowFacetOffset + kShadowNormalOffset * texel) - lamp.position;
  float dist = length(d);
  dir = d / max(dist, 1e-6);
  float cosine = abs(dot(n, dir));
  float slope = min(sqrt(max(1.0 - cosine * cosine, 0.0)) / max(cosine, 1e-3), kShadowSlopeLimit);
  return dist - kShadowBias - kShadowFilterTexels * texel * slope;
}

float lampShadowNearest(Frame frame, uint index, Lamp lamp, vec3 p, vec3 n) {
  LampShadowMap map = getLampShadowMap(frame, index);
  vec3 dir;
  float limit = lampShadowLimit(map, lamp, p, n, dir);
  return limit <= lampShadowDepth(map, ivec2(lampOctahedron(dir) * float(map.tile))) ? 1.0 : 0.0;
}

const uint kShadowBlockerSamples = 8u;
const uint kShadowKeySamples = 16u;
const uint kShadowFillSamples = 4u;
const float kShadowMaxAngle = 0.15;
const float kShadowMinAngle = 0.0012;
const float kShadowLightScale = 0.0;
const float kShadowGrazingOffset = 0.05;
const float kShadowGoldenAngle = 2.39996323;

float lampShadow(Frame frame, uint index, Lamp lamp, vec3 p, vec3 n, float rotation) {
  LampShadowMap map = getLampShadowMap(frame, index);
  float texelAngle = 3.14159265 / float(map.tile);
  float texel = distance(p, lamp.position) * texelAngle;
  float cosine = dot(n, normalize(lamp.position - p));
  float grazing = 1.0 - clamp(cosine, 0.0, 1.0);
  vec3 d = p + n * (kShadowFacetOffset + kShadowGrazingOffset * grazing * grazing + kShadowNormalOffset * texel) - lamp.position;
  float dist = length(d);
  vec3 dir = d / max(dist, 1e-6);
  float facing = dot(n, dir);
  vec3 t1 = normalize(abs(dir.y) < 0.999 ? cross(dir, vec3(0.0, 1.0, 0.0)) : cross(dir, vec3(1.0, 0.0, 0.0)));
  vec3 t2 = cross(dir, t1);
  float bias = kShadowBias + 2.0 * texel;
  float minAngle = max(1.5 * texelAngle, kShadowMinAngle);
  float lightAngle = clamp(lamp.radius / max(dist, 1e-6), minAngle, kShadowMaxAngle);
  bool isKey = index < frame.numKeyShadowLamps;
  float filterAngle = lightAngle;
  if (isKey) {
    float blockers = 0.0;
    float count = 0.0;
    for (uint i = 0u; i != kShadowBlockerSamples; i++) {
      float r = sqrt((float(i) + 0.5) / float(kShadowBlockerSamples)) * lightAngle;
      float a = float(i) * kShadowGoldenAngle + rotation;
      vec3 sampleDir = normalize(dir + (t1 * cos(a) + t2 * sin(a)) * r);
      float along = dot(n, sampleDir);
      float receiver = along * facing > 1e-4 ? dist * facing / along : dist;
      float depth = lampShadowDepth(map, ivec2(lampOctahedron(sampleDir) * float(map.tile)));
      if (depth < receiver - bias) {
        blockers += depth;
        count += 1.0;
      }
    }
    if (count == 0.0) {
      return 1.0;
    }
    float blocker = blockers / count;
    filterAngle = clamp(kShadowLightScale * lamp.radius * (dist - blocker) / max(blocker * dist, 1e-6), minAngle, kShadowMaxAngle);
  }
  uint numSamples = isKey ? kShadowKeySamples : kShadowFillSamples;
  float lit = 0.0;
  for (uint i = 0u; i != numSamples; i++) {
    float r = sqrt((float(i) + 0.5) / float(numSamples)) * filterAngle;
    float a = float(i) * kShadowGoldenAngle + rotation;
    vec3 sampleDir = normalize(dir + (t1 * cos(a) + t2 * sin(a)) * r);
    float along = dot(n, sampleDir);
    float receiver = along * facing > 1e-4 ? dist * facing / along : dist;
    lit += receiver - bias <= lampShadowDepth(map, ivec2(lampOctahedron(sampleDir) * float(map.tile))) ? 1.0 : 0.0;
  }
  return lit / float(numSamples);
}
)";

const char* kCodeLampShadowPush = R"(
DISPATCH_GROUP_SIZE

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  uint texOut;
  uint firstRow;
  uint firstLamp;
  uint numTiles;
  uint tile;
  uint tilesPerRow;
  uint padding0;
  uint padding1;
} pc;
)";

const char* kCodeLampShadowBakeBody = R"(
void main() {
  uvec2 px = uvec2(DISPATCH_ID.x, DISPATCH_ID.y + pc.firstRow * pc.tile);
  uint index = px.y / pc.tile * pc.tilesPerRow + px.x / pc.tile;
  if (px.x >= pc.tilesPerRow * pc.tile || index >= pc.numTiles) {
    return;
  }
  Lamp lamp = pc.lamps.l[pc.firstLamp + index];
  vec3 dir = lampDirection((vec2(px % pc.tile) + 0.5) / float(pc.tile));
  float start = lamp.radius * kShadowStart;
  uint triangle;
  vec2 bc;
  float t;
  bool isHit = traceOpaque(lamp.position + dir * start, dir, kShadowRange, gl_RayFlagsNoneEXT, triangle, bc, t);
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(isHit ? min((start + t) / kShadowRange, 1.0) : 1.0));
}
)";

class LampShadows {
 public:
  bool create(lvk::IContext* ctx, const SceneRayTracing& rt, const LightGrid& grid, uint32_t numShadowLamps, uint32_t numKeyLamps) {
    numKeyLamps_ = std::min(numKeyLamps, numShadowLamps);
    numFillLamps_ = numShadowLamps - numKeyLamps_;
    const auto atlas = [ctx](uint32_t numLamps, uint32_t tile, uint32_t tilesPerRow, const char* name) {
      return ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_R_UN16,
          .dimensions = {tilesPerRow * tile, std::max((numLamps + tilesPerRow - 1) / tilesPerRow, 1u) * tile},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = name,
      });
    };
    texKey_ = atlas(numKeyLamps_, kKeyShadowTile, kKeyShadowTilesPerRow, "Lamp shadows: key lamps");
    texFill_ = atlas(numFillLamps_, kFillShadowTile, kFillShadowTilesPerRow, "Lamp shadows: fill lamps");
    const std::string body = std::string(kCodeLampShadowPush) + kCodeTraceGLSL + kCodeLampShadows + kCodeLampShadowBakeBody;
    return texKey_.valid() && texFill_.valid() && bake_.create(ctx, rt, grid, body, "Pipeline: lamp shadows");
  }

  void bake(lvk::IContext* ctx, const SceneRefs& scene) const {
    bakeAtlas(ctx, scene, texKey_, 0, numKeyLamps_, kKeyShadowTile, kKeyShadowTilesPerRow);
    bakeAtlas(ctx, scene, texFill_, numKeyLamps_, numFillLamps_, kFillShadowTile, kFillShadowTilesPerRow);
  }

  lvk::TextureHandle getKeyTexture() const {
    return texKey_;
  }
  lvk::TextureHandle getFillTexture() const {
    return texFill_;
  }
  uint32_t getNumLamps() const {
    return numKeyLamps_ + numFillLamps_;
  }
  uint32_t getNumKeyLamps() const {
    return numKeyLamps_;
  }

 private:
  void bakeAtlas(lvk::IContext* ctx,
                 const SceneRefs& scene,
                 lvk::TextureHandle texture,
                 uint32_t firstLamp,
                 uint32_t numLamps,
                 uint32_t tile,
                 uint32_t tilesPerRow) const {
    for (uint32_t row = 0; row * tilesPerRow < numLamps; row++) {
      lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
      const LampShadowPushConstants pc = {
          .scene = scene,
          .texOut = texture.index(),
          .firstRow = row,
          .firstLamp = firstLamp,
          .numTiles = numLamps,
          .tile = tile,
          .tilesPerRow = tilesPerRow,
      };
      bake_.record(buf, pc, tilesPerRow * tile, tile, {.storageImages = {texture}});
      ctx->wait(ctx->submit(buf));
    }
  }

  uint32_t numKeyLamps_ = 0;
  uint32_t numFillLamps_ = 0;
  lvk::Holder<lvk::TextureHandle> texKey_;
  lvk::Holder<lvk::TextureHandle> texFill_;
  TracedPass bake_;
};

} // namespace dawn
