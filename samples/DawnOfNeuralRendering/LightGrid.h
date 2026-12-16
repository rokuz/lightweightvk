/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <lmath/Random.h>

#include "Deferred.h"
#include "Scene.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace dawn {

namespace grid {
enum : uint32_t {
  kMaxLevels = 4,
  kSupportPoints = 8192,
  kSupportNeighbours = 32,
  kBakePoints = 256,
  kBakeRays = 16,
  kBakeBatch = 256,
  kProbeHasLighting = 1,
  kProbeInside = 2,
  kProbeNotBaked = 4,
  kShUpdates = 1,
  kPcaComponents = 512,
  kGeneratorWidth = 512,
  kGeneratorLayers = 6,
  kGeneratorProbes = 4,
  kHidden = 8,
  kCoefficients = 3 * kHidden + kHidden + kHidden * kHidden + kHidden + kHidden + 1,
  kNetworkVec4s = (kCoefficients + 7) / 8,
  kFunctionThreads = 256,
  kGeneratorThreads = kGeneratorWidth / 2,
  kGeneratorWeights =
      kGeneratorLayers * (kGeneratorWidth * kGeneratorWidth + kGeneratorWidth) + kGeneratorWidth * kCoefficients + kCoefficients,
  kDiffusionPasses = 2,
  kLightingClusters = 4,
  kGeneratorMagic = 0x47474C4E,
  kGeneratorVersion = 3,
  kBakeFileMagic = 0x4B42474E,
  kBakeFileVersion = 3,
  kTimingSlots = 4,
  kBudgetMin = 64,
  kBudgetMax = 65535,
  kWarmupPasses = 3,
  kMaskGrid = 32,
  kMaskWords = kSupportPoints / 32,
};
constexpr float kDiffusionSigma = 0.15f;
constexpr float kLookupOffset = 0.2f;
constexpr float kLevelCoverage = 0.001f;
constexpr float kEdgeFadeCells = 1.5f;
constexpr float kProbeBackfaceLimit = 0.25f;
constexpr float kVisibilityBias = 0.3f;
constexpr uint32_t kBakeVersion = 2;
constexpr float kFreeSpaceExtent = 1.001f;
constexpr float kMinBlend = 0.05f;
constexpr float kMaxBlend = 0.25f;
constexpr float kSunDegreesPerBlend = 2.0f;
constexpr float kLampGridCell = 1.0f;
constexpr float kLampGridMargin = 2.0f;
constexpr double kTimeBoxMs = 3.0;
constexpr double kBakeTimeBoxMs = 40.0;
} // namespace grid

const char* kCodeGridTypes = R"(
layout(std430, buffer_reference) readonly buffer Floats {
  float v[];
};
layout(std430, buffer_reference) buffer FloatsRW {
  float v[];
};
layout(std430, buffer_reference) readonly buffer Uints {
  uint v[];
};
layout(std430, buffer_reference) buffer UintsRW {
  uint v[];
};
layout(std430, buffer_reference) readonly buffer Vec4s {
  vec4 v[];
};
layout(std430, buffer_reference) buffer Vec4sRW {
  vec4 v[];
};
layout(std430, buffer_reference) buffer UVec4sRW {
  uvec4 v[];
};
layout(std430, buffer_reference) buffer Nlg {
  Vec4s points;
  Uints neighbours;
  Uints bakePoints;
  UintsRW support;
  FloatsRW phiA;
  FloatsRW phiB;
  UintsRW histogram;
  Vec4sRW scratch;
  UintsRW labels;
  Vec4sRW bakeLight;
  UintsRW shares;
  FloatsRW coefficients;
  Vec4sRW sh;
  UintsRW flags;
  Floats pcaMean;
  Uints pcaBasis;
  Floats weights;
  UVec4sRW networks;
  Uints bakeOrder;
  Uints slots;
  Uints cells;
  Uints lampGrid;
  UintsRW masks;
  Uints maskGrid;
};
)";

const char* kCodeGridPush = R"(
layout(push_constant) uniform PushConstants {
  SCENE_REFS
  uint frameId;
  uint first;
  uint mode;
  float blend;
  uint count;
} pc;
)";

const char* kCodeGridProbes = R"(
const uint kNoProbe = 0xFFFFFFFFu;
const float kNoLookupLimit = 1e30;

void shBasis(vec3 d, out float y[9]) {
  y[0] = 0.282095;
  y[1] = 0.488603 * d.y;
  y[2] = 0.488603 * d.z;
  y[3] = 0.488603 * d.x;
  y[4] = 1.092548 * d.x * d.y;
  y[5] = 1.092548 * d.y * d.z;
  y[6] = 0.315392 * (3.0 * d.z * d.z - 1.0);
  y[7] = 1.092548 * d.x * d.z;
  y[8] = 0.546274 * (d.x * d.x - d.y * d.y);
}

uint probeIndex(ivec3 c, uint level) {
  uvec3 dims = levelDims(level);
  return pc.nlg.slots.v[levelSlots(level) + uint(c.x) + dims.x * (uint(c.y) + dims.y * uint(c.z))];
}

uint probeLevel(uint probe) {
  return pc.nlg.cells.v[probe] >> 30;
}

ivec3 probeCellOf(uint probe) {
  uint packed = pc.nlg.cells.v[probe];
  uvec3 dims = levelDims(packed >> 30);
  uint linear = packed & 0x3FFFFFFFu;
  return ivec3(linear % dims.x, (linear / dims.x) % dims.y, linear / (dims.x * dims.y));
}

vec3 probePosition(ivec3 c, uint level) {
  return levelOrigin(level) + vec3(c) * levelSpacing(level);
}

bool probeCell(vec3 p, uint level, out ivec3 i0, out vec3 f) {
  vec3 u = (p - levelOrigin(level)) / levelSpacing(level);
  vec3 cell = clamp(floor(u), vec3(0.0), vec3(levelDims(level)) - 2.0);
  i0 = ivec3(cell);
  f = clamp(u - cell, vec3(0.0), vec3(1.0));
  return all(greaterThanEqual(u, vec3(0.0))) && all(lessThanEqual(u, vec3(levelDims(level)) - 1.0));
}

float trilinearWeight(ivec3 d, vec3 f) {
  return (d.x != 0 ? f.x : 1.0 - f.x) * (d.y != 0 ? f.y : 1.0 - f.y) * (d.z != 0 ? f.z : 1.0 - f.z);
}

float probeMask(uint probe, vec3 local) {
  vec3 g = (clamp(local, vec3(-1.0), vec3(1.0)) * 0.5 + 0.5) * float(kMaskGrid - 1u);
  ivec3 c0 = min(ivec3(g), ivec3(int(kMaskGrid) - 2));
  vec3 f = g - vec3(c0);
  float mask = 0.0;
  for (uint corner = 0; corner != 8; corner++) {
    ivec3 d = ivec3(corner & 1u, (corner >> 1) & 1u, (corner >> 2) & 1u);
    uvec3 c = uvec3(c0 + d);
    uint node = (c.z * kMaskGrid + c.y) * kMaskGrid + c.x;
    uint point = (pc.nlg.maskGrid.v[node >> 1] >> ((node & 1u) * 16u)) & 0xFFFFu;
    uint bit = (pc.nlg.masks.v[probe * kMaskWords + (point >> 5)] >> (point & 31u)) & 1u;
    mask += trilinearWeight(d, f) * float(bit);
  }
  return mask;
}


void unpackHalf8(uvec4 v, out vec4 lo, out vec4 hi) {
  lo = vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y));
  hi = vec4(unpackHalf2x16(v.z), unpackHalf2x16(v.w));
}

vec4 leakyRelu(vec4 a) {
  return max(a, 0.01 * a);
}

float nlgHidden2(uint c, uint k, vec4 lo, vec4 hi) {
  vec4 rowLo;
  vec4 rowHi;
  unpackHalf8(pc.nlg.networks.v[c + 4u + k], rowLo, rowHi);
  return dot(rowLo, lo) + dot(rowHi, hi);
}

float nlgWeight(uint probe, vec3 x) {
  uint c = probe * kNetworkVec4s;
  vec4 a0;
  vec4 a1;
  vec4 a2;
  vec4 a3;
  vec4 a4;
  vec4 a5;
  unpackHalf8(pc.nlg.networks.v[c + 0u], a0, a1);
  unpackHalf8(pc.nlg.networks.v[c + 1u], a2, a3);
  unpackHalf8(pc.nlg.networks.v[c + 2u], a4, a5);
  vec4 b1Lo;
  vec4 b1Hi;
  unpackHalf8(pc.nlg.networks.v[c + 3u], b1Lo, b1Hi);
  vec4 h1Lo = leakyRelu(
      vec4(dot(a0.xyz, x), dot(vec3(a0.w, a1.xy), x), dot(vec3(a1.zw, a2.x), x), dot(a2.yzw, x)) + b1Lo);
  vec4 h1Hi = leakyRelu(
      vec4(dot(a3.xyz, x), dot(vec3(a3.w, a4.xy), x), dot(vec3(a4.zw, a5.x), x), dot(a5.yzw, x)) + b1Hi);
  vec4 b2Lo;
  vec4 b2Hi;
  unpackHalf8(pc.nlg.networks.v[c + 12u], b2Lo, b2Hi);
  vec4 h2Lo = leakyRelu(vec4(nlgHidden2(c, 0u, h1Lo, h1Hi), nlgHidden2(c, 1u, h1Lo, h1Hi), nlgHidden2(c, 2u, h1Lo, h1Hi),
                             nlgHidden2(c, 3u, h1Lo, h1Hi)) + b2Lo);
  vec4 h2Hi = leakyRelu(vec4(nlgHidden2(c, 4u, h1Lo, h1Hi), nlgHidden2(c, 5u, h1Lo, h1Hi), nlgHidden2(c, 6u, h1Lo, h1Hi),
                             nlgHidden2(c, 7u, h1Lo, h1Hi)) + b2Hi);
  vec4 w3Lo;
  vec4 w3Hi;
  unpackHalf8(pc.nlg.networks.v[c + 13u], w3Lo, w3Hi);
  return unpackHalf2x16(pc.nlg.networks.v[c + 14u].x).x + dot(w3Lo, h2Lo) + dot(w3Hi, h2Hi);
}

vec3 shIrradiance(uint probe, vec3 d) {
  uint s = 9u * probe;
  vec3 e = 0.886227 * pc.nlg.sh.v[s].rgb;
  e += 1.023327 * (d.y * pc.nlg.sh.v[s + 1u].rgb + d.z * pc.nlg.sh.v[s + 2u].rgb + d.x * pc.nlg.sh.v[s + 3u].rgb);
  e += 0.858086 * (d.x * d.y * pc.nlg.sh.v[s + 4u].rgb + d.y * d.z * pc.nlg.sh.v[s + 5u].rgb + d.x * d.z * pc.nlg.sh.v[s + 7u].rgb);
  e += 0.247708 * (3.0 * d.z * d.z - 1.0) * pc.nlg.sh.v[s + 6u].rgb;
  e += 0.429043 * (d.x * d.x - d.y * d.y) * pc.nlg.sh.v[s + 8u].rgb;
  return max(e, vec3(0.0));
}

vec4 nlgLevelSum(uint level, vec3 surface, vec3 n, vec3 r, vec3 v, float lookupLimit, float viewLimit, out vec3 sumR, inout vec4 fallback,
                 inout vec3 fallbackR, inout float pending) {
  vec4 sum = vec4(0.0);
  sumR = vec3(0.0);
  float spacing = levelSpacing(level);
  float offset = kLookupOffset * spacing;
  float along = min(offset, lookupLimit);
  vec3 pos = surface + n * along + v * min(offset - along, viewLimit);
  vec3 seen = surface + v * min(kVisibilityBias * spacing, viewLimit);
  ivec3 i0;
  vec3 f;
  if (!probeCell(pos, level, i0, f)) {
    return sum;
  }
  for (uint corner = 0; corner != 8; corner++) {
    ivec3 d = ivec3(corner & 1u, (corner >> 1) & 1u, (corner >> 2) & 1u);
    uint probe = probeIndex(i0 + d, level);
    if (probe == kNoProbe) {
      continue;
    }
    uint flags = pc.nlg.flags.v[probe];
    bool lit = pc.nlg.sh.v[9u * probe + kShUpdates].w > 0.0;
    bool isPending = !lit && (flags & (kProbeHasLighting | kProbeNotBaked)) != 0u;
    if (level == 0u && isPending) {
      pending += trilinearWeight(d, f);
    }
    if ((flags & kProbeHasLighting) == 0u || !lit) {
      continue;
    }
    vec3 local = (pos - probePosition(i0 + d, level)) / spacing;
    if (any(greaterThan(abs(local), vec3(1.0)))) {
      continue;
    }
    vec3 e = shIrradiance(probe, n);
    vec3 er = shIrradiance(probe, r);
    float facing = smoothstep(-0.05, 0.15, dot(normalize(probePosition(i0 + d, level) - surface), n));
    if (level == 0u) {
      float tri = trilinearWeight(d, f) * facing;
      fallback += vec4(e * tri, tri);
      fallbackR += er * tri;
    }
    float w = kGiMode == kGiProbes ? 0.0 : max(nlgWeight(probe, local), 0.0) * trilinearWeight(d, f) * facing;
    w = w > 0.0 ? w * probeMask(probe, (seen - probePosition(i0 + d, level)) / spacing) : 0.0;
    if (w > 0.0) {
      sum += vec4(e * w, w);
      sumR += er * w;
    }
  }
  return sum;
}

vec3 nlgIrradiance2(vec3 surface, vec3 n, vec3 r, vec3 v, float lookupLimit, float viewLimit, out vec3 resultR, out float outPending, out float outMissing) {
  vec4 fallback = vec4(0.0);
  vec3 fallbackR = vec3(0.0);
  float pending = 0.0;
  vec4 sums[kProbeLevels];
  vec3 sumsR[kProbeLevels];
  for (uint level = 0u; level != kProbeLevels; level++) {
    sumsR[level] = vec3(0.0);
    sums[level] = kGiMode == kGiProbes && level != 0u ? vec4(0.0) : nlgLevelSum(level, surface, n, r, v, lookupLimit, viewLimit, sumsR[level], fallback, fallbackR, pending);
  }
  vec3 result = vec3(0.0);
  resultR = vec3(0.0);
  float remaining = 1.0;
  for (int level = int(kProbeLevels) - 1; level >= 0 && remaining > 1e-3; level--) {
    vec4 sum = sums[level];
    if (sum.w <= 1e-6) {
      continue;
    }
    float t = level == 0 ? 1.0 : clamp(sum.w / kLevelCoverage, 0.0, 1.0);
    float k = remaining * t / sum.w;
    result += k * sum.rgb;
    resultR += k * sumsR[level];
    remaining *= 1.0 - t;
  }
  if (remaining > 1e-3 && fallback.w > 1e-6) {
    result += remaining * fallback.rgb / fallback.w;
    resultR += remaining * fallbackR / fallback.w;
    remaining = 0.0;
  }
  outPending = pending > 0.0 ? pending / (pending + fallback.w) : 0.0;
  outMissing = remaining > 1e-3 ? remaining : 0.0;
  vec3 cells = (surface - kLevelOrigin[0]) / kLevelSpacing[0];
  vec3 inside = min(cells, vec3(kLevelDims[0]) - 1.0 - cells);
  float fade = smoothstep(0.0, kEdgeFadeCells, min(inside.x, inside.z));
  outMissing = 1.0 - fade * (1.0 - outMissing);
  outPending *= fade;
  resultR *= fade;
  return result * fade;
}

vec4 nlgRadiance(vec3 p) {
  ivec3 i0;
  vec3 f;
  if (!probeCell(p, 0u, i0, f)) {
    return vec4(0.0);
  }
  vec4 sum = vec4(0.0);
  for (uint corner = 0; corner != 8; corner++) {
    ivec3 d = ivec3(corner & 1u, (corner >> 1) & 1u, (corner >> 2) & 1u);
    uint probe = probeIndex(i0 + d, 0u);
    if (probe == kNoProbe || (pc.nlg.flags.v[probe] & kProbeHasLighting) == 0u || pc.nlg.sh.v[9u * probe + kShUpdates].w <= 0.0) {
      continue;
    }
    float w = trilinearWeight(d, f);
    sum += vec4(max(pc.nlg.sh.v[9u * probe].rgb * 0.282095, vec3(0.0)) * w, w);
  }
  return sum;
}

vec3 nlgIrradiance(vec3 surface, vec3 n) {
  vec3 unusedR;
  float unusedPending;
  float unusedMissing;
  return nlgIrradiance2(surface, n, n, n, kNoLookupLimit, kNoLookupLimit, unusedR, unusedPending, unusedMissing);
}

const float kSkyGroundAlbedo = 0.15;

vec3 skyAmbient(Frame frame, vec3 n) {
  return skyIrradiance(frame, n) + skyIrradiance(frame, vec3(0.0, 1.0, 0.0)) * kSkyGroundAlbedo * 0.5 * (1.0 - n.y);
}

vec3 nlgIrradianceSky(Frame frame, vec3 surface, vec3 n, vec3 v, float lookupLimit, float viewLimit) {
  vec3 unusedR;
  float pending;
  float missing;
  vec3 irradiance = nlgIrradiance2(surface, n, n, v, lookupLimit, viewLimit, unusedR, pending, missing);
  vec3 sky = skyAmbient(frame, n);
  return mix(irradiance + sky * missing, sky, pending);
}

vec3 nlgIrradianceSky(Frame frame, vec3 surface, vec3 n) {
  return nlgIrradianceSky(frame, surface, n, n, kNoLookupLimit, kNoLookupLimit);
}
)";

const char* kCodeGridTrace = R"(
const float kRayOffset = 0.01;
const float kInvPi = 0.31830988618;
const float kHitOcclusionRadius = 1.5;

uint tea(uint val0, uint val1) {
  uint v0 = val0;
  uint v1 = val1;
  uint s0 = 0;
  for (uint n = 0; n < 16; n++) {
    s0 += 0x9e3779b9;
    v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4);
    v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761e);
  }
  return v0;
}

float rnd(inout uint prev) {
  prev = 1664525u * prev + 1013904223u;
  return float(prev & 0x00FFFFFF) / float(0x01000000);
}

vec4 randomRotation(inout uint seed) {
  float u1 = rnd(seed);
  float u2 = 2.0 * 3.14159265 * rnd(seed);
  float u3 = 2.0 * 3.14159265 * rnd(seed);
  return vec4(sqrt(1.0 - u1) * sin(u2), sqrt(1.0 - u1) * cos(u2), sqrt(u1) * sin(u3), sqrt(u1) * cos(u3));
}

vec3 rotate(vec4 q, vec3 v) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

vec3 fibonacciDirection(uint i, uint count) {
  float k = float(i) + 0.5;
  float phi = 2.0 * 3.14159265 * fract(k * 0.61803398875);
  float z = 1.0 - 2.0 * k / float(count);
  float r = sqrt(max(0.0, 1.0 - z * z));
  return vec3(r * cos(phi), r * sin(phi), z);
}

bool traceFacing(vec3 origin, vec3 dir, float tMax, out bool backFacing) {
  backFacing = false;
  uint triangle;
  vec2 bc;
  float t;
  if (!traceOpaque(origin, dir, tMax, gl_RayFlagsNoneEXT, triangle, bc, t)) {
    return false;
  }
  vec2 uv;
  vec3 normal;
  uint material;
  triangleAt(triangle, bc, uv, normal, material);
  backFacing = dot(normal, dir) > 0.0;
  return true;
}

bool traceClosest(vec3 origin, vec3 dir, out vec3 position, out vec3 normal, out vec3 albedo, out bool backFacing) {
  uint triangle;
  vec2 bc;
  float t;
  if (!traceOpaque(origin, dir, 10000.0, gl_RayFlagsNoneEXT, triangle, bc, t)) {
    return false;
  }
  vec2 uv;
  uint material;
  triangleAt(triangle, bc, uv, normal, material);
  normal = material == kBodyMaterial ? -dir : normalize(normal);
  backFacing = dot(normal, dir) > 0.0;
  if (backFacing) {
    normal = -normal;
  }
  position = origin + dir * t;
#if defined(RAY_TRACING_PIPELINE)
  albedo = g_RayHit.albedo;
#else
  albedo = gridAlbedo(material, uv);
#endif
  return true;
}

vec3 lampIrradiance(vec3 p, vec3 n, inout uint seed) {
  if (pc.numLamps == 0u) {
    return vec3(0.0);
  }
  vec3 lo = vec3(uintBitsToFloat(pc.nlg.lampGrid.v[0]), uintBitsToFloat(pc.nlg.lampGrid.v[1]), uintBitsToFloat(pc.nlg.lampGrid.v[2]));
  float cellSize = uintBitsToFloat(pc.nlg.lampGrid.v[3]);
  uvec3 dims = uvec3(pc.nlg.lampGrid.v[4], pc.nlg.lampGrid.v[5], pc.nlg.lampGrid.v[6]);
  ivec3 cell = ivec3(floor((p - lo) / cellSize));
  if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, ivec3(dims)))) {
    return vec3(0.0);
  }
  uint numCells = dims.x * dims.y * dims.z;
  uint index = (uint(cell.z) * dims.y + uint(cell.y)) * dims.x + uint(cell.x);
  uint first = pc.nlg.lampGrid.v[8u + index];
  uint last = pc.nlg.lampGrid.v[9u + index];
  float total = 0.0;
  float chosenWeight = 0.0;
  uint chosen = 0u;
  float u = rnd(seed);
  for (uint i = first; i != last; i++) {
    uint k = pc.nlg.lampGrid.v[9u + numCells + i];
    Lamp lamp = pc.lamps.l[k];
    vec3 d = lamp.position - p;
    float d2 = max(dot(d, d), lamp.radius * lamp.radius);
    float cosine = dot(n, d) * inversesqrt(d2);
    if (d2 > lamp.range * lamp.range || cosine <= 0.0) {
      continue;
    }
    float w = luminance(lamp.radiance) * lamp.radius * lamp.radius / d2 * cosine;
    total += w;
    if (u * total < w) {
      chosen = k;
      chosenWeight = w;
      u = u * total / w;
    } else {
      u = (u * total - w) / (total - w);
    }
  }
  if (total <= 0.0) {
    return vec3(0.0);
  }
  Lamp lamp = pc.lamps.l[chosen];
  vec3 d = lamp.position - p;
  float dist = max(length(d), lamp.radius * 1.01);
  vec3 dir = d / dist;
  float cosine = dot(n, dir);
  if (cosine <= 0.0 || traceVisibility(p + n * kRayOffset, dir, max(dist - lamp.radius * 1.5, 0.0)) == 0.0) {
    return vec3(0.0);
  }
  float sinAlpha = min(lamp.radius / dist, 1.0);
  return lamp.radiance * (3.14159265 * sinAlpha * sinAlpha * cosine) * (total / chosenWeight);
}

vec3 traceReflection(vec3 origin, vec3 r, bool hasLamps, uint seed, out float hitDistance) {
  vec3 radiance = skyRadiance(pc.frame, normalize(vec3(r.x, abs(r.y), r.z)));
  hitDistance = 1e30;
  vec3 hitPos;
  vec3 hitNormal;
  vec3 hitAlbedo;
  bool hitBack;
  if (traceClosest(origin, r, hitPos, hitNormal, hitAlbedo, hitBack)) {
    vec3 l = pc.frame.sunDirection.xyz;
    hitDistance = distance(origin, hitPos);
    float z = rnd(seed) * 2.0 - 1.0;
    float phi = 2.0 * 3.14159265 * rnd(seed);
    vec3 around = vec3(sqrt(1.0 - z * z) * vec2(cos(phi), sin(phi)), z);
    float hitOcclusion = traceVisibility(hitPos + hitNormal * kRayOffset, normalize(hitNormal + 0.999 * around), kHitOcclusionRadius);
    vec3 hitLight = nlgIrradianceSky(pc.frame, hitPos, hitNormal, -r, 0.0, 0.5 * hitDistance) * hitOcclusion + lampIrradiance(hitPos, hitNormal, seed);
    float hitSun = dot(hitNormal, l);
    if (hitSun > 0.0 && pc.frame.sunIlluminance.g > 0.0) {
      hitLight += pc.frame.sunIlluminance.rgb * hitSun * traceVisibility(hitPos + hitNormal * kRayOffset, l, 1000.0);
    }
    radiance = hitBack ? nlgIrradianceSky(pc.frame, origin, r) * kInvPi : hitAlbedo * hitLight * kInvPi;
  }
  for (uint i = 0u; i != (hasLamps ? pc.numLamps : 0u); i++) {
    Lamp lamp = pc.lamps.l[i];
    vec3 toLamp = lamp.position - origin;
    float along = dot(toLamp, r);
    float miss = dot(toLamp, toLamp) - along * along;
    if (along > 0.0 && miss < lamp.radius * lamp.radius && along < hitDistance) {
      hitDistance = along;
      radiance = lamp.radiance;
    }
  }
  return radiance;
}
)";

const char* kCodeGridSupportCS = R"(
layout (local_size_x = 64) in;

void main() {
  uint point = gl_GlobalInvocationID.x;
  uint local = gl_GlobalInvocationID.y;
  if (point >= kSupportPoints || local >= pc.count) {
    return;
  }
  uint probe = pc.nlg.bakeOrder.v[pc.first + local];
  uint level = probeLevel(probe);
  float spacing = levelSpacing(level);
  vec3 center = probePosition(probeCellOf(probe), level);
  vec3 offset = pc.nlg.points.v[point].xyz * spacing;
  vec3 p = center + offset;
  uint bits = 0u;
  uint flags = 0u;
  bool backfaces = false;
  float dist = length(offset);
  bool back;
  if (dist <= 1e-6) {
    flags |= 1u;
  } else if (!traceFacing(center, offset / dist, dist, back)) {
    flags |= 1u;
  } else if (back) {
    flags |= 4u;
  }
  for (uint k = 0; k != kSupportNeighbours; k++) {
    uint j = pc.nlg.neighbours.v[point * kSupportNeighbours + k];
    vec3 d = pc.nlg.points.v[j].xyz * spacing - offset;
    float len = max(length(d), 1e-6);
    if (!traceFacing(p, d / len, len, back)) {
      bits |= 1u << k;
    } else if (back) {
      backfaces = true;
    }
  }
  if (backfaces) {
    flags |= 2u;
  }
  uint at = (local * kSupportPoints + point) * 2u;
  pc.nlg.support.v[at] = bits;
  pc.nlg.support.v[at + 1u] = flags;
}
)";

const char* kCodeGridLightCS = R"(
#extension GL_KHR_shader_subgroup_arithmetic : require

layout (local_size_x = kBakePoints) in;

shared float partial[kBakePoints / 4u][27];

float shareOf(uint probe, uint point) {
  uint pair = pc.nlg.shares.v[(probe * kBakePoints + point) / 2u];
  vec2 v = unpackHalf2x16(pair);
  return (point & 1u) != 0u ? v.y : v.x;
}

void main() {
  uint local = gl_WorkGroupID.x;
  uint point = gl_LocalInvocationID.x;
  if (local >= pc.count) {
    return;
  }
  uint probe = pc.nlg.bakeOrder.v[pc.first + local];
  uint flags = pc.nlg.flags.v[probe];
  if (pc.mode != 0u && (flags & kProbeHasLighting) == 0u) {
    return;
  }
  float updates = pc.mode != 0u ? pc.nlg.sh.v[9u * probe + kShUpdates].w : 0.0;
  uint level = probeLevel(probe);
  vec3 origin = probePosition(probeCellOf(probe), level) + pc.nlg.points.v[pc.nlg.bakePoints.v[point]].xyz * levelSpacing(level);
  float share = pc.mode == 0u ? 1.0 : shareOf(probe, point);
  vec3 sh[9];
  for (uint i = 0; i != 9; i++) {
    sh[i] = vec3(0.0);
  }
  float back = 0.0;
  if (share > 0.0) {
    uint seed = tea(probe * kBakePoints + point, pc.frameId);
    vec4 q = randomRotation(seed);
    vec3 sunDir = pc.frame.sunDirection.xyz;
    vec3 sunLight = pc.frame.sunIlluminance.rgb;
    for (uint r = 0; r != kBakeRays; r++) {
      vec3 dir = rotate(q, fibonacciDirection(r, kBakeRays));
      vec3 hitPos;
      vec3 hitNormal;
      vec3 albedo;
      bool backFacing;
      vec3 radiance;
      if (!traceClosest(origin, dir, hitPos, hitNormal, albedo, backFacing)) {
        radiance = skyRadiance(pc.frame, dir);
      } else if (backFacing) {
        back += 1.0;
        continue;
      } else {
        vec3 irradiance = vec3(0.0);
        float cosSun = dot(hitNormal, sunDir);
        if (cosSun > 0.0 && sunLight.g > 0.0 && traceVisibility(hitPos + hitNormal * kRayOffset, sunDir, 10000.0) > 0.0) {
          irradiance += sunLight * cosSun;
        }
        if (pc.mode != 0u) {
          irradiance += lampIrradiance(hitPos, hitNormal, seed) + nlgIrradiance(hitPos, hitNormal);
        }
        radiance = albedo * kInvPi * irradiance;
      }
      float y[9];
      shBasis(dir, y);
      for (uint i = 0; i != 9; i++) {
        sh[i] += radiance * y[i];
      }
    }
  }
  float scale = 4.0 * 3.14159265 / float(kBakeRays);
  if (pc.mode == 0u) {
    pc.nlg.bakeLight.v[local * kBakePoints + point] = vec4(sh[0] * scale, back / float(kBakeRays));
    return;
  }
  for (uint i = 0; i != 9; i++) {
    vec3 sum = subgroupAdd(share * sh[i] * scale);
    if (subgroupElect()) {
      partial[gl_SubgroupID][3 * i + 0] = sum.r;
      partial[gl_SubgroupID][3 * i + 1] = sum.g;
      partial[gl_SubgroupID][3 * i + 2] = sum.b;
    }
  }
  barrier();
  float blend = max(pc.blend, 1.0 / (updates + 1.0));
  if (point < 9u) {
    vec4 value = vec4(0.0);
    for (uint k = 0; k != gl_NumSubgroups; k++) {
      value.rgb += vec3(partial[k][3 * point + 0], partial[k][3 * point + 1], partial[k][3 * point + 2]);
    }
    vec4 old = pc.nlg.sh.v[9u * probe + point];
    vec4 next = mix(old, value, blend);
    next.w = point == kShUpdates ? min(updates + 1.0, 1e6) : next.w;
    pc.nlg.sh.v[9u * probe + point] = next;
  }
}
)";

const char* kCodeGridPackCS = R"(
layout (local_size_x = 64) in;

void main() {
  uint index = gl_GlobalInvocationID.x;
  if (index >= pc.count * kNetworkVec4s) {
    return;
  }
  uint probe = pc.nlg.bakeOrder.v[pc.first + index / kNetworkVec4s];
  uint h = 8u * (index % kNetworkVec4s);
  uint c = probe * kCoefficients;
  uvec4 packed;
  for (uint i = 0; i != 4u; i++) {
    float a = h + 2u * i < kCoefficients ? pc.nlg.coefficients.v[c + h + 2u * i] : 0.0;
    float b = h + 2u * i + 1u < kCoefficients ? pc.nlg.coefficients.v[c + h + 2u * i + 1u] : 0.0;
    packed[i] = packHalf2x16(vec2(a, b));
  }
  pc.nlg.networks.v[probe * kNetworkVec4s + index % kNetworkVec4s] = packed;
}
)";

const char* kCodeGridGeneratorCS = R"(
layout (local_size_x = kGeneratorThreads) in;

shared float sX[kGeneratorProbes][kGeneratorThreads];
shared float sH[kGeneratorProbes][kGeneratorWidth];

float leakyRelu(float a) {
  return a > 0.0 ? a : 0.01 * a;
}

void main() {
  uint t = gl_LocalInvocationID.x;
  uint firstLocal = gl_WorkGroupID.x * kGeneratorProbes;
  if (firstLocal >= pc.count) {
    return;
  }
  float acc[kGeneratorProbes][2];
  for (uint p = 0; p != kGeneratorProbes; p++) {
    acc[p][0] = 0.0;
    acc[p][1] = 0.0;
  }
  for (uint chunk = 0; chunk < kSupportPoints; chunk += kGeneratorThreads) {
    float m = pc.nlg.pcaMean.v[chunk + t];
    for (uint p = 0; p != kGeneratorProbes; p++) {
      sX[p][t] = pc.nlg.phiA.v[(firstLocal + p) * kSupportPoints + chunk + t] - m;
    }
    barrier();
    for (uint k = 0; k != kGeneratorThreads; k++) {
      vec2 b = unpackHalf2x16(pc.nlg.pcaBasis.v[(chunk + k) * (kPcaComponents / 2u) + t]);
      for (uint p = 0; p != kGeneratorProbes; p++) {
        float x = sX[p][k];
        acc[p][0] += x * b.x;
        acc[p][1] += x * b.y;
      }
    }
    barrier();
  }
  for (uint p = 0; p != kGeneratorProbes; p++) {
    sH[p][2u * t] = acc[p][0];
    sH[p][2u * t + 1u] = acc[p][1];
  }
  barrier();
  uint offset = 0u;
  for (uint layer = 0; layer != kGeneratorLayers + 1u; layer++) {
    bool last = layer == kGeneratorLayers;
    uint outputs = last ? kCoefficients : kGeneratorWidth;
    uint o0 = t;
    uint o1 = t + kGeneratorThreads;
    uint biasAt = offset + kGeneratorWidth * outputs;
    for (uint p = 0; p != kGeneratorProbes; p++) {
      acc[p][0] = o0 < outputs ? pc.nlg.weights.v[biasAt + o0] : 0.0;
      acc[p][1] = o1 < outputs ? pc.nlg.weights.v[biasAt + o1] : 0.0;
    }
    for (uint i = 0; i != kGeneratorWidth; i++) {
      float w0 = o0 < outputs ? pc.nlg.weights.v[offset + i * outputs + o0] : 0.0;
      float w1 = o1 < outputs ? pc.nlg.weights.v[offset + i * outputs + o1] : 0.0;
      for (uint p = 0; p != kGeneratorProbes; p++) {
        float h = sH[p][i];
        acc[p][0] += w0 * h;
        acc[p][1] += w1 * h;
      }
    }
    barrier();
    for (uint p = 0; p != kGeneratorProbes; p++) {
      if (last) {
        if (o0 < outputs && firstLocal + p < pc.count) {
          pc.nlg.coefficients.v[pc.nlg.bakeOrder.v[pc.first + firstLocal + p] * kCoefficients + o0] = acc[p][0];
        }
      } else if (layer == 0u) {
        sH[p][o0] = leakyRelu(acc[p][0]);
        sH[p][o1] = leakyRelu(acc[p][1]);
      } else {
        sH[p][o0] += leakyRelu(acc[p][0]);
        sH[p][o1] += leakyRelu(acc[p][1]);
      }
    }
    barrier();
    offset = biasAt + outputs;
  }
}
)";

const char* kCodeGridFunctionsCS = R"(
layout (local_size_x = kFunctionThreads) in;

const uint kPointsPerThread = kSupportPoints / kFunctionThreads;
const uint kNoOwner = 0x7C00FFFFu;

shared uint sValid[kSupportPoints / 32u];
shared uint sSeen[kSupportPoints / 32u];
shared uint sReceived[kSupportPoints / 32u];
shared uint sNew[kSupportPoints / 32u];
shared uint sCount[kFunctionThreads];
shared uint sIndex[kFunctionThreads];
shared float sSums[kFunctionThreads * kLightingClusters];
shared vec3 sCentres[kLightingClusters];
shared uint sShares[kBakePoints];
shared uint sMask[kMaskWords];
shared uint sFlag;

uint t;

void sync() {
  memoryBarrierBuffer();
  barrier();
}

bool validAt(uint i) {
  return (sValid[i >> 5] & (1u << (i & 31u))) != 0u;
}

bool receivedAt(uint i) {
  return (sReceived[i >> 5] & (1u << (i & 31u))) != 0u;
}

bool newAt(uint i) {
  return (sNew[i >> 5] & (1u << (i & 31u))) != 0u;
}

void setReceived(uint i) {
  atomicOr(sReceived[i >> 5], 1u << (i & 31u));
}

void setNew(uint i) {
  atomicOr(sNew[i >> 5], 1u << (i & 31u));
}

float trilinear(vec3 p) {
  vec3 a = max(1.0 - abs(p), vec3(0.0));
  return a.x * a.y * a.z;
}

uint reduceCount() {
  barrier();
  if (t == 0u) {
    uint sum = 0u;
    for (uint k = 0; k != kFunctionThreads; k++) {
      sum += sCount[k];
    }
    sFlag = sum;
  }
  barrier();
  uint result = sFlag;
  barrier();
  return result;
}

uint supportBits(uint at) {
  return pc.mode != 0u ? 0xFFFFFFFFu : pc.nlg.support.v[at * 2u];
}

float phiAt(uint parity, uint at) {
  return parity == 0u ? pc.nlg.phiA.v[at] : pc.nlg.phiB.v[at];
}

void setPhi(uint parity, uint at, float w) {
  if (parity == 0u) {
    pc.nlg.phiB.v[at] = w;
  } else {
    pc.nlg.phiA.v[at] = w;
  }
}

vec3 feature(uint at) {
  return log2(max(pc.nlg.scratch.v[at].rgb, vec3(0.0)) + 1e-3);
}

uint nearestCentre(vec3 f) {
  uint best = 0u;
  float bestDistance = 1e30;
  for (uint c = 0; c != kLightingClusters; c++) {
    vec3 d = f - sCentres[c];
    float distance = dot(d, d);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = c;
    }
  }
  return best;
}

void insideStart(uint local, uint base, uint probe) {
  for (uint k = 0; k != kPointsPerThread; k++) {
    pc.nlg.scratch.v[base + t + k * kFunctionThreads] = vec4(0.0);
  }
  sReceived[t] = 0u;
  sync();
  {
    uint bp = pc.nlg.bakePoints.v[t];
    vec4 light = pc.nlg.bakeLight.v[local * kBakePoints + t];
    if (validAt(bp) && light.w < kProbeBackfaceLimit) {
      pc.nlg.scratch.v[base + bp] = vec4(light.rgb, 0.0);
      setReceived(bp);
    }
  }
  sync();
  for (uint pass = 0; pass != 48; pass++) {
    sNew[t] = sReceived[t];
    if (t == 0u) {
      sFlag = 0u;
    }
    barrier();
    for (uint k = 0; k != kPointsPerThread; k++) {
      uint i = t + k * kFunctionThreads;
      if (receivedAt(i)) {
        continue;
      }
      uint bits = supportBits(base + i);
      vec3 sum = vec3(0.0);
      float den = 0.0;
      for (uint n = 0; n != kSupportNeighbours; n++) {
        if ((bits & (1u << n)) == 0u) {
          continue;
        }
        uint j = pc.nlg.neighbours.v[i * kSupportNeighbours + n];
        if (receivedAt(j)) {
          sum += pc.nlg.scratch.v[base + j].rgb;
          den += 1.0;
        }
      }
      if (den > 0.0) {
        pc.nlg.scratch.v[base + i] = vec4(sum / den, 0.0);
        setNew(i);
        sFlag = 1u;
      }
    }
    sync();
    sReceived[t] = sNew[t];
    uint changed = sFlag;
    barrier();
    if (changed == 0u) {
      break;
    }
  }
  uint lit = 0u;
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    if (receivedAt(i) && validAt(i)) {
      lit++;
    }
  }
  sCount[t] = lit;
  if (reduceCount() < kLightingClusters) {
    for (uint k = 0; k != kPointsPerThread; k++) {
      pc.nlg.phiA.v[base + t + k * kFunctionThreads] = 0.0;
    }
    sReceived[t] = 0u;
    sync();
    return;
  }
  if (t == 0u) {
    uint seed = tea(probe, 0x6b6du);
    uint chosen[kLightingClusters];
    for (uint c = 0; c != kLightingClusters; c++) {
      uint i = min(uint(rnd(seed) * float(kSupportPoints)), kSupportPoints - 1u);
      for (uint step = 0; step != kSupportPoints; step++) {
        bool taken = false;
        for (uint d = 0; d != c; d++) {
          taken = taken || chosen[d] == i;
        }
        if (!taken && receivedAt(i) && validAt(i)) {
          break;
        }
        i = (i + 1u) % kSupportPoints;
      }
      chosen[c] = i;
      sCentres[c] = feature(base + i);
    }
  }
  barrier();
  for (uint iteration = 0; iteration != 10; iteration++) {
    float sums[4u * kLightingClusters];
    for (uint m = 0; m != 4u * kLightingClusters; m++) {
      sums[m] = 0.0;
    }
    for (uint k = 0; k != kPointsPerThread; k++) {
      uint i = t + k * kFunctionThreads;
      if (!(receivedAt(i) && validAt(i))) {
        continue;
      }
      vec3 f = feature(base + i);
      uint c = nearestCentre(f);
      sums[4u * c + 0u] += f.x;
      sums[4u * c + 1u] += f.y;
      sums[4u * c + 2u] += f.z;
      sums[4u * c + 3u] += 1.0;
    }
    vec4 total = vec4(0.0);
    for (uint m = 0; m != 4u; m++) {
      for (uint c = 0; c != kLightingClusters; c++) {
        sSums[t * kLightingClusters + c] = sums[4u * c + m];
      }
      barrier();
      if (t < kLightingClusters) {
        for (uint k = 0; k != kFunctionThreads; k++) {
          total[m] += sSums[k * kLightingClusters + t];
        }
      }
      barrier();
    }
    if (t < kLightingClusters && total.w > 0.0) {
      sCentres[t] = total.xyz / total.w;
    }
    barrier();
  }
  {
    uint counts[kLightingClusters];
    for (uint c = 0; c != kLightingClusters; c++) {
      counts[c] = 0u;
    }
    for (uint k = 0; k != kPointsPerThread; k++) {
      uint i = t + k * kFunctionThreads;
      if (receivedAt(i) && validAt(i)) {
        counts[nearestCentre(feature(base + i))]++;
      }
    }
    for (uint c = 0; c != kLightingClusters; c++) {
      sSums[t * kLightingClusters + c] = float(counts[c]);
    }
    barrier();
    if (t == 0u) {
      uint largest = 0u;
      float largestCount = -1.0;
      for (uint c = 0; c != kLightingClusters; c++) {
        float count = 0.0;
        for (uint k = 0; k != kFunctionThreads; k++) {
          count += sSums[k * kLightingClusters + c];
        }
        if (count > largestCount) {
          largestCount = count;
          largest = c;
        }
      }
      sFlag = largest;
    }
    barrier();
  }
  uint largest = sFlag;
  sNew[t] = 0u;
  barrier();
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    bool member = receivedAt(i) && validAt(i) && nearestCentre(feature(base + i)) == largest;
    if (member) {
      setNew(i);
    }
    pc.nlg.labels.v[base + i] = member ? i : kSupportPoints;
  }
  sync();
  for (uint pass = 0; pass != 96; pass++) {
    if (t == 0u) {
      sFlag = 0u;
    }
    barrier();
    for (uint k = 0; k != kPointsPerThread; k++) {
      uint i = t + k * kFunctionThreads;
      if (!newAt(i)) {
        continue;
      }
      uint current = pc.nlg.labels.v[base + i];
      uint label = current;
      uint bits = supportBits(base + i);
      for (uint n = 0; n != kSupportNeighbours; n++) {
        if ((bits & (1u << n)) == 0u) {
          continue;
        }
        uint j = pc.nlg.neighbours.v[i * kSupportNeighbours + n];
        if (newAt(j)) {
          label = min(label, pc.nlg.labels.v[base + j]);
        }
      }
      if (label < current) {
        pc.nlg.labels.v[base + i] = label;
        sFlag = 1u;
      }
    }
    sync();
    uint changed = sFlag;
    barrier();
    if (changed == 0u) {
      break;
    }
  }
  for (uint k = 0; k != kPointsPerThread; k++) {
    pc.nlg.histogram.v[base + t + k * kFunctionThreads] = 0u;
  }
  sync();
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    if (newAt(i)) {
      atomicAdd(pc.nlg.histogram.v[base + pc.nlg.labels.v[base + i]], 1u);
    }
  }
  sync();
  {
    uint bestCount = 0u;
    uint bestIndex = 0u;
    for (uint k = 0; k != kPointsPerThread; k++) {
      uint i = t + k * kFunctionThreads;
      uint count = pc.nlg.histogram.v[base + i];
      if (count > bestCount || (count == bestCount && count > 0u && i < bestIndex)) {
        bestCount = count;
        bestIndex = i;
      }
    }
    sCount[t] = bestCount;
    sIndex[t] = bestIndex;
    barrier();
    if (t == 0u) {
      uint best = 0u;
      uint bestAt = 0u;
      for (uint k = 0; k != kFunctionThreads; k++) {
        if (sCount[k] > best || (sCount[k] == best && best > 0u && sIndex[k] < bestAt)) {
          best = sCount[k];
          bestAt = sIndex[k];
        }
      }
      sFlag = bestAt;
    }
    barrier();
  }
  uint component = sFlag;
  sReceived[t] = 0u;
  barrier();
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    float w = newAt(i) && pc.nlg.labels.v[base + i] == component ? trilinear(pc.nlg.points.v[i].xyz) : 0.0;
    pc.nlg.phiA.v[base + i] = w;
    if (w > 0.0) {
      setReceived(i);
    }
  }
  sync();
}

void diffuse(uint base, uint parity) {
  sNew[t] = sReceived[t];
  barrier();
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    float w = phiAt(parity, base + i);
    if (!receivedAt(i) && validAt(i)) {
      uint bits = supportBits(base + i);
      vec3 pi = pc.nlg.points.v[i].xyz;
      float num = 0.0;
      float den = 0.0;
      for (uint n = 0; n != kSupportNeighbours; n++) {
        if ((bits & (1u << n)) == 0u) {
          continue;
        }
        uint j = pc.nlg.neighbours.v[i * kSupportNeighbours + n];
        if (!receivedAt(j)) {
          continue;
        }
        vec3 d = pc.nlg.points.v[j].xyz - pi;
        float g = exp(-dot(d, d) / (2.0 * kDiffusionSigma * kDiffusionSigma));
        num += g * phiAt(parity, base + j);
        den += g;
      }
      if (den > 0.0) {
        w = num / den;
        setNew(i);
      }
    }
    setPhi(parity, base + i, w);
  }
  sync();
  sReceived[t] = sNew[t];
  barrier();
}

void attributeSupport(uint local, uint base, uint probe, bool inside) {
  for (uint k = 0; k != kPointsPerThread; k++) {
    pc.nlg.labels.v[base + t + k * kFunctionThreads] = kNoOwner;
  }
  sReceived[t] = 0u;
  sync();
  {
    uint bp = pc.nlg.bakePoints.v[t];
    if (validAt(bp) && (pc.mode == 2u || pc.nlg.bakeLight.v[local * kBakePoints + t].w < kProbeBackfaceLimit)) {
      pc.nlg.labels.v[base + bp] = t;
      setReceived(bp);
    }
  }
  sync();
  for (uint pass = 0; pass != 64; pass++) {
    sNew[t] = 0u;
    if (t == 0u) {
      sFlag = 0u;
    }
    barrier();
    for (uint k = 0; k != kPointsPerThread; k++) {
      uint i = t + k * kFunctionThreads;
      if (!validAt(i)) {
        continue;
      }
      uint current = pc.nlg.labels.v[base + i];
      uint best = current;
      uint bits = supportBits(base + i);
      vec3 pi = pc.nlg.points.v[i].xyz;
      for (uint n = 0; n != kSupportNeighbours; n++) {
        if ((bits & (1u << n)) == 0u) {
          continue;
        }
        uint j = pc.nlg.neighbours.v[i * kSupportNeighbours + n];
        if (!receivedAt(j) && !newAt(j)) {
          continue;
        }
        uint pj = pc.nlg.labels.v[base + j];
        float dj = unpackHalf2x16(pj >> 16).x + distance(pc.nlg.points.v[j].xyz, pi);
        uint candidate = (packHalf2x16(vec2(dj, 0.0)) << 16) | (pj & 0xFFFFu);
        best = min(best, candidate);
      }
      if (best < current) {
        pc.nlg.labels.v[base + i] = best;
        setNew(i);
        sFlag = 1u;
      }
    }
    sync();
    uint changed = sFlag;
    sReceived[t] = sNew[t];
    barrier();
    if (changed == 0u) {
      break;
    }
  }
  sShares[t] = 0u;
  barrier();
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    if (!validAt(i)) {
      continue;
    }
    uint owner = pc.nlg.labels.v[base + i] & 0xFFFFu;
    if (owner == 0xFFFFu) {
      continue;
    }
    float w = pc.nlg.phiA.v[base + i];
    if (w > 0.0) {
      atomicAdd(sShares[owner], uint(w * 65536.0 + 0.5));
    }
  }
  barrier();
  if (t == 0u) {
    uint sum = 0u;
    for (uint b = 0; b != kBakePoints; b++) {
      sum += sShares[b];
    }
    sFlag = sum;
  }
  barrier();
  uint total = sFlag;
  if (t < kBakePoints / 2u) {
    vec2 v = total > 0u ? vec2(float(sShares[2u * t]), float(sShares[2u * t + 1u])) / float(total) : vec2(0.0);
    pc.nlg.shares.v[(probe * kBakePoints) / 2u + t] = packHalf2x16(v);
  }
  if (t == 0u) {
    pc.nlg.flags.v[probe] = (total > 0u ? kProbeHasLighting : 0u) | (inside ? kProbeInside : 0u);
  }
}

void copyReference(uint probe, bool shares) {
  if (shares && t < kBakePoints / 2u) {
    pc.nlg.shares.v[(probe * kBakePoints) / 2u + t] = pc.nlg.shares.v[(kNumProbes * kBakePoints) / 2u + t];
  }
  if (t < kCoefficients) {
    pc.nlg.coefficients.v[probe * kCoefficients + t] = pc.nlg.coefficients.v[kNumProbes * kCoefficients + t];
  }
  if (shares && t == 0u) {
    pc.nlg.flags.v[probe] = kProbeHasLighting;
  }
}

void main() {
  uint local = gl_WorkGroupID.x;
  t = gl_LocalInvocationID.x;
  if (local >= pc.count) {
    return;
  }
  uint probe = pc.nlg.bakeOrder.v[pc.first + local];
  uint base = local * kSupportPoints;
  if (pc.mode == 1u) {
    sCount[t] = pc.nlg.bakeLight.v[local * kBakePoints + t].w < kProbeBackfaceLimit ? 1u : 0u;
    bool allSeeds = reduceCount() == kBakePoints;
    copyReference(probe, allSeeds);
    if (allSeeds) {
      for (uint w = t; w < kMaskWords; w += kFunctionThreads) {
        pc.nlg.masks.v[probe * kMaskWords + w] = 0xFFFFFFFFu;
      }
      return;
    }
  }
  sValid[t] = 0u;
  sSeen[t] = 0u;
  barrier();
  uint centreBack = 0u;
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    uint flags = pc.mode != 0u ? 1u : pc.nlg.support.v[(base + i) * 2u + 1u];
    bool valid = (flags & 2u) == 0u;
    bool seen = valid && (flags & 1u) != 0u;
    if ((flags & 4u) != 0u) {
      centreBack++;
    }
    if (valid) {
      atomicOr(sValid[i >> 5], 1u << (i & 31u));
    }
    if (seen) {
      atomicOr(sSeen[i >> 5], 1u << (i & 31u));
    }
    pc.nlg.phiA.v[base + i] = seen ? trilinear(pc.nlg.points.v[i].xyz) : 0.0;
  }
  sCount[t] = centreBack;
  bool inside = float(reduceCount()) > kProbeBackfaceLimit * float(kSupportPoints);
  sReceived[t] = sSeen[t];
  sync();
  if (inside) {
    insideStart(local, base, probe);
  }
  for (uint pass = 0; pass != kDiffusionPasses; pass++) {
    diffuse(base, pass & 1u);
  }
  attributeSupport(local, base, probe, inside);
  for (uint w = t; w < kMaskWords; w += kFunctionThreads) {
    sMask[w] = 0u;
  }
  barrier();
  for (uint k = 0; k != kPointsPerThread; k++) {
    uint i = t + k * kFunctionThreads;
    if (pc.nlg.phiA.v[base + i] > 0.0) {
      atomicOr(sMask[i >> 5], 1u << (i & 31u));
    }
  }
  barrier();
  for (uint w = t; w < kMaskWords; w += kFunctionThreads) {
    pc.nlg.masks.v[probe * kMaskWords + w] = sMask[w];
  }
}
)";

enum GiMode : uint32_t {
  GiMode_Neural = 0,
  GiMode_Probes,
  GiMode_Reference,
};

enum ShaderPrefix : uint32_t {
  ShaderPrefix_Graphics = 0,
  ShaderPrefix_Compute,
  ShaderPrefix_RayTracing,
};

struct GridPushConstants {
  SceneRefs scene;
  uint32_t frameId = 0;
  uint32_t first = 0;
  uint32_t mode = 0;
  float blend = 0.0f;
  uint32_t count = 0;
};
static_assert(offsetof(GridPushConstants, frameId) == 64);

struct GridBuffers {
  uint64_t points;
  uint64_t neighbours;
  uint64_t bakePoints;
  uint64_t support;
  uint64_t phiA;
  uint64_t phiB;
  uint64_t histogram;
  uint64_t scratch;
  uint64_t labels;
  uint64_t bakeLight;
  uint64_t shares;
  uint64_t coefficients;
  uint64_t sh;
  uint64_t flags;
  uint64_t pcaMean;
  uint64_t pcaBasis;
  uint64_t weights;
  uint64_t networks;
  uint64_t bakeOrder;
  uint64_t slots;
  uint64_t cells;
  uint64_t lampGrid;
  uint64_t masks;
  uint64_t maskGrid;
};

struct GridBakeHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t key;
  uint32_t numProbes;
  uint32_t networkWords;
  uint32_t shareWords;
  uint32_t reserved;
};

inline bool triangleOverlapsCube(const vec3& a, const vec3& b, const vec3& c, float h) {
  for (uint32_t i = 0; i != 3; i++) {
    if (std::min(a[i], std::min(b[i], c[i])) > h || std::max(a[i], std::max(b[i], c[i])) < -h) {
      return false;
    }
  }
  const vec3 edges[3] = {b - a, c - b, a - c};
  for (const vec3& e : edges) {
    const vec3 axes[3] = {vec3(0.0f, -e.z, e.y), vec3(e.z, 0.0f, -e.x), vec3(-e.y, e.x, 0.0f)};
    for (const vec3& n : axes) {
      const float pa = glm::dot(n, a);
      const float pb = glm::dot(n, b);
      const float pc = glm::dot(n, c);
      const float r = h * (std::abs(n.x) + std::abs(n.y) + std::abs(n.z));
      if (std::min(pa, std::min(pb, pc)) > r || std::max(pa, std::max(pb, pc)) < -r) {
        return false;
      }
    }
  }
  const vec3 n = glm::cross(edges[0], edges[1]);
  return std::abs(glm::dot(n, a)) <= h * (std::abs(n.x) + std::abs(n.y) + std::abs(n.z));
}

inline uint64_t hashBytes(uint64_t h, const void* data, size_t size) {
  const uint8_t* bytes = (const uint8_t*)data;
  for (size_t i = 0; i != size; i++) {
    h = (h ^ bytes[i]) * 1099511628211ull;
  }
  return h;
}

class LightGrid {
 public:
  struct Level {
    vec3 origin;
    float spacing;
    uint32_t dims[3];
    uint32_t slots;
  };

  bool loadGenerator(const std::vector<uint8_t>& blob) {
    if (blob.size() < 32) {
      return false;
    }
    const uint32_t* header = (const uint32_t*)blob.data();
    const bool isKnownVersion = header[1] == grid::kGeneratorVersion || header[1] == grid::kGeneratorVersion - 1;
    const bool isShape = header[2] == grid::kSupportPoints && header[3] == grid::kPcaComponents && header[4] == grid::kGeneratorWidth &&
                         header[5] == grid::kGeneratorLayers && header[6] == grid::kCoefficients;
    const size_t floatSize = 32 + sizeof(float) * 3 * grid::kSupportPoints + sizeof(float) * grid::kSupportPoints +
                             sizeof(uint16_t) * grid::kSupportPoints * grid::kPcaComponents + sizeof(float) * grid::kGeneratorWeights +
                             sizeof(float) * grid::kCoefficients;
    if (header[0] != grid::kGeneratorMagic || !isKnownVersion || !isShape || blob.size() < floatSize) {
      return false;
    }
    const float* at = (const float*)(blob.data() + 32);
    points_.resize(grid::kSupportPoints);
    for (uint32_t i = 0; i != grid::kSupportPoints; i++) {
      points_[i] = vec4(at[3 * i], at[3 * i + 1], at[3 * i + 2], 0.0f);
    }
    at += 3 * grid::kSupportPoints;
    mean_.assign(at, at + grid::kSupportPoints);
    at += grid::kSupportPoints;
    basis_.assign((const uint32_t*)at, (const uint32_t*)at + grid::kSupportPoints * grid::kPcaComponents / 2);
    at += grid::kSupportPoints * grid::kPcaComponents / 2;
    weights_.assign(at, at + grid::kGeneratorWeights);
    buildSupportGraph();
    buildMaskGrid();
    return true;
  }

  void build(const BistroWorld& world, const vec3& regionMin, const vec3& regionMax, float spacing, uint32_t numLevels) {
    buildLampGrid(world.lamps, regionMin, regionMax);
    const vec3 size = regionMax - regionMin;
    std::vector<uint32_t> complexProbes;
    std::vector<uint32_t> freeProbes;
    const std::vector<npt::BistroVertex>& vertices = world.scene.vertices;
    const std::vector<uint32_t>& indices = world.scene.indices;
    for (uint32_t level = 0; level != std::min(numLevels, uint32_t(grid::kMaxLevels)); level++) {
      const float s = spacing / float(1u << level);
      const Level l = {
          .origin = regionMin - 0.5f * s,
          .spacing = s,
          .dims = {uint32_t(std::floor(size.x / s)) + 2, uint32_t(std::floor(size.y / s)) + 2, uint32_t(std::floor(size.z / s)) + 2},
          .slots = uint32_t(slots_.size()),
      };
      const size_t numLattice = size_t(l.dims[0]) * l.dims[1] * l.dims[2];
      std::vector<uint8_t> marks(numLattice, 0);
      const uint32_t numThreads = std::clamp(std::thread::hardware_concurrency(), 1u, l.dims[2]);
      std::vector<std::thread> threads;
      for (uint32_t w = 0; w != numThreads; w++) {
        threads.emplace_back([&, w]() {
          const vec3 maxCell = vec3(float(l.dims[0] - 1), float(l.dims[1] - 1), float(l.dims[2] - 1));
          const vec3 latticeMax = l.origin + maxCell * s;
          const float half = grid::kFreeSpaceExtent * s;
          for (size_t t = 0; t + 2 < indices.size(); t += 3) {
            vec3 v[3];
            vec3 lo = vec3(1e30f);
            vec3 hi = vec3(-1e30f);
            for (uint32_t k = 0; k != 3; k++) {
              const npt::BistroVertex& bv = vertices[indices[t + k]];
              v[k] = vec3(bv.position[0], bv.position[1], bv.position[2]) * kWorldScale;
              lo = glm::min(lo, v[k]);
              hi = glm::max(hi, v[k]);
            }
            const bool isOutside = glm::any(glm::lessThan(hi, l.origin - s)) || glm::any(glm::greaterThan(lo, latticeMax + s));
            if (isOutside) {
              continue;
            }
            const vec3 a = glm::clamp(glm::floor((lo - l.origin) / s) - 1.0f, vec3(0.0f), maxCell);
            const vec3 b = glm::clamp(glm::floor((hi - l.origin) / s) + 2.0f, vec3(0.0f), maxCell);
            const uint32_t z0 = uint32_t(a.z) + (w + numThreads - uint32_t(a.z) % numThreads) % numThreads;
            for (uint32_t z = z0; z <= uint32_t(b.z); z += numThreads) {
              for (uint32_t y = uint32_t(a.y); y <= uint32_t(b.y); y++) {
                for (uint32_t x = uint32_t(a.x); x <= uint32_t(b.x); x++) {
                  uint8_t& m = marks[x + size_t(l.dims[0]) * (y + size_t(l.dims[1]) * z)];
                  if (m != 2) {
                    const vec3 p = l.origin + vec3(float(x), float(y), float(z)) * s;
                    m = triangleOverlapsCube(v[0] - p, v[1] - p, v[2] - p, half) ? 2 : 1;
                  }
                }
              }
            }
          }
        });
      }
      for (std::thread& thread : threads) {
        thread.join();
      }
      slots_.resize(slots_.size() + numLattice, ~0u);
      for (size_t i = 0; i != numLattice; i++) {
        const uint8_t m = marks[i];
        if (m == 0 || (level && m != 2)) {
          continue;
        }
        slots_[l.slots + i] = uint32_t(cells_.size());
        (m == 2 ? complexProbes : freeProbes).push_back(uint32_t(cells_.size()));
        cells_.push_back(uint32_t(i) | (level << 30));
      }
      levels_.push_back(l);
    }
    numProbes_ = uint32_t(cells_.size());
    numComplex_ = uint32_t(complexProbes.size());
    bakeOrder_ = complexProbes;
    bakeOrder_.insert(bakeOrder_.end(), freeProbes.begin(), freeProbes.end());
    bakeOrder_.push_back(numProbes_);
    const uint32_t numIndices = uint32_t(indices.size());
    key_ = hashBytes(14695981039346656037ull, cells_.data(), cells_.size() * sizeof(uint32_t));
    key_ = hashBytes(key_, levels_.data(), levels_.size() * sizeof(Level));
    key_ = hashBytes(key_, weights_.data(), weights_.size() * sizeof(float));
    key_ = hashBytes(key_, points_.data(), points_.size() * sizeof(vec4));
    key_ = hashBytes(key_, &numIndices, sizeof(numIndices));
    key_ = hashBytes(key_, &grid::kBakeVersion, sizeof(grid::kBakeVersion));
    LLOGL("Neural Light Grid: %zu levels, %u x %u x %u probes %.2f m apart, %u probes, %u in free space\n",
          levels_.size(),
          levels_[0].dims[0],
          levels_[0].dims[1],
          levels_[0].dims[2],
          spacing,
          numProbes_,
          numProbes_ - numComplex_);
  }

  void setGiMode(GiMode mode) {
    giMode_ = mode;
  }
  GiMode getGiMode() const {
    return giMode_;
  }

  std::string getShaderPrefix(ShaderPrefix kind) const {
    const char* bindless = kind == ShaderPrefix_Compute      ? kCodeComputeBindless
                           : kind == ShaderPrefix_RayTracing ? kCodeRayTracingBindless
                                                             : "";
    return std::string(bindless) + kCodeColor + kCodeSceneCommon + kCodeFrame + kCodeSkyGLSL + getConstants() + kCodeGridTypes + kCodeLamps;
  }
  std::string getConstants() const {
    std::string c;
    const auto addUint = [&c](const char* name, uint32_t value) {
      c += std::string("const uint ") + name + " = " + std::to_string(value) + "u;\n";
    };
    const auto addFloat = [&c](const char* name, float value) {
      char text[64];
      snprintf(text, sizeof(text), "%.8f", value);
      c += std::string("const float ") + name + " = " + text + ";\n";
    };
    addUint("kNumProbes", numProbes_);
    addFloat("kProbeBackfaceLimit", grid::kProbeBackfaceLimit);
    addUint("kSupportPoints", grid::kSupportPoints);
    addUint("kSupportNeighbours", grid::kSupportNeighbours);
    addUint("kBakePoints", grid::kBakePoints);
    addUint("kBakeRays", grid::kBakeRays);
    addUint("kPcaComponents", grid::kPcaComponents);
    addUint("kGeneratorWidth", grid::kGeneratorWidth);
    addUint("kGeneratorLayers", grid::kGeneratorLayers);
    addUint("kGeneratorProbes", grid::kGeneratorProbes);
    addUint("kGeneratorThreads", grid::kGeneratorThreads);
    addUint("kFunctionThreads", grid::kFunctionThreads);
    addUint("kCoefficients", grid::kCoefficients);
    addUint("kNetworkVec4s", grid::kNetworkVec4s);
    addFloat("kDiffusionSigma", grid::kDiffusionSigma);
    addUint("kDiffusionPasses", grid::kDiffusionPasses);
    addUint("kLightingClusters", grid::kLightingClusters);
    addUint("kMaskGrid", grid::kMaskGrid);
    addUint("kMaskWords", grid::kMaskWords);
    addFloat("kVisibilityBias", grid::kVisibilityBias);
    addFloat("kLookupOffset", grid::kLookupOffset);
    addFloat("kLevelCoverage", grid::kLevelCoverage);
    addFloat("kEdgeFadeCells", grid::kEdgeFadeCells);
    addUint("kProbeHasLighting", grid::kProbeHasLighting);
    addUint("kProbeInside", grid::kProbeInside);
    addUint("kProbeNotBaked", grid::kProbeNotBaked);
    addUint("kShUpdates", grid::kShUpdates);
    addUint("kGiMode", giMode_);
    addUint("kGiProbes", GiMode_Probes);
    std::string dims;
    std::string origins;
    std::string spacings;
    std::string slots;
    for (const Level& l : levels_) {
      const char* sep = dims.empty() ? "" : ", ";
      char item[160];
      snprintf(item, sizeof(item), "%suvec3(%u, %u, %u)", sep, l.dims[0], l.dims[1], l.dims[2]);
      dims += item;
      snprintf(item, sizeof(item), "%svec3(%.8f, %.8f, %.8f)", sep, l.origin.x, l.origin.y, l.origin.z);
      origins += item;
      snprintf(item, sizeof(item), "%s%.8f", sep, l.spacing);
      spacings += item;
      snprintf(item, sizeof(item), "%s%uu", sep, l.slots);
      slots += item;
    }
    const std::string n = std::to_string(levels_.size());
    c += "const uint kProbeLevels = " + n + "u;\n";
    c += "const uvec3 kLevelDims[" + n + "] = uvec3[](" + dims + ");\n";
    c += "const vec3 kLevelOrigin[" + n + "] = vec3[](" + origins + ");\n";
    c += "const float kLevelSpacing[" + n + "] = float[](" + spacings + ");\n";
    c += "const uint kLevelSlots[" + n + "] = uint[](" + slots + ");\n";
    const auto select = [&c, this](const char* type, const char* name, const char* array) {
      std::string body = std::string(array) + "[0]";
      for (size_t i = 1; i < levels_.size(); i++) {
        body = "level == " + std::to_string(i) + "u ? " + array + "[" + std::to_string(i) + "] : " + body;
      }
      c += std::string(type) + " " + name + "(uint level) {\n  return " + body + ";\n}\n";
    };
    select("uvec3", "levelDims", "kLevelDims");
    select("vec3", "levelOrigin", "kLevelOrigin");
    select("float", "levelSpacing", "kLevelSpacing");
    select("uint", "levelSlots", "kLevelSlots");
    return c;
  }

  bool create(lvk::IContext* ctx, const std::string& prefix, const std::string& bakePath) {
    bakePath_ = bakePath;
    const auto storage = [ctx](size_t size, const void* data, const char* name) {
      return ctx->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = std::max(size, size_t(16)),
          .data = data,
          .debugName = name,
      });
    };
    const size_t batchPoints = size_t(grid::kSupportPoints) * grid::kBakeBatch;
    bufPoints_ = storage(sizeof(vec4) * points_.size(), points_.data(), "Buffer: NLG support points");
    bufNeighbours_ = storage(sizeof(uint32_t) * neighbours_.size(), neighbours_.data(), "Buffer: NLG neighbours");
    bufBakePoints_ = storage(sizeof(uint32_t) * bakePoints_.size(), bakePoints_.data(), "Buffer: NLG bake points");
    bufSupport_ = storage(sizeof(uint32_t) * 2 * batchPoints, nullptr, "Buffer: NLG support visibility");
    bufPhiA_ = storage(sizeof(float) * batchPoints, nullptr, "Buffer: NLG functions A");
    bufPhiB_ = storage(sizeof(float) * batchPoints, nullptr, "Buffer: NLG functions B");
    bufScratch_ = storage(sizeof(vec4) * batchPoints, nullptr, "Buffer: NLG lighting of the support");
    bufLabels_ = storage(sizeof(uint32_t) * batchPoints, nullptr, "Buffer: NLG labels");
    bufBakeLight_ = storage(sizeof(vec4) * grid::kBakePoints * grid::kBakeBatch, nullptr, "Buffer: NLG bake point lighting");
    bufShares_ = storage(sizeof(uint32_t) * (grid::kBakePoints / 2) * (numProbes_ + 1), nullptr, "Buffer: NLG shares");
    bufCoefficients_ = storage(sizeof(float) * grid::kCoefficients * (numProbes_ + 1), nullptr, "Buffer: NLG coefficients");
    bufSh_ = storage(sizeof(vec4) * 9 * numProbes_, nullptr, "Buffer: NLG lighting");
    bufFlags_ = storage(sizeof(uint32_t) * (numProbes_ + 1), nullptr, "Buffer: NLG flags");
    bufPcaMean_ = storage(sizeof(float) * mean_.size(), mean_.data(), "Buffer: NLG PCA mean");
    bufPcaBasis_ = storage(sizeof(uint32_t) * basis_.size(), basis_.data(), "Buffer: NLG PCA basis");
    bufWeights_ = storage(sizeof(float) * weights_.size(), weights_.data(), "Buffer: NLG generator");
    bufNetworks_ = storage(sizeof(uint32_t) * 4 * grid::kNetworkVec4s * numProbes_, nullptr, "Buffer: NLG networks");
    bufBakeOrder_ = storage(sizeof(uint32_t) * bakeOrder_.size(), bakeOrder_.data(), "Buffer: NLG bake order");
    bufSlots_ = storage(sizeof(uint32_t) * slots_.size(), slots_.data(), "Buffer: NLG probe slots");
    bufCells_ = storage(sizeof(uint32_t) * cells_.size(), cells_.data(), "Buffer: NLG probe cells");
    bufLampGrid_ = storage(sizeof(uint32_t) * lampGrid_.size(), lampGrid_.data(), "Buffer: NLG lamp grid");
    bufMasks_ = storage(sizeof(uint32_t) * grid::kMaskWords * (numProbes_ + 1), nullptr, "Buffer: NLG probe masks");
    bufMaskGrid_ = storage(sizeof(uint32_t) * maskGrid_.size(), maskGrid_.data(), "Buffer: NLG mask grid");
    const GridBuffers addresses = {
        .points = ctx->gpuAddress(bufPoints_),
        .neighbours = ctx->gpuAddress(bufNeighbours_),
        .bakePoints = ctx->gpuAddress(bufBakePoints_),
        .support = ctx->gpuAddress(bufSupport_),
        .phiA = ctx->gpuAddress(bufPhiA_),
        .phiB = ctx->gpuAddress(bufPhiB_),
        .histogram = ctx->gpuAddress(bufPhiB_),
        .scratch = ctx->gpuAddress(bufScratch_),
        .labels = ctx->gpuAddress(bufLabels_),
        .bakeLight = ctx->gpuAddress(bufBakeLight_),
        .shares = ctx->gpuAddress(bufShares_),
        .coefficients = ctx->gpuAddress(bufCoefficients_),
        .sh = ctx->gpuAddress(bufSh_),
        .flags = ctx->gpuAddress(bufFlags_),
        .pcaMean = ctx->gpuAddress(bufPcaMean_),
        .pcaBasis = ctx->gpuAddress(bufPcaBasis_),
        .weights = ctx->gpuAddress(bufWeights_),
        .networks = ctx->gpuAddress(bufNetworks_),
        .bakeOrder = ctx->gpuAddress(bufBakeOrder_),
        .slots = ctx->gpuAddress(bufSlots_),
        .cells = ctx->gpuAddress(bufCells_),
        .lampGrid = ctx->gpuAddress(bufLampGrid_),
        .masks = ctx->gpuAddress(bufMasks_),
        .maskGrid = ctx->gpuAddress(bufMaskGrid_),
    };
    bufGrid_ = storage(sizeof(GridBuffers), &addresses, "Buffer: NLG");
    const std::string code = prefix + kCodeGridPush + kCodeTraceGLSL + kCodeGridProbes + kCodeGridTrace;
    const auto program = [ctx](const std::string& source, const char* name, lvk::Holder<lvk::ShaderModuleHandle>& sm) {
      sm = ctx->createShaderModule({source.c_str(), lvk::Stage_Comp, name});
      return ctx->createComputePipeline({.smComp = sm, .debugName = name});
    };
    pipelineSupport_ = program(code + kCodeGridSupportCS, "Shader Module: NLG support (comp)", smSupport_);
    pipelineLight_ = program(code + kCodeGridLightCS, "Shader Module: NLG lighting (comp)", smLight_);
    pipelineFunctions_ = program(code + kCodeGridFunctionsCS, "Shader Module: NLG functions (comp)", smFunctions_);
    pipelineGenerator_ = program(code + kCodeGridGeneratorCS, "Shader Module: NLG generator (comp)", smGenerator_);
    pipelinePack_ = program(code + kCodeGridPackCS, "Shader Module: NLG pack (comp)", smPack_);
    queries_ = ctx->createQueryPool(2 * grid::kTimingSlots, "Query pool: NLG");
    const bool isValid = pipelineSupport_.valid() && pipelineLight_.valid() && pipelineFunctions_.valid() && pipelineGenerator_.valid() &&
                         pipelinePack_.valid() && bufGrid_.valid();
    if (!isValid) {
      return false;
    }
    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
    buf.cmdFillBuffer(bufSh_, 0, sizeof(vec4) * 9 * numProbes_, 0);
    buf.cmdFillBuffer(bufFlags_, 0, sizeof(uint32_t) * numProbes_, grid::kProbeNotBaked);
    ctx->wait(ctx->submit(buf));
    baked_ = loadBake(ctx) ? numProbes_ : 0;
    return true;
  }

  lvk::BufferHandle getLighting() const {
    return bufSh_;
  }
  uint64_t getAddress(lvk::IContext* ctx) const {
    return ctx->gpuAddress(bufGrid_);
  }
  bool isBaked() const {
    return baked_ == numProbes_;
  }
  bool isConverged() const {
    return isBaked() && updates_ >= uint64_t(grid::kWarmupPasses) * numProbes_;
  }
  float getProgress() const {
    return isBaked() ? std::min(float(updates_) / float(uint64_t(grid::kWarmupPasses) * numProbes_), 1.0f)
                     : float(baked_) / float(std::max(numProbes_, 1u));
  }
  uint32_t getNumProbes() const {
    return numProbes_;
  }
  uint32_t getNumBaked() const {
    return baked_;
  }
  uint32_t getBudget() const {
    return budget_;
  }

  void record(lvk::IContext* ctx,
              lvk::ICommandBuffer& buf,
              const SceneRefs& scene,
              uint64_t bakeFrame,
              uint32_t frameIndex,
              const vec3& sunDirection,
              lvk::SubmitHandle waitGraphics) {
    waitGraphics_ = waitGraphics;
    const GridPushConstants base = {.scene = scene};
    const uint32_t slot = frameIndex % grid::kTimingSlots;
    if (timed_[slot]) {
      uint64_t timestamps[2] = {};
      if (ctx->getQueryPoolResults(queries_, 2 * slot, 2, sizeof(timestamps), timestamps, sizeof(timestamps[0]))) {
        const double ms = double(timestamps[1] - timestamps[0]) * ctx->getTimestampPeriodToMs() / double(timed_[slot]);
        if (timedBake_[slot]) {
          msPerBatch_ = glm::mix(msPerBatch_, ms, msPerBatch_ > 0.0 ? 0.3 : 1.0);
        } else {
          msPerProbe_ = std::max(ms, glm::mix(msPerProbe_, ms, 0.05));
          const double fit = 0.75 * grid::kTimeBoxMs / std::max(msPerProbe_, 1e-9);
          budget_ = std::clamp(uint32_t(std::min(fit, 2.0 * budget_)), uint32_t(grid::kBudgetMin), uint32_t(grid::kBudgetMax));
        }
      }
      timed_[slot] = 0;
    }
    buf.cmdResetQueryPool(queries_, 2 * slot, 2);
    buf.cmdWriteTimestamp(queries_, 2 * slot);
    if (!isBaked()) {
      const uint32_t batches = msPerBatch_ > 0.0 ? std::clamp(uint32_t(grid::kBakeTimeBoxMs / msPerBatch_), 1u, 8u) : 1u;
      GridPushConstants bake = base;
      bake.scene.frame = bakeFrame;
      uint32_t done = 0;
      for (; done != batches && !isBaked(); done++) {
        bakeNext(buf, bake);
      }
      timed_[slot] = done;
      timedBake_[slot] = true;
      justBaked_ = isBaked();
    } else {
      cursor_ = cursor_ < numProbes_ ? cursor_ : 0;
      if (!cursor_) {
        const float degrees = glm::degrees(acosf(glm::clamp(glm::dot(sunDirection, passSun_), -1.0f, 1.0f)));
        passBlend_ = glm::clamp(degrees / grid::kSunDegreesPerBlend, grid::kMinBlend, grid::kMaxBlend);
        passSun_ = sunDirection;
      }
      const uint32_t count = std::min(budget_, numProbes_ - cursor_);
      const uint32_t pass = uint32_t(updates_ / std::max(numProbes_, 1u));
      GridPushConstants pc = base;
      pc.frameId = frameIndex;
      pc.first = cursor_;
      pc.count = count;
      pc.mode = 1;
      pc.blend = pass < 2 ? 1.0f : std::max(1.0f / float(pass), passBlend_);
      buf.cmdBindComputePipeline(pipelineLight_);
      buf.cmdPushConstants(pc);
      buf.cmdDispatch({count, 1, 1},
                      {.buffers = {bufSh_, bufFlags_, bufShares_, bufNetworks_, bufMasks_},
                       .waitGraphics = {&waitGraphics_, waitGraphics_.empty() ? 0u : 1u}});
      cursor_ = (cursor_ + count) % numProbes_;
      updates_ += count;
      timed_[slot] = count;
      timedBake_[slot] = false;
    }
    buf.cmdWriteTimestamp(queries_, 2 * slot + 1);
  }

  void finishFrame(lvk::IContext* ctx, lvk::SubmitHandle handle) {
    if (!justBaked_) {
      return;
    }
    justBaked_ = false;
    ctx->wait(handle);
    saveBake(ctx);
  }

 private:
  void buildLampGrid(const std::vector<Lamp>& lamps, const vec3& regionMin, const vec3& regionMax) {
    const vec3 lo = regionMin - vec3(grid::kLampGridMargin);
    const vec3 extent = regionMax - regionMin + vec3(2.0f * grid::kLampGridMargin);
    const glm::uvec3 dims = glm::max(glm::uvec3(glm::ceil(extent / grid::kLampGridCell)), glm::uvec3(1u));
    const uint32_t numCells = dims.x * dims.y * dims.z;
    std::vector<std::vector<uint32_t>> lists(numCells);
    for (uint32_t k = 0; k != lamps.size(); k++) {
      const Lamp& lamp = lamps[k];
      const glm::ivec3 c0 = glm::max(glm::ivec3(glm::floor((lamp.position - lamp.range - lo) / grid::kLampGridCell)), glm::ivec3(0));
      const glm::ivec3 c1 = glm::min(glm::ivec3(glm::floor((lamp.position + lamp.range - lo) / grid::kLampGridCell)), glm::ivec3(dims) - 1);
      for (int z = c0.z; z <= c1.z; z++) {
        for (int y = c0.y; y <= c1.y; y++) {
          for (int x = c0.x; x <= c1.x; x++) {
            const vec3 cellLo = lo + vec3(x, y, z) * grid::kLampGridCell;
            const vec3 nearest = glm::clamp(lamp.position, cellLo, cellLo + vec3(grid::kLampGridCell));
            if (glm::distance(nearest, lamp.position) <= lamp.range) {
              lists[(uint32_t(z) * dims.y + uint32_t(y)) * dims.x + uint32_t(x)].push_back(k);
            }
          }
        }
      }
    }
    lampGrid_ = {glm::floatBitsToUint(lo.x),
                 glm::floatBitsToUint(lo.y),
                 glm::floatBitsToUint(lo.z),
                 glm::floatBitsToUint(grid::kLampGridCell),
                 dims.x,
                 dims.y,
                 dims.z,
                 0u};
    size_t numEntries = 0;
    size_t maxEntries = 0;
    for (const std::vector<uint32_t>& list : lists) {
      lampGrid_.push_back(uint32_t(numEntries));
      numEntries += list.size();
      maxEntries = std::max(maxEntries, list.size());
    }
    lampGrid_.push_back(uint32_t(numEntries));
    for (const std::vector<uint32_t>& list : lists) {
      lampGrid_.insert(lampGrid_.end(), list.begin(), list.end());
    }
    LLOGL("Neural Light Grid: %zu lamps in %u cells, %.1f per cell on average, at most %zu\n",
          lamps.size(),
          numCells,
          double(numEntries) / double(numCells),
          maxEntries);
  }

  void buildMaskGrid() {
    const uint32_t n = grid::kMaskGrid;
    maskGrid_.assign((n * n * n + 1) / 2, 0u);
    const uint32_t numThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> threads;
    for (uint32_t w = 0; w != numThreads; w++) {
      threads.emplace_back([this, w, numThreads, n]() {
        for (uint32_t z = w; z < n; z += numThreads) {
          for (uint32_t y = 0; y != n; y++) {
            for (uint32_t x = 0; x != n; x++) {
              const vec3 p = vec3(float(x), float(y), float(z)) / float(n - 1) * 2.0f - 1.0f;
              float best = 1e30f;
              uint32_t bestAt = 0;
              for (uint32_t i = 0; i != grid::kSupportPoints; i++) {
                const vec3 d = vec3(points_[i]) - p;
                const float dist = glm::dot(d, d);
                if (dist < best) {
                  best = dist;
                  bestAt = i;
                }
              }
              const uint32_t node = (z * n + y) * n + x;
              maskGrid_[node / 2] |= bestAt << ((node & 1) * 16);
            }
          }
        }
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
  }

  void buildSupportGraph() {
    neighbours_.assign(size_t(grid::kSupportPoints) * grid::kSupportNeighbours, 0u);
    const uint32_t numThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> threads;
    for (uint32_t w = 0; w != numThreads; w++) {
      threads.emplace_back([this, w, numThreads]() {
        std::vector<std::pair<float, uint32_t>> nearest(grid::kSupportPoints);
        for (uint32_t i = w; i < grid::kSupportPoints; i += numThreads) {
          const vec3 pi = vec3(points_[i]);
          for (uint32_t j = 0; j != grid::kSupportPoints; j++) {
            const vec3 d = vec3(points_[j]) - pi;
            nearest[j] = {i == j ? 1e30f : glm::dot(d, d), j};
          }
          std::partial_sort(nearest.begin(), nearest.begin() + grid::kSupportNeighbours, nearest.end());
          for (uint32_t k = 0; k != grid::kSupportNeighbours; k++) {
            neighbours_[size_t(i) * grid::kSupportNeighbours + k] = nearest[k].second;
          }
        }
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    LRandom rng;
    std::vector<vec3> centres(grid::kBakePoints);
    for (vec3& centre : centres) {
      centre = vec3(points_[uint32_t(rng.random() * float(grid::kSupportPoints)) % grid::kSupportPoints]);
    }
    std::vector<uint32_t> owner(grid::kSupportPoints, 0u);
    for (uint32_t iteration = 0; iteration != 32; iteration++) {
      for (uint32_t i = 0; i != grid::kSupportPoints; i++) {
        float best = 1e30f;
        for (uint32_t c = 0; c != grid::kBakePoints; c++) {
          const vec3 d = vec3(points_[i]) - centres[c];
          const float dist = glm::dot(d, d);
          if (dist < best) {
            best = dist;
            owner[i] = c;
          }
        }
      }
      std::vector<vec3> sums(grid::kBakePoints, vec3(0.0f));
      std::vector<uint32_t> counts(grid::kBakePoints, 0u);
      for (uint32_t i = 0; i != grid::kSupportPoints; i++) {
        sums[owner[i]] += vec3(points_[i]);
        counts[owner[i]]++;
      }
      for (uint32_t c = 0; c != grid::kBakePoints; c++) {
        if (counts[c]) {
          centres[c] = sums[c] / float(counts[c]);
        }
      }
    }
    bakePoints_.assign(grid::kBakePoints, 0u);
    std::vector<uint8_t> taken(grid::kSupportPoints, 0);
    for (uint32_t c = 0; c != grid::kBakePoints; c++) {
      float best = 1e30f;
      for (uint32_t i = 0; i != grid::kSupportPoints; i++) {
        if (taken[i]) {
          continue;
        }
        const vec3 d = vec3(points_[i]) - centres[c];
        const float dist = glm::dot(d, d);
        if (dist < best) {
          best = dist;
          bakePoints_[c] = i;
        }
      }
      taken[bakePoints_[c]] = 1;
    }
  }

  void dispatch(lvk::ICommandBuffer& buf,
                lvk::ComputePipelineHandle pipeline,
                const GridPushConstants& base,
                uint32_t first,
                uint32_t count,
                uint32_t mode,
                const lvk::Dimensions& groups) {
    GridPushConstants pc = base;
    pc.first = first;
    pc.count = count;
    pc.mode = mode;
    buf.cmdBindComputePipeline(pipeline);
    buf.cmdPushConstants(pc);
    buf.cmdDispatch(groups,
                    {.buffers = {bufSupport_,
                                 bufBakeLight_,
                                 bufPhiA_,
                                 bufPhiB_,
                                 bufScratch_,
                                 bufLabels_,
                                 bufShares_,
                                 bufFlags_,
                                 bufCoefficients_,
                                 bufNetworks_,
                                 bufSh_,
                                 bufMasks_},
                     .waitGraphics = {&waitGraphics_, waitGraphics_.empty() ? 0u : 1u}});
  }

  void bakeNext(lvk::ICommandBuffer& buf, const GridPushConstants& base) {
    const uint32_t first = baked_;
    const bool isComplex = first < numComplex_;
    const uint32_t count = std::min<uint32_t>(grid::kBakeBatch, (isComplex ? numComplex_ : numProbes_) - first);
    const lvk::Dimensions perProbe = {count, 1, 1};
    const lvk::Dimensions generatorGroups = {(count + grid::kGeneratorProbes - 1) / grid::kGeneratorProbes, 1, 1};
    if (isComplex) {
      dispatch(buf, pipelineSupport_, base, first, count, 0, {grid::kSupportPoints / 64, count, 1});
    }
    dispatch(buf, pipelineLight_, base, first, count, 0, perProbe);
    if (isComplex) {
      dispatch(buf, pipelineFunctions_, base, first, count, 0, perProbe);
      dispatch(buf, pipelineGenerator_, base, first, count, 0, generatorGroups);
    } else {
      if (first == numComplex_) {
        dispatch(buf, pipelineFunctions_, base, numProbes_, 1, 2, {1, 1, 1});
        dispatch(buf, pipelineGenerator_, base, numProbes_, 1, 0, {1, 1, 1});
      }
      dispatch(buf, pipelineFunctions_, base, first, count, 1, perProbe);
    }
    dispatch(buf, pipelinePack_, base, first, count, 0, {(count * grid::kNetworkVec4s + 63) / 64, 1, 1});
    baked_ += count;
  }

  void saveBake(lvk::IContext* ctx) {
    const uint32_t networkWords = 4 * grid::kNetworkVec4s * numProbes_;
    const uint32_t shareWords = (grid::kBakePoints / 2) * numProbes_;
    const uint32_t maskWords = grid::kMaskWords * numProbes_;
    std::vector<uint32_t> flags(numProbes_);
    std::vector<uint32_t> networks(networkWords);
    std::vector<uint32_t> shares(shareWords);
    std::vector<uint32_t> masks(maskWords);
    lvk::Holder<lvk::BufferHandle> readback = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = sizeof(uint32_t) * std::max(std::max(networkWords, shareWords), maskWords),
        .debugName = "Buffer: NLG bake readback",
    });
    const auto readBack = [&](lvk::BufferHandle src, std::vector<uint32_t>& dst) {
      lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
      buf.cmdCopyBuffer(src, readback, 0, 0, sizeof(uint32_t) * dst.size());
      ctx->wait(ctx->submit(buf));
      ctx->download(readback, dst.data(), sizeof(uint32_t) * dst.size(), 0);
    };
    readBack(bufFlags_, flags);
    readBack(bufNetworks_, networks);
    readBack(bufShares_, shares);
    readBack(bufMasks_, masks);
    uint32_t inside = 0;
    uint32_t unlit = 0;
    for (const uint32_t f : flags) {
      inside += (f & grid::kProbeInside) ? 1 : 0;
      unlit += (f & grid::kProbeHasLighting) ? 0 : 1;
    }
    LLOGL("Neural Light Grid: %u probes baked, %u inside geometry, %u without lighting\n", numProbes_, inside, unlit);
    FILE* file = fopen(bakePath_.c_str(), "wb");
    if (!file) {
      LLOGW("Cannot write `%s`\n", bakePath_.c_str());
      return;
    }
    const GridBakeHeader header = {
        .magic = grid::kBakeFileMagic,
        .version = grid::kBakeFileVersion,
        .key = key_,
        .numProbes = numProbes_,
        .networkWords = networkWords,
        .shareWords = shareWords,
        .reserved = 0,
    };
    const bool isWritten = fwrite(&header, sizeof(header), 1, file) == 1 &&
                           fwrite(flags.data(), sizeof(uint32_t) * numProbes_, 1, file) == 1 &&
                           fwrite(networks.data(), sizeof(uint32_t) * networkWords, 1, file) == 1 &&
                           fwrite(shares.data(), sizeof(uint32_t) * shareWords, 1, file) == 1 &&
                           fwrite(masks.data(), sizeof(uint32_t) * maskWords, 1, file) == 1;
    fclose(file);
    if (!isWritten) {
      LLOGW("Cannot write `%s`\n", bakePath_.c_str());
      remove(bakePath_.c_str());
    }
  }

  bool loadBake(lvk::IContext* ctx) {
    FILE* file = fopen(bakePath_.c_str(), "rb");
    if (!file) {
      return false;
    }
    const uint32_t networkWords = 4 * grid::kNetworkVec4s * numProbes_;
    const uint32_t shareWords = (grid::kBakePoints / 2) * numProbes_;
    const uint32_t maskWords = grid::kMaskWords * numProbes_;
    GridBakeHeader header = {};
    std::vector<uint32_t> flags(numProbes_);
    std::vector<uint32_t> networks(networkWords);
    std::vector<uint32_t> shares(shareWords);
    std::vector<uint32_t> masks(maskWords);
    const bool isValid = fread(&header, sizeof(header), 1, file) == 1 && header.magic == grid::kBakeFileMagic &&
                         header.version == grid::kBakeFileVersion && header.key == key_ && header.numProbes == numProbes_ &&
                         header.networkWords == networkWords && header.shareWords == shareWords &&
                         fread(flags.data(), sizeof(uint32_t) * numProbes_, 1, file) == 1 &&
                         fread(networks.data(), sizeof(uint32_t) * networkWords, 1, file) == 1 &&
                         fread(shares.data(), sizeof(uint32_t) * shareWords, 1, file) == 1 &&
                         fread(masks.data(), sizeof(uint32_t) * maskWords, 1, file) == 1;
    fclose(file);
    if (!isValid) {
      LLOGW("`%s` is from another lattice or generator: baking again\n", bakePath_.c_str());
      return false;
    }
    ctx->upload(bufFlags_, flags.data(), sizeof(uint32_t) * numProbes_, 0);
    ctx->upload(bufNetworks_, networks.data(), sizeof(uint32_t) * networkWords, 0);
    ctx->upload(bufShares_, shares.data(), sizeof(uint32_t) * shareWords, 0);
    ctx->upload(bufMasks_, masks.data(), sizeof(uint32_t) * maskWords, 0);
    LLOGL("Neural Light Grid: loaded the baked probes from `%s`\n", bakePath_.c_str());
    return true;
  }

  std::vector<vec4> points_;
  std::vector<uint32_t> neighbours_;
  std::vector<uint32_t> bakePoints_;
  std::vector<float> mean_;
  std::vector<uint32_t> basis_;
  std::vector<float> weights_;
  std::vector<Level> levels_;
  std::vector<uint32_t> slots_;
  std::vector<uint32_t> cells_;
  std::vector<uint32_t> lampGrid_;
  std::vector<uint32_t> maskGrid_;
  std::vector<uint32_t> bakeOrder_;
  uint32_t numProbes_ = 0;
  lvk::SubmitHandle waitGraphics_;
  uint32_t numComplex_ = 0;
  uint64_t key_ = 0;
  GiMode giMode_ = GiMode_Neural;
  std::string bakePath_;
  uint32_t baked_ = 0;
  bool justBaked_ = false;
  uint32_t cursor_ = 0;
  vec3 passSun_ = vec3(0.0f);
  float passBlend_ = grid::kMaxBlend;
  uint64_t updates_ = 0;
  uint32_t budget_ = grid::kBudgetMin;
  double msPerProbe_ = 0.0;
  double msPerBatch_ = 0.0;
  uint32_t timed_[grid::kTimingSlots] = {};
  bool timedBake_[grid::kTimingSlots] = {};
  lvk::Holder<lvk::QueryPoolHandle> queries_;
  lvk::Holder<lvk::BufferHandle> bufPoints_;
  lvk::Holder<lvk::BufferHandle> bufNeighbours_;
  lvk::Holder<lvk::BufferHandle> bufBakePoints_;
  lvk::Holder<lvk::BufferHandle> bufSupport_;
  lvk::Holder<lvk::BufferHandle> bufPhiA_;
  lvk::Holder<lvk::BufferHandle> bufPhiB_;
  lvk::Holder<lvk::BufferHandle> bufScratch_;
  lvk::Holder<lvk::BufferHandle> bufLabels_;
  lvk::Holder<lvk::BufferHandle> bufBakeLight_;
  lvk::Holder<lvk::BufferHandle> bufShares_;
  lvk::Holder<lvk::BufferHandle> bufCoefficients_;
  lvk::Holder<lvk::BufferHandle> bufSh_;
  lvk::Holder<lvk::BufferHandle> bufFlags_;
  lvk::Holder<lvk::BufferHandle> bufPcaMean_;
  lvk::Holder<lvk::BufferHandle> bufPcaBasis_;
  lvk::Holder<lvk::BufferHandle> bufWeights_;
  lvk::Holder<lvk::BufferHandle> bufNetworks_;
  lvk::Holder<lvk::BufferHandle> bufBakeOrder_;
  lvk::Holder<lvk::BufferHandle> bufSlots_;
  lvk::Holder<lvk::BufferHandle> bufCells_;
  lvk::Holder<lvk::BufferHandle> bufLampGrid_;
  lvk::Holder<lvk::BufferHandle> bufMasks_;
  lvk::Holder<lvk::BufferHandle> bufMaskGrid_;
  lvk::Holder<lvk::BufferHandle> bufGrid_;
  lvk::Holder<lvk::ShaderModuleHandle> smSupport_;
  lvk::Holder<lvk::ShaderModuleHandle> smLight_;
  lvk::Holder<lvk::ShaderModuleHandle> smFunctions_;
  lvk::Holder<lvk::ShaderModuleHandle> smGenerator_;
  lvk::Holder<lvk::ShaderModuleHandle> smPack_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineSupport_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineLight_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineFunctions_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineGenerator_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelinePack_;
};

} // namespace dawn
