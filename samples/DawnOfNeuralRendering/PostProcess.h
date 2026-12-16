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

namespace dawn {

struct VolumetricPushConstants {
  SceneRefs scene;
  vec4 interiorMin = vec4(0.0f);
  vec4 interiorMax = vec4(0.0f);
  uint32_t texDepth = 0;
  uint32_t texOut = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t fullWidth = 0;
  uint32_t fullHeight = 0;
};
static_assert(offsetof(VolumetricPushConstants, interiorMin) == 64 && offsetof(VolumetricPushConstants, texDepth) == 96);

struct CompositePushConstants {
  uint32_t texHDR = 0;
  uint32_t texVolume = 0;
  uint32_t texOut = 0;
  uint32_t sampler0 = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  float hdrScale = 1.0f;
};

struct TemporalPushConstants {
  mat4 reprojection = mat4(1.0f);
  uint64_t exposure = 0;
  uint32_t texCurrent = 0;
  uint32_t texHistory = 0;
  uint32_t texDepth = 0;
  uint32_t texMotion = 0;
  uint32_t texOut = 0;
  uint32_t sampler0 = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  float blend = 0.1f;
  uint32_t isHistoryValid = 0;
};
static_assert(offsetof(TemporalPushConstants, exposure) == 64 && sizeof(TemporalPushConstants) == 112);

struct MeterPushConstants {
  uint64_t exposure = 0;
  uint32_t texHDR = 0;
  uint32_t texDepth = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  float deltaSeconds = 0.0f;
  float hdrScale = 1.0f;
  uint32_t texDiffuse = 0;
  uint32_t texEmission = 0;
  uint32_t texSpecular = 0;
  uint32_t padding = 0;
};
static_assert(sizeof(MeterPushConstants) == 48);

struct BloomPushConstants {
  uint32_t texSource = 0;
  uint32_t texAdd = 0;
  uint32_t texOut = 0;
  uint32_t sampler0 = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t isFirst = 0;
  uint32_t isUpsample = 0;
};

struct PresentPushConstants {
  uint64_t exposure = 0;
  uint32_t texHDR = 0;
  float compensation = 1.0f;
  uint32_t texBloom = 0;
  uint32_t sampler0 = 0;
  float bloom = 0.0f;
  float rotationCos = 1.0f;
  float rotationSin = 0.0f;
};
static_assert(offsetof(PresentPushConstants, rotationSin) == 32);

const char* kCodeVolumetricPush = R"(
DISPATCH_GROUP_SIZE

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  vec4 interiorMin;
  vec4 interiorMax;
  uint texDepth;
  uint texOut;
  uint width;
  uint height;
  uint fullWidth;
  uint fullHeight;
} pc;
)";

const char* kCodeVolumetricBody = R"(

const uint kSteps = 24u;
const float kMaxDistance = 120.0;
const float kHaze = 0.0025;
const float kHazeHeight = 14.0;
const float kHazeGround = 0.2;
const float kInteriorHaze = 0.2;
const float kForward = 0.82;
const float kForwardShare = 0.7;

float phaseHG(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * kPi * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

float density(vec3 p) {
  bool isInside = all(greaterThan(p, pc.interiorMin.xyz)) && all(lessThan(p, pc.interiorMax.xyz));
  return kHaze * exp(-max(p.y - kHazeGround, 0.0) / kHazeHeight) * (isInside ? kInteriorHaze : 1.0);
}

void main() {
  uvec2 px = DISPATCH_ID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  uvec2 full = min(px * 2u + 1u, uvec2(pc.fullWidth, pc.fullHeight) - 1u);
  float depth = texelFetch(kTextures2D[pc.texDepth], ivec2(full), 0).r;
  vec2 uv = (vec2(full) + 0.5) / vec2(pc.fullWidth, pc.fullHeight);
  vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  vec4 h = pc.frame.viewProjInverse * vec4(ndc, min(depth, 0.999999), 1.0);
  vec3 end = h.xyz / h.w;
  vec3 camera = pc.frame.camera.xyz;
  vec3 dir = depth >= 1.0 ? getSkyRay(pc.frame, ndc) : normalize(end - camera);
  float dist = depth >= 1.0 ? kMaxDistance : min(length(end - camera), kMaxDistance);
  vec3 l = pc.frame.sunDirection.xyz;
  bool hasSun = pc.frame.sunIlluminance.g > 0.0 && l.y > 0.0;
  float c = dot(dir, l);
  float phase = kForwardShare * phaseHG(c, kForward) + (1.0 - kForwardShare) / (4.0 * kPi);
  vec3 ambient = skyIrradiance(pc.frame, vec3(0.0, 1.0, 0.0)) / (2.0 * kPi);
  float ds = dist / float(kSteps);
  float jitter = pixelHash(px, pc.frame.frameIndex);
  vec3 inscatter = vec3(0.0);
  float transmittance = 1.0;
  for (uint i = 0u; i != kSteps; i++) {
    vec3 p = camera + dir * ((float(i) + jitter) * ds);
    float sigma = density(p);
    float sunVisible = hasSun ? traceVisibility(p, l, 400.0) : 0.0;
    vec4 grid = nlgRadiance(p);
    vec3 local = grid.w > 1e-3 ? grid.rgb / grid.w : ambient;
    vec3 radiance = pc.frame.sunIlluminance.rgb * sunVisible * phase + local;
    float stepT = exp(-sigma * ds);
    inscatter += transmittance * radiance * (1.0 - stepT);
    transmittance *= stepT;
  }
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(inscatter, transmittance));
}
)";

const char* kCodeCompositeCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform PushConstants {
  uint texHDR;
  uint texVolume;
  uint texOut;
  uint sampler0;
  uint width;
  uint height;
  float hdrScale;
} pc;

void main() {
  uvec2 px = gl_GlobalInvocationID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec4 v = textureBindless2DLod(pc.texVolume, pc.sampler0, uv, 0.0);
  vec3 c = texelFetch(kTextures2D[pc.texHDR], ivec2(px), 0).rgb;
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(c * v.a + v.rgb * pc.hdrScale, 1.0));
}
)";

const char* kCodeTemporalCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(std430, buffer_reference) readonly buffer Exposure {
  float exposure;
};

layout(push_constant) uniform PushConstants {
  mat4 reprojection;
  Exposure exposure;
  uint texCurrent;
  uint texHistory;
  uint texDepth;
  uint texMotion;
  uint texOut;
  uint sampler0;
  uint width;
  uint height;
  float blend;
  uint isHistoryValid;
} pc;

const float kMaxCompressed = 0.999;

vec3 toYCoCg(vec3 c) {
  return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)), dot(c, vec3(-0.25, 0.5, -0.25)));
}

vec3 fromYCoCg(vec3 c) {
  return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

vec3 compress(vec3 c) {
  return c / (1.0 + luminance(c));
}

vec3 uncompress(vec3 c) {
  return c / max(1.0 - luminance(c), 1e-4);
}

vec3 fetchCurrent(ivec2 p) {
  p = clamp(p, ivec2(0), ivec2(pc.width, pc.height) - 1);
  return compress(texelFetch(kTextures2D[pc.texCurrent], p, 0).rgb);
}

vec3 sampleHistory(vec2 uv) {
  return compress(textureBindless2DLod(pc.texHistory, pc.sampler0, uv, 0.0).rgb);
}

vec3 sampleHistoryCatmullRom(vec2 uv) {
  vec2 size = vec2(pc.width, pc.height);
  vec2 position = uv * size;
  vec2 center = floor(position - 0.5) + 0.5;
  vec2 f = position - center;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 tc0 = (center - 1.0) / size;
  vec2 tc3 = (center + 2.0) / size;
  vec2 tc12 = (center + w2 / w12) / size;
  vec3 c = sampleHistory(vec2(tc12.x, tc0.y)) * (w12.x * w0.y) + sampleHistory(vec2(tc0.x, tc12.y)) * (w0.x * w12.y) +
           sampleHistory(tc12) * (w12.x * w12.y) + sampleHistory(vec2(tc3.x, tc12.y)) * (w3.x * w12.y) +
           sampleHistory(vec2(tc12.x, tc3.y)) * (w12.x * w3.y);
  float w = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(c / w, vec3(0.0));
}

void main() {
  ivec2 px = ivec2(gl_GlobalInvocationID.xy);
  if (px.x >= int(pc.width) || px.y >= int(pc.height)) {
    return;
  }
  vec3 current = fetchCurrent(px);
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 cmin = vec3(1e9);
  vec3 cmax = vec3(-1e9);
  float nearest = 1.0;
  ivec2 nearestPx = px;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec3 c = toYCoCg(fetchCurrent(px + ivec2(x, y)));
      m1 += c;
      m2 += c * c;
      cmin = min(cmin, c);
      cmax = max(cmax, c);
      ivec2 q = clamp(px + ivec2(x, y), ivec2(0), ivec2(pc.width, pc.height) - 1);
      float d = texelFetch(kTextures2D[pc.texDepth], q, 0).r;
      if (d < nearest) {
        nearest = d;
        nearestPx = q;
      }
    }
  }
  vec3 mean = m1 / 9.0;
  vec3 sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3(0.0)));
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec2 nearestUv = (vec2(nearestPx) + 0.5) / vec2(pc.width, pc.height);
  vec4 clip = pc.reprojection * vec4(nearestUv.x * 2.0 - 1.0, 1.0 - nearestUv.y * 2.0, nearest, 1.0);
  vec2 motion = texelFetch(kTextures2D[pc.texMotion], nearestPx, 0).rg;
  vec2 previous = motion != vec2(0.0) ? uv - motion : vec2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5) + (uv - nearestUv);
  bool isInside = all(greaterThanEqual(previous, vec2(0.0))) && all(lessThanEqual(previous, vec2(1.0)));
  vec3 result = current;
  if (pc.isHistoryValid != 0u && isInside) {
    vec3 history = toYCoCg(sampleHistoryCatmullRom(previous));
    vec3 clipped = clamp(history, max(mean - 1.25 * sigma, cmin), min(mean + 1.25 * sigma, cmax));
    result = mix(fromYCoCg(clipped), current, pc.blend);
  }
  result = max(result, vec3(0.0));
  float luma = luminance(result);
  result *= luma > kMaxCompressed ? kMaxCompressed / luma : 1.0;
  imageStore(kTextures2DInOut[pc.texOut], px, vec4(uncompress(result), 1.0));
}
)";

const char* kCodeBloomCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform PushConstants {
  uint texSource;
  uint texAdd;
  uint texOut;
  uint sampler0;
  uint width;
  uint height;
  uint isFirst;
  uint isUpsample;
} pc;

vec3 tap(vec2 uv) {
  return textureBindless2DLod(pc.texSource, pc.sampler0, uv, 0.0).rgb;
}

float karis(vec3 c) {
  return 1.0 / (1.0 + luminance(c));
}

void main() {
  uvec2 px = gl_GlobalInvocationID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec2 t = 1.0 / vec2(textureSize(kTextures2D[pc.texSource], 0));
  vec3 c;
  if (pc.isUpsample != 0u) {
    c = tap(uv) * 4.0;
    c += (tap(uv + vec2(t.x, 0.0)) + tap(uv - vec2(t.x, 0.0)) + tap(uv + vec2(0.0, t.y)) + tap(uv - vec2(0.0, t.y))) * 2.0;
    c += tap(uv + t) + tap(uv - t) + tap(uv + vec2(t.x, -t.y)) + tap(uv + vec2(-t.x, t.y));
    c = c / 16.0 + texelFetch(kTextures2D[pc.texAdd], ivec2(px), 0).rgb;
  } else {
    vec3 a = tap(uv + vec2(-1.0, -1.0) * t);
    vec3 b = tap(uv + vec2(1.0, -1.0) * t);
    vec3 d = tap(uv + vec2(-1.0, 1.0) * t);
    vec3 e = tap(uv + vec2(1.0, 1.0) * t);
    vec3 m = tap(uv);
    vec3 n = tap(uv + vec2(0.0, -2.0) * t);
    vec3 s = tap(uv + vec2(0.0, 2.0) * t);
    vec3 w = tap(uv + vec2(-2.0, 0.0) * t);
    vec3 o = tap(uv + vec2(2.0, 0.0) * t);
    vec3 g0 = (a + b + d + e) * 0.25;
    vec3 g1 = (tap(uv + vec2(-2.0, -2.0) * t) + n + w + m) * 0.25;
    vec3 g2 = (n + tap(uv + vec2(2.0, -2.0) * t) + m + o) * 0.25;
    vec3 g3 = (w + m + tap(uv + vec2(-2.0, 2.0) * t) + s) * 0.25;
    vec3 g4 = (m + o + s + tap(uv + vec2(2.0, 2.0) * t)) * 0.25;
    if (pc.isFirst != 0u) {
      float k0 = karis(g0) * 0.5;
      float k1 = karis(g1) * 0.125;
      float k2 = karis(g2) * 0.125;
      float k3 = karis(g3) * 0.125;
      float k4 = karis(g4) * 0.125;
      c = (g0 * k0 + g1 * k1 + g2 * k2 + g3 * k3 + g4 * k4) / (k0 + k1 + k2 + k3 + k4);
    } else {
      c = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
    }
  }
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(c, 1.0));
}
)";

const char* kCodeMeterCS = R"(
layout (local_size_x = 1024) in;

layout(std430, buffer_reference) buffer Exposure {
  float exposure;
  float target;
  float logAverage;
  float highlight;
  vec3 white;
};

layout(push_constant) uniform PushConstants {
  Exposure exposure;
  uint texHDR;
  uint texDepth;
  uint width;
  uint height;
  float deltaSeconds;
  float hdrScale;
  uint texDiffuse;
  uint texEmission;
  uint texSpecular;
} pc;

const float kMinAlbedo = 0.04;
const float kMeterTarget = 0.10417;
const float kHighlight = 0.8;
const float kHighlightPercentile = 0.99;
const float kHighlightRange = 0.353553;
const float kHighlightWeight = 0.5;
const float kDayLuminance = 2000.0;
const float kNightSlope = 0.2;
const float kNightMinEV = -1.0;
const uint kZones = 64u;
const uint kZoneSamples = 4u;
const uint kBins = 256u;
const float kBinStops = 40.0;
const float kMinStop = -24.0;
const float kAdaptRate = 1.5;

shared float sLog[1024];
shared vec3 sWhite[1024];
shared uint sHistogram[kBins];
shared uint sSceneZones;

void main() {
  uint t = gl_LocalInvocationID.x;
  if (t < kBins) {
    sHistogram[t] = 0u;
  }
  if (t == 0u) {
    sSceneZones = 0u;
  }
  barrier();
  float current = pc.exposure.exposure;
  float sum = 0.0;
  vec3 white = vec3(0.0);
  for (uint z = t; z < kZones * kZones; z += 1024u) {
    uvec2 zone = uvec2(z % kZones, z / kZones);
    vec3 c = vec3(0.0);
    vec3 scene = vec3(0.0);
    vec3 light = vec3(0.0);
    uint numScene = 0u;
    for (uint j = 0u; j != kZoneSamples * kZoneSamples; j++) {
      uvec2 cell = zone * kZoneSamples + uvec2(j % kZoneSamples, j / kZoneSamples);
      uvec2 p = (cell * 2u + 1u) * uvec2(pc.width, pc.height) / (kZones * kZoneSamples * 2u);
      vec3 hdr = texelFetch(kTextures2D[pc.texHDR], ivec2(p), 0).rgb / pc.hdrScale;
      c += hdr;
      ivec2 q = ivec2(vec2(p) * vec2(textureSize(kTextures2D[pc.texDepth], 0)) / vec2(pc.width, pc.height));
      bool isLayered = isShading(texelFetch(kTextures2D[pc.texSpecular], q, 0).a, kShadingLayered);
      bool isEmitter = !isLayered && dot(texelFetch(kTextures2D[pc.texEmission], q, 0).rgb, vec3(1.0)) > 0.0;
      bool isScene = texelFetch(kTextures2D[pc.texDepth], q, 0).r < 1.0 && !isEmitter;
      scene += isScene ? hdr : vec3(0.0);
      light += isScene ? hdr / max(texelFetch(kTextures2D[pc.texDiffuse], q, 0).rgb, vec3(kMinAlbedo)) : vec3(0.0);
      numScene += isScene ? 1u : 0u;
    }
    float y = max(luminance(c / float(kZoneSamples * kZoneSamples)), 1e-6);
    float metered = current > 0.0 ? min(y * current, 1.0) / current : y;
    sum += log(metered);
    if (numScene != 0u) {
      float ys = max(luminance(scene / float(numScene)), 1e-6);
      uint bin = uint(clamp((log2(ys) - kMinStop) / kBinStops * float(kBins), 0.0, float(kBins - 1u)));
      atomicAdd(sHistogram[bin], 1u);
      atomicAdd(sSceneZones, 1u);
      white += log(max(light / float(numScene), vec3(1e-6)));
    }
  }
  sLog[t] = sum;
  sWhite[t] = white;
  barrier();
  for (uint s = 512u; s > 0u; s >>= 1u) {
    if (t < s) {
      sLog[t] += sLog[t + s];
      sWhite[t] += sWhite[t + s];
    }
    barrier();
  }
  if (t == 0u) {
    float logAverage = exp(sLog[0] / float(kZones * kZones));
    float wanted = kHighlightPercentile * float(sSceneZones);
    uint count = 0u;
    uint bin = 0u;
    for (; bin != kBins - 1u && float(count + sHistogram[bin]) < wanted; bin++) {
      count += sHistogram[bin];
    }
    float within = sHistogram[bin] != 0u ? clamp((wanted - float(count)) / float(sHistogram[bin]), 0.0, 1.0) : 0.5;
    float l98 = exp2((float(bin) + within) / float(kBins) * kBinStops + kMinStop);
    float nightBias = exp2(clamp(kNightSlope * log2(logAverage / kDayLuminance), kNightMinEV, 0.0));
    float target = kMeterTarget * nightBias / logAverage;
    float protect = sSceneZones != 0u ? pow(min(kHighlight / (l98 * target), 1.0), kHighlightWeight) : 1.0;
    target *= max(protect, kHighlightRange);
    target = clamp(target, 6.6e-5, 36.2);
    float next = pc.exposure.target > 0.0 ? exp(mix(log(current), log(target), 1.0 - exp(-kAdaptRate * pc.deltaSeconds))) : target;
    vec3 measured = sSceneZones != 0u ? exp(sWhite[0] / float(sSceneZones)) : vec3(1.0);
    vec3 chroma = measured / max(luminance(measured), 1e-6);
    float blend = pc.exposure.target > 0.0 ? 1.0 - exp(-kAdaptRate * pc.deltaSeconds) : 1.0;
    pc.exposure.white = sSceneZones != 0u ? mix(pc.exposure.white, chroma, blend) : pc.exposure.white;
    pc.exposure.exposure = next;
    pc.exposure.target = target;
    pc.exposure.logAverage = logAverage;
    pc.exposure.highlight = l98;
  }
}
)";

const char* kCodeFilmTone = R"(
const float kShoulderStart = 0.5;
const float kHighlightWhite = 4.0;
const float kFilmContrast = 1.2;
const float kFilmPivot = 0.10417;

float filmCurve(float x) {
  float v = kFilmPivot * pow(max(x, 0.0) / kFilmPivot, kFilmContrast);
  if (v <= kShoulderStart) {
    return v;
  }
  float u = min((v - kShoulderStart) / (kHighlightWhite - kShoulderStart), 1.0);
  float k = 1.0 / (2.0 * kHighlightWhite - 2.0);
  return kShoulderStart + (1.0 - kShoulderStart) * u * (1.0 + k) / (u + k);
}

vec3 filmTone(vec3 c) {
  float peak = max(max(c.r, c.g), c.b);
  if (peak <= 1e-6) {
    return vec3(0.0);
  }
  float toned = filmCurve(peak);
  float over = max(peak - 1.0, 0.0);
  return mix(max(c, vec3(0.0)) * (toned / peak), vec3(toned), over / (over + kHighlightWhite));
}
)";

const char* kCodePresentPush = R"(
layout(std430, buffer_reference) readonly buffer Exposure {
  float exposure;
  float target;
  float logAverage;
  float highlight;
  vec3 white;
};

layout(push_constant) uniform PushConstants {
  Exposure exposure;
  uint texHDR;
  float compensation;
  uint texBloom;
  uint sampler0;
  float bloom;
  float rotationCos;
  float rotationSin;
} pc;
)";

const char* kCodePresentFS = R"(
layout (location=0) in vec2 uv;
layout (location=0) out vec4 out_FragColor;

const uint kBloomLevels = 6u;
const float kWhiteBalance = 0.8;

void main() {
  vec3 c = texelFetch(kTextures2D[pc.texHDR], ivec2(uv * vec2(textureSize(kTextures2D[pc.texHDR], 0))), 0).rgb;
  vec2 screenUv = uv;
  c = mix(c, textureBindless2D(pc.texBloom, pc.sampler0, screenUv).rgb / float(kBloomLevels), pc.bloom);
  vec3 white = max(pc.exposure.white, vec3(1e-3));
  vec3 gains = pow(vec3(1.0) / white, vec3(kWhiteBalance));
  gains /= max(luminance(white * gains), 1e-6);
  out_FragColor = vec4(linearToSrgb(filmTone(c * gains * pc.exposure.exposure * pc.compensation)), 1.0);
}
)";

const char* kCodePresentVS = R"(
layout (location=0) out vec2 uv;

void main() {
  gl_Position = fullscreenTriangle(vec2(pc.rotationCos, pc.rotationSin), uv);
}
)";
class PostProcess {
 public:
  bool create(lvk::IContext* ctx, const SceneRayTracing& rt, const LightGrid& grid) {
    const std::string bindless = std::string(kCodeComputeBindless) + kCodeColor;
    const std::string sourcePresentVS = std::string(FULLSCREEN_TRIANGLE_GLSL) + kCodePresentPush + kCodePresentVS;
    const std::string sourcePresent = std::string(kCodeColor) + kCodeFilmTone + kCodePresentPush + kCodePresentFS;
    compComposite_ = ctx->createShaderModule({(bindless + kCodeCompositeCS).c_str(), lvk::Stage_Comp, "Shader Module: composite (comp)"});
    compTemporal_ =
        ctx->createShaderModule({(bindless + kCodeTemporalCS).c_str(), lvk::Stage_Comp, "Shader Module: temporal antialiasing (comp)"});
    compMeter_ =
        ctx->createShaderModule({(bindless + kCodeGBufferFormat + kCodeMeterCS).c_str(), lvk::Stage_Comp, "Shader Module: meter (comp)"});
    compBloom_ = ctx->createShaderModule({(bindless + kCodeBloomCS).c_str(), lvk::Stage_Comp, "Shader Module: bloom (comp)"});
    vertPresent_ = ctx->createShaderModule({sourcePresentVS.c_str(), lvk::Stage_Vert, "Shader Module: present (vert)"});
    fragPresent_ = ctx->createShaderModule({sourcePresent.c_str(), lvk::Stage_Frag, "Shader Module: present (frag)"});
    const bool hasVolumetric = volumetric_.create(ctx,
                                                  rt,
                                                  grid,
                                                  std::string(kCodeVolumetricPush) + kCodeTraceGLSL + kCodeGridProbes + kCodeVolumetricBody,
                                                  "Pipeline: volumetric light");
    pipelineComposite_ = ctx->createComputePipeline({.smComp = compComposite_, .debugName = "Pipeline: composite"});
    pipelineTemporal_ = ctx->createComputePipeline({.smComp = compTemporal_, .debugName = "Pipeline: temporal antialiasing"});
    pipelineMeter_ = ctx->createComputePipeline({.smComp = compMeter_, .debugName = "Pipeline: meter"});
    pipelineBloom_ = ctx->createComputePipeline({.smComp = compBloom_, .debugName = "Pipeline: bloom"});
    pipelinePresent_ = ctx->createRenderPipeline({
        .smVert = vertPresent_,
        .smFrag = fragPresent_,
        .color = {{.format = ctx->getSwapchainFormat()}},
        .debugName = "Pipeline: present",
    });
    sampler_ = ctx->createSampler({
        .wrapU = lvk::SamplerWrap_Clamp,
        .wrapV = lvk::SamplerWrap_Clamp,
        .debugName = "Sampler: clamp",
    });
    return hasVolumetric && pipelineComposite_.valid() && pipelineTemporal_.valid() && pipelineMeter_.valid() && pipelineBloom_.valid() &&
           pipelinePresent_.valid() && sampler_.valid();
  }

  void recordAtmosphere(lvk::ICommandBuffer& buf,
                        const GBuffer& gbuffer,
                        const SceneRefs& scene,
                        const vec3& interiorMin,
                        const vec3& interiorMax,
                        lvk::TextureHandle hdr,
                        lvk::BufferHandle probes,
                        float hdrScale) {
    const uint32_t width = (gbuffer.width + 1) / 2;
    const uint32_t height = (gbuffer.height + 1) / 2;
    volumetric_.record(buf,
                       VolumetricPushConstants{
                           .scene = scene,
                           .interiorMin = vec4(interiorMin, 0.0f),
                           .interiorMax = vec4(interiorMax, 0.0f),
                           .texDepth = gbuffer.depth.index(),
                           .texOut = gbuffer.volume.index(),
                           .width = width,
                           .height = height,
                           .fullWidth = gbuffer.width,
                           .fullHeight = gbuffer.height,
                       },
                       width,
                       height,
                       {.storageImages = {gbuffer.volume}, .buffers = {probes}});
    buf.cmdBindComputePipeline(pipelineComposite_);
    buf.cmdPushConstants(CompositePushConstants{
        .texHDR = hdr.index(),
        .texVolume = gbuffer.volume.index(),
        .texOut = gbuffer.composite.index(),
        .sampler0 = sampler_.index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .hdrScale = hdrScale,
    });
    buf.cmdDispatch({(gbuffer.width + 7) / 8, (gbuffer.height + 7) / 8, 1},
                    {.sampledImages = {hdr, gbuffer.volume}, .storageImages = {gbuffer.composite}});
  }

  lvk::TextureHandle recordTemporal(lvk::IContext* ctx,
                                    lvk::ICommandBuffer& buf,
                                    const GBuffer& gbuffer,
                                    const mat4& reprojection,
                                    uint32_t frameIndex,
                                    bool isHistoryValid) {
    const lvk::TextureHandle historyIn = gbuffer.history[frameIndex & 1];
    const lvk::TextureHandle historyOut = gbuffer.history[(frameIndex + 1) & 1];
    buf.cmdBindComputePipeline(pipelineTemporal_);
    buf.cmdPushConstants(TemporalPushConstants{
        .reprojection = reprojection,
        .exposure = ctx->gpuAddress(gbuffer.exposure),
        .texCurrent = gbuffer.composite.index(),
        .texHistory = historyIn.index(),
        .texDepth = gbuffer.depth.index(),
        .texMotion = gbuffer.motion.index(),
        .texOut = historyOut.index(),
        .sampler0 = sampler_.index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .isHistoryValid = isHistoryValid ? 1u : 0u,
    });
    buf.cmdDispatch({(gbuffer.width + 7) / 8, (gbuffer.height + 7) / 8, 1},
                    {.sampledImages = {gbuffer.composite, historyIn, gbuffer.depth, gbuffer.motion}, .storageImages = {historyOut}});
    return historyOut;
  }

  void recordMeter(lvk::IContext* ctx,
                   lvk::ICommandBuffer& buf,
                   const GBuffer& gbuffer,
                   lvk::TextureHandle hdr,
                   float deltaSeconds,
                   float hdrScale) {
    buf.cmdBindComputePipeline(pipelineMeter_);
    buf.cmdPushConstants(MeterPushConstants{
        .exposure = ctx->gpuAddress(gbuffer.exposure),
        .texHDR = hdr.index(),
        .texDepth = gbuffer.depth.index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .deltaSeconds = deltaSeconds,
        .hdrScale = hdrScale,
        .texDiffuse = gbuffer.diffuse.index(),
        .texEmission = gbuffer.emission.index(),
        .texSpecular = gbuffer.specular.index(),
    });
    buf.cmdDispatch({1, 1, 1}, {.sampledImages = {hdr, gbuffer.depth, gbuffer.diffuse, gbuffer.emission, gbuffer.specular}});
  }

  void recordBloom(lvk::ICommandBuffer& buf, const GBuffer& gbuffer, lvk::TextureHandle resolved) {
    buf.cmdBindComputePipeline(pipelineBloom_);
    for (uint32_t i = 0; i != GBuffer::kBloomLevels; i++) {
      const lvk::TextureHandle source = i ? lvk::TextureHandle(gbuffer.bloomDown[i - 1]) : resolved;
      const lvk::Dimensions size = gbuffer.getBloomSize(i);
      buf.cmdPushConstants(BloomPushConstants{
          .texSource = source.index(),
          .texOut = gbuffer.bloomDown[i].index(),
          .sampler0 = sampler_.index(),
          .width = size.width,
          .height = size.height,
          .isFirst = i ? 0u : 1u,
      });
      buf.cmdDispatch({(size.width + 7) / 8, (size.height + 7) / 8, 1},
                      {.sampledImages = {source}, .storageImages = {gbuffer.bloomDown[i]}});
    }
    for (uint32_t i = GBuffer::kBloomLevels - 1; i-- > 0;) {
      const lvk::TextureHandle source = i + 2 < GBuffer::kBloomLevels ? lvk::TextureHandle(gbuffer.bloomUp[i + 1])
                                                                      : lvk::TextureHandle(gbuffer.bloomDown[i + 1]);
      const lvk::Dimensions size = gbuffer.getBloomSize(i);
      buf.cmdPushConstants(BloomPushConstants{
          .texSource = source.index(),
          .texAdd = gbuffer.bloomDown[i].index(),
          .texOut = gbuffer.bloomUp[i].index(),
          .sampler0 = sampler_.index(),
          .width = size.width,
          .height = size.height,
          .isUpsample = 1,
      });
      buf.cmdDispatch({(size.width + 7) / 8, (size.height + 7) / 8, 1},
                      {.sampledImages = {source, gbuffer.bloomDown[i]}, .storageImages = {gbuffer.bloomUp[i]}});
    }
  }

  void beginPresent(lvk::IContext* ctx,
                    lvk::ICommandBuffer& buf,
                    const GBuffer& gbuffer,
                    const lvk::Framebuffer& framebuffer,
                    lvk::TextureHandle resolved,
                    float compensation,
                    float bloom) {
    buf.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                          framebuffer,
                          {.sampledImages = {resolved, gbuffer.bloomUp[0]}, .buffers = {gbuffer.exposure}});
    const vec2 rotation = getClipRotation(ctx);
    buf.cmdBindRenderPipeline(pipelinePresent_);
    buf.cmdPushConstants(PresentPushConstants{
        .exposure = ctx->gpuAddress(gbuffer.exposure),
        .texHDR = resolved.index(),
        .compensation = compensation,
        .texBloom = gbuffer.bloomUp[0].index(),
        .sampler0 = sampler_.index(),
        .bloom = bloom,
        .rotationCos = rotation.x,
        .rotationSin = rotation.y,
    });
    buf.cmdDraw(3);
  }

 private:
  TracedPass volumetric_;
  lvk::Holder<lvk::ShaderModuleHandle> compComposite_;
  lvk::Holder<lvk::ShaderModuleHandle> compTemporal_;
  lvk::Holder<lvk::ShaderModuleHandle> compMeter_;
  lvk::Holder<lvk::ShaderModuleHandle> compBloom_;
  lvk::Holder<lvk::ShaderModuleHandle> vertPresent_;
  lvk::Holder<lvk::ShaderModuleHandle> fragPresent_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineComposite_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineTemporal_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineMeter_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineBloom_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelinePresent_;
  lvk::Holder<lvk::SamplerHandle> sampler_;
};

} // namespace dawn
