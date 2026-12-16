/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "Deferred.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace dawn {

namespace clouds {
constexpr uint32_t kLeafSize = 8;
constexpr uint32_t kDecodeLod = 1;
constexpr uint32_t kLightScale = 4;
constexpr float kVoxelSize = 4.0f;
constexpr float kExtinction = 0.2f;
constexpr float kStepVoxels = 2.0f;
constexpr float kLightStepVoxels = 4.0f;
constexpr float kMinSunHeight = 0.02f;
} // namespace clouds

struct CloudPlace {
  uint32_t cloud = 0;
  vec2 center = vec2(0.0f);
  float altitude = 0.0f;
  float yaw = 0.0f;
};

struct CloudInstance {
  vec4 originScale;
  vec4 rotation;
  vec4 dims;
  vec4 sunLocal;
  uint32_t texDensity;
  uint32_t texLight;
  uint32_t lightScale;
  uint32_t padding;
};

const char* kCodeCloudTypes = R"(
layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 2, r8) uniform writeonly image3D kImages3DR8[];
layout (set = 0, binding = 2, r16f) uniform writeonly image3D kImages3DR16F[];

struct CloudInstance {
  vec4 originScale;
  vec4 rotation;
  vec4 dims;
  vec4 sunLocal;
  uint texDensity;
  uint texLight;
  uint lightScale;
  uint padding;
};

layout(std430, buffer_reference) readonly buffer CloudInstances {
  CloudInstance c[];
};

vec3 cloudToLocal(CloudInstance c, vec3 v) {
  return vec3(c.rotation.x * v.x - c.rotation.y * v.z, c.rotation.y * v.x + c.rotation.x * v.z, v.y);
}

vec3 cloudSafe(vec3 d) {
  vec3 s = vec3(d.x < 0.0 ? -1.0 : 1.0, d.y < 0.0 ? -1.0 : 1.0, d.z < 0.0 ? -1.0 : 1.0);
  return s * max(abs(d), vec3(1e-6));
}

bool cloudBox(vec3 o, vec3 invD, vec3 size, out float t0, out float t1) {
  vec3 a = -o * invD;
  vec3 b = (size - o) * invD;
  vec3 lo = min(a, b);
  vec3 hi = max(a, b);
  t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
  t1 = min(min(hi.x, hi.y), hi.z);
  return t0 < t1;
}
)";

const char* kCodeCloudDecodePush = R"(
layout (local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout(push_constant) uniform PushConstants {
  vec4 latentLo;
  vec4 latentRange;
  vec4 latentSize;
  uint texLatent;
  uint texLeaves;
  uint texDetail;
  uint samplerLinear;
  uint samplerRepeat;
  uint image;
  uint sizeX;
  uint sizeY;
  uint sizeZ;
  float invLimit;
} pc;

const float kLeaf = 8.0;
)";

const char* kCodeCloudDecodeBody = R"(
float leafFade(vec3 l) {
  vec3 uvw = (l / kLeaf + 1.0) / (pc.latentSize.xyz + 1.0);
  return 2.0 * textureLod(sampler3D(kTextures3D[nonuniformEXT(pc.texLeaves)], kSamplers[pc.samplerLinear]), uvw, 0.0).r - 1.0;
}

float decodeDensity(vec3 l, float lod) {
  float fade = leafFade(l);
  if (fade <= 0.0) {
    return 0.0;
  }
  vec3 uvw = ((l - 0.5) / kLeaf + 0.5) / pc.latentSize.xyz;
  vec4 latent = textureLod(sampler3D(kTextures3D[nonuniformEXT(pc.texLatent)], kSamplers[pc.samplerLinear]), uvw, 0.0);
  vec3 x = l + tanh(pc.latentLo.xyz + pc.latentRange.xyz * latent.xyz) * kWarp;
  float inputs[kNumInputs];
  vec4 z = pc.latentLo + pc.latentRange * latent;
  inputs[0] = z.x;
  inputs[1] = z.y;
  inputs[2] = z.z;
  inputs[3] = z.w;
  for (int i = 0; i != kNumPeriods; i++) {
    vec3 u = (x * kRotation[i]) / kPeriod[i] + 7.3 * float(i);
    vec4 f = textureLod(sampler3D(kTextures3D[pc.texDetail], kSamplers[pc.samplerRepeat]), (u + 0.5) / kDetailSize, max(lod - kPeriodLod[i], 0.0));
    vec4 d = kDetailLo + kDetailRange * f;
    inputs[4 + 4 * i] = d.x;
    inputs[5 + 4 * i] = d.y;
    inputs[6 + 4 * i] = d.z;
    inputs[7 + 4 * i] = d.w;
  }
  float hidden1[kHidden];
  for (int i = 0; i != kHidden; i++) {
    float sum = kB1[i];
    for (int k = 0; k != kNumInputs; k++) {
      sum += kW1[i * kNumInputs + k] * inputs[k];
    }
    hidden1[i] = max(sum, 0.0);
  }
  float result = kB3;
  for (int i = 0; i != kHidden; i++) {
    float sum = kB2[i];
    for (int k = 0; k != kHidden; k++) {
      sum += kW2[i * kHidden + k] * hidden1[k];
    }
    result += kW3[i] * max(sum, 0.0);
  }
  return max(result, 0.0) * min(fade, 1.0);
}

void main() {
  uvec3 voxel = gl_GlobalInvocationID;
  if (voxel.x >= pc.sizeX || voxel.y >= pc.sizeY || voxel.z >= pc.sizeZ) {
    return;
  }
  float scale = float(1u << kDecodeLod);
  vec3 l = (vec3(voxel) + 0.5) * scale;
  imageStore(kImages3DR8[pc.image], ivec3(voxel), vec4(decodeDensity(l, float(kDecodeLod)) * pc.invLimit));
}
)";

const char* kCodeCloudLightCS = R"(
layout (local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout(push_constant) uniform PushConstants {
  CloudInstances instances;
  uint instance;
  uint samplerLinear;
} pc;

void main() {
  CloudInstance c = pc.instances.c[pc.instance];
  ivec3 coord = ivec3(gl_GlobalInvocationID);
  ivec3 size = ivec3(c.dims.xyz) / int(c.lightScale);
  if (any(greaterThanEqual(coord, size))) {
    return;
  }
  vec3 l = (vec3(coord) + 0.5) * float(c.lightScale);
  vec3 d = cloudSafe(c.sunLocal.xyz);
  float t0;
  float t1;
  float tau = 0.0;
  if (c.sunLocal.w > 0.0 && cloudBox(l, 1.0 / d, c.dims.xyz, t0, t1)) {
    float ds = kLightStepVoxels;
    for (float t = 0.5 * ds; t < t1 && t < 4096.0; t += ds) {
      tau += textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texDensity)], kSamplers[pc.samplerLinear]), (l + d * t) / c.dims.xyz, 0.0).r * ds;
    }
  }
  imageStore(kImages3DR16F[c.texLight], coord, vec4(tau * c.dims.w));
}
)";

const char* kCodeCloudMarchCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform PushConstants {
  Frame frame;
  CloudInstances instances;
  uint numInstances;
  uint texOut;
  uint samplerLinear;
  uint width;
  uint height;
  float pixelAngle;
  uint texDistance;
} pc;

const float kAerialDistance = 30000.0;
const float kCloudMotionWeight = 0.05;
const float kForwardG = 0.75;
const float kBackwardG = -0.25;
const float kForwardShare = 0.75;
const uint kOctaves = 4u;
const uint kMaxCloudsOnRay = 16u;

float phaseHG(float g, float mu) {
  float k = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) / (4.0 * kPi * k * sqrt(k));
}

vec3 sunScattering(float tau, float mu) {
  float sum = 0.0;
  float a = 1.0;
  float b = 1.0;
  float c = 1.0;
  for (uint i = 0u; i != kOctaves; i++) {
    float phase = kForwardShare * phaseHG(kForwardG * b, mu) + (1.0 - kForwardShare) * phaseHG(kBackwardG * b, mu);
    sum += a * phase * exp(-c * tau);
    a *= 0.5;
    b *= 0.5;
    c *= 0.5;
  }
  return pc.frame.cloudSun.rgb * sum;
}

void main() {
  uvec2 px = gl_GlobalInvocationID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  vec3 o = pc.frame.camera.xyz;
  vec3 d = getSkyRay(pc.frame, ndc);
  float mu = dot(d, normalize(vec3(pc.frame.sunDirection.x, max(pc.frame.sunDirection.y, 0.0), pc.frame.sunDirection.z)));
  vec3 skyUp = skyIrradiance(pc.frame, vec3(0.0, 1.0, 0.0)) / kPi;
  vec3 skyDown = skyUp * 0.15;
  float jitter = pixelHash(px, pc.frame.frameIndex);
  vec3 radiance = vec3(0.0);
  float transmittance = 1.0;
  float reach = 0.0;
  float weight = 0.0;
  uint order[kMaxCloudsOnRay];
  float entry[kMaxCloudsOnRay];
  uint count = 0u;
  for (uint n = 0u; n != pc.numInstances && count != kMaxCloudsOnRay; n++) {
    CloudInstance c = pc.instances.c[n];
    float t0;
    float t1;
    if (!cloudBox(cloudToLocal(c, o - c.originScale.xyz) / c.originScale.w, 1.0 / cloudSafe(cloudToLocal(c, d)), c.dims.xyz, t0, t1)) {
      continue;
    }
    float distance = t0 * c.originScale.w;
    uint k = count++;
    for (; k != 0u && entry[k - 1u] > distance; k--) {
      entry[k] = entry[k - 1u];
      order[k] = order[k - 1u];
    }
    entry[k] = distance;
    order[k] = n;
  }
  float nearest = count != 0u ? entry[0] : 1e30;
  for (uint k = 0u; k != count && transmittance > 0.01; k++) {
    CloudInstance c = pc.instances.c[order[k]];
    vec3 lo = cloudToLocal(c, o - c.originScale.xyz) / c.originScale.w;
    vec3 ld = cloudSafe(cloudToLocal(c, d));
    float t0;
    float t1;
    cloudBox(lo, 1.0 / ld, c.dims.xyz, t0, t1);
    float ds = max(kStepVoxels, t0 * pc.pixelAngle);
    float sigma = kExtinction * c.originScale.w * c.dims.w;
    float t = t0 + jitter * ds;
    for (uint i = 0u; i != 768u && t < t1; i++) {
      vec3 l = lo + ld * t;
      vec3 uvw = l / c.dims.xyz;
      float density = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texDensity)], kSamplers[pc.samplerLinear]), uvw, 0.0).r;
      if (density <= 0.0) {
        t += 2.0 * ds;
        continue;
      }
      float tauSun = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texLight)], kSamplers[pc.samplerLinear]), uvw, 0.0).r * kExtinction * c.originScale.w;
      float height = clamp(l.z / c.dims.z, 0.0, 1.0);
      vec3 ambient = mix(skyDown, skyUp, height) * mix(0.35, 1.0, height);
      vec3 source = sunScattering(tauSun, mu) + ambient;
      float alpha = 1.0 - exp(-density * sigma * ds);
      radiance += transmittance * alpha * source;
      reach += transmittance * alpha * t * c.originScale.w;
      weight += transmittance * alpha;
      transmittance *= 1.0 - alpha;
      if (transmittance < 0.01) {
        break;
      }
      t += ds;
    }
  }
  float aerial = exp(-nearest / kAerialDistance);
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(radiance * aerial, 1.0 - (1.0 - transmittance) * aerial));
  imageStore(kTextures2DInOut[pc.texDistance], ivec2(px), vec4(weight > kCloudMotionWeight ? reach / weight : 0.0));
}
)";

struct CloudDecodePushConstants {
  vec4 latentLo;
  vec4 latentRange;
  vec4 latentSize;
  uint32_t texLatent;
  uint32_t texLeaves;
  uint32_t texDetail;
  uint32_t samplerLinear;
  uint32_t samplerRepeat;
  uint32_t image;
  uint32_t sizeX;
  uint32_t sizeY;
  uint32_t sizeZ;
  float invLimit;
};
static_assert(offsetof(CloudDecodePushConstants, invLimit) == 84);

struct CloudLightPushConstants {
  uint64_t instances;
  uint32_t instance;
  uint32_t samplerLinear;
};
static_assert(offsetof(CloudLightPushConstants, samplerLinear) == 12);

struct CloudMarchPushConstants {
  uint64_t frame;
  uint64_t instances;
  uint32_t numInstances;
  uint32_t texOut;
  uint32_t samplerLinear;
  uint32_t width;
  uint32_t height;
  float pixelAngle;
  uint32_t texDistance;
  uint32_t padding;
};
static_assert(offsetof(CloudMarchPushConstants, texDistance) == 40 && sizeof(CloudMarchPushConstants) == 48);

class CloudSky {
 public:
  bool load(lvk::IContext* ctx, const std::vector<uint8_t>& file, const std::vector<CloudPlace>& places) {
    struct Header {
      uint32_t magic;
      uint32_t version;
      uint32_t numClouds;
      uint32_t spacing;
      uint32_t channels;
      uint32_t detailSize;
      uint32_t detailChannels;
      uint32_t numPeriods;
      uint32_t hidden;
      float warp;
    };
    if (file.size() < sizeof(Header)) {
      return false;
    }
    Header header = {};
    memcpy(&header, file.data(), sizeof(header));
    const bool isValid = header.magic == 0x4E4B564Cu && header.version == 2 && header.spacing == clouds::kLeafSize &&
                         header.channels == 4 && header.detailChannels == 4 && header.numPeriods <= 4;
    if (!isValid) {
      return false;
    }
    const uint8_t* cursor = file.data() + sizeof(Header);
    const auto readFloats = [&cursor](size_t count) {
      std::vector<float> values(count);
      memcpy(values.data(), cursor, count * sizeof(float));
      cursor += count * sizeof(float);
      return values;
    };
    const uint32_t numInputs = header.channels + header.numPeriods * header.detailChannels;
    const std::vector<float> periods = readFloats(header.numPeriods);
    const std::vector<float> rotations = readFloats(9 * header.numPeriods);
    const std::vector<float> detailLo = readFloats(4);
    const std::vector<float> detailRange = readFloats(4);
    const std::vector<float> latentLo = readFloats(4);
    const std::vector<float> latentRange = readFloats(4);
    const uint32_t p = header.detailSize;
    std::vector<uint8_t> detail(cursor, cursor + size_t(p) * p * p * 4);
    uint32_t numDetailLevels = 1;
    size_t levelAt = 0;
    for (uint32_t size = p; size > 1; size /= 2) {
      const uint32_t half = size / 2;
      const size_t nextAt = detail.size();
      detail.resize(nextAt + size_t(half) * half * half * 4);
      for (uint32_t z = 0; z != half; z++) {
        for (uint32_t y = 0; y != half; y++) {
          for (uint32_t x = 0; x != half; x++) {
            for (uint32_t channel = 0; channel != 4; channel++) {
              uint32_t sum = 4;
              for (uint32_t n = 0; n != 8; n++) {
                sum +=
                    detail[levelAt + ((2 * x + (n & 1)) + size_t(size) * ((2 * y + (n >> 1 & 1)) + size_t(size) * (2 * z + (n >> 2)))) * 4 +
                           channel];
              }
              detail[nextAt + (x + size_t(half) * (y + size_t(half) * z)) * 4 + channel] = uint8_t(sum / 8);
            }
          }
        }
      }
      levelAt = nextAt;
      numDetailLevels++;
    }
    texDetail_ = ctx->createTexture({
        .type = lvk::TextureType_3D,
        .format = lvk::Format_RGBA_UN8,
        .dimensions = {p, p, p},
        .usage = lvk::TextureUsageBits_Sampled,
        .numMipLevels = numDetailLevels,
        .data = detail.data(),
        .dataNumMipLevels = numDetailLevels,
        .debugName = "Texture: cloud detail",
    });
    cursor += size_t(p) * p * p * 4;
    const std::vector<float> w1 = readFloats(size_t(header.hidden) * numInputs);
    const std::vector<float> b1 = readFloats(header.hidden);
    const std::vector<float> w2 = readFloats(size_t(header.hidden) * header.hidden);
    const std::vector<float> b2 = readFloats(header.hidden);
    const std::vector<float> w3 = readFloats(header.hidden);
    const std::vector<float> b3 = readFloats(1);
    outputLimit_ = readFloats(1)[0];
    uint32_t blobSize = 0;
    memcpy(&blobSize, cursor, sizeof(blobSize));
    cursor += sizeof(blobSize) + (blobSize + 3) / 4 * 4;

    char text[256];
    snprintf(
        text,
        sizeof(text),
        "const float kWarp = %.9g;\nconst float kDetailSize = %u.0;\nconst int kNumPeriods = %u;\nconst int kNumInputs = %u;\nconst int "
        "kHidden = %u;\n",
        header.warp,
        p,
        header.numPeriods,
        numInputs,
        header.hidden);
    glsl_ = text;
    snprintf(
        text, sizeof(text), "const vec4 kDetailLo = vec4(%.9g, %.9g, %.9g, %.9g);\n", detailLo[0], detailLo[1], detailLo[2], detailLo[3]);
    glsl_ += text;
    snprintf(text,
             sizeof(text),
             "const vec4 kDetailRange = vec4(%.9g, %.9g, %.9g, %.9g);\n",
             detailRange[0],
             detailRange[1],
             detailRange[2],
             detailRange[3]);
    glsl_ += text;
    glsl_ += "const mat3 kRotation[" + std::to_string(header.numPeriods) + "] = mat3[" + std::to_string(header.numPeriods) + "](";
    for (uint32_t i = 0; i != header.numPeriods; i++) {
      const float* r = rotations.data() + 9 * i;
      snprintf(text,
               sizeof(text),
               "%smat3(%.9g, %.9g, %.9g, %.9g, %.9g, %.9g, %.9g, %.9g, %.9g)",
               i ? ", " : "",
               r[0],
               r[3],
               r[6],
               r[1],
               r[4],
               r[7],
               r[2],
               r[5],
               r[8]);
      glsl_ += text;
    }
    glsl_ += ");\n";
    std::vector<float> periodLods;
    for (const float period : periods) {
      periodLods.push_back(log2f(period));
    }
    appendFloats("kPeriod", periods);
    appendFloats("kPeriodLod", periodLods);
    appendFloats("kW1", w1);
    appendFloats("kB1", b1);
    appendFloats("kW2", w2);
    appendFloats("kB2", b2);
    appendFloats("kW3", w3);
    snprintf(text, sizeof(text), "const float kB3 = %.9g;\n", b3[0]);
    glsl_ += text;

    std::vector<Source> sources(header.numClouds);
    for (uint32_t index = 0; index != header.numClouds; index++) {
      uint32_t info[4];
      memcpy(info, cursor, sizeof(info));
      cursor += sizeof(info);
      const uint32_t lx = info[0];
      const uint32_t ly = info[1];
      const uint32_t lz = info[2];
      const size_t numCells = size_t(lx) * ly * lz;
      const uint8_t* bits = cursor;
      cursor += (numCells + 7) / 8;
      const auto hasLeaf = [&](int32_t x, int32_t y, int32_t z) {
        if (x < 0 || y < 0 || z < 0 || x >= int32_t(lx) || y >= int32_t(ly) || z >= int32_t(lz)) {
          return false;
        }
        const size_t cell = x + size_t(lx) * (y + size_t(ly) * z);
        return ((bits[cell / 8] >> (cell % 8)) & 1) != 0;
      };
      uint32_t numNodes = 0;
      memcpy(&numNodes, cursor, sizeof(numNodes));
      cursor += sizeof(numNodes);
      const uint32_t gx = lx + 1;
      const uint32_t gy = ly + 1;
      const uint32_t gz = lz + 1;
      std::vector<uint8_t> latents(size_t(gx) * gy * gz * 4, 0);
      uint32_t node = 0;
      for (int32_t z = 0; z != int32_t(gz); z++) {
        for (int32_t y = 0; y != int32_t(gy); y++) {
          for (int32_t x = 0; x != int32_t(gx); x++) {
            const bool isUsed = hasLeaf(x, y, z) || hasLeaf(x - 1, y, z) || hasLeaf(x, y - 1, z) || hasLeaf(x - 1, y - 1, z) ||
                                hasLeaf(x, y, z - 1) || hasLeaf(x - 1, y, z - 1) || hasLeaf(x, y - 1, z - 1) ||
                                hasLeaf(x - 1, y - 1, z - 1);
            if (isUsed && node != numNodes) {
              memcpy(&latents[(x + size_t(gx) * (y + size_t(gy) * z)) * 4], cursor + size_t(node) * 4, 4);
              node++;
            }
          }
        }
      }
      if (node != numNodes) {
        return false;
      }
      cursor += size_t(numNodes) * 4;
      std::vector<uint8_t> leaves(size_t(lx + 2) * (ly + 2) * (lz + 2), 0);
      for (int32_t z = 0; z != int32_t(lz); z++) {
        for (int32_t y = 0; y != int32_t(ly); y++) {
          for (int32_t x = 0; x != int32_t(lx); x++) {
            leaves[(x + 1) + size_t(lx + 2) * ((y + 1) + size_t(ly + 2) * (z + 1))] = hasLeaf(x, y, z) ? 255 : 0;
          }
        }
      }
      const bool isWanted = std::any_of(places.begin(), places.end(), [index](const CloudPlace& place) { return place.cloud == index; });
      Source& s = sources[index];
      s.dims = {lx * clouds::kLeafSize, ly * clouds::kLeafSize, lz * clouds::kLeafSize};
      if (!isWanted) {
        continue;
      }
      s.latentSize = vec4(float(gx), float(gy), float(gz), 0.0f);
      s.texLatent = ctx->createTexture({
          .type = lvk::TextureType_3D,
          .format = lvk::Format_RGBA_UN8,
          .dimensions = {gx, gy, gz},
          .usage = lvk::TextureUsageBits_Sampled,
          .data = latents.data(),
          .debugName = "Texture: cloud latents",
      });
      s.texLeaves = ctx->createTexture({
          .type = lvk::TextureType_3D,
          .format = lvk::Format_R_UN8,
          .dimensions = {lx + 2, ly + 2, lz + 2},
          .usage = lvk::TextureUsageBits_Sampled,
          .data = leaves.data(),
          .debugName = "Texture: cloud leaves",
      });
    }
    latentLo_ = vec4(latentLo[0], latentLo[1], latentLo[2], latentLo[3]);
    latentRange_ = vec4(latentRange[0], latentRange[1], latentRange[2], latentRange[3]);
    samplerLinear_ = ctx->createSampler({
        .wrapU = lvk::SamplerWrap_Clamp,
        .wrapV = lvk::SamplerWrap_Clamp,
        .wrapW = lvk::SamplerWrap_Clamp,
        .debugName = "Sampler: clouds",
    });
    samplerRepeat_ = ctx->createSampler({
        .mipMap = lvk::SamplerMip_Linear,
        .wrapU = lvk::SamplerWrap_Repeat,
        .wrapV = lvk::SamplerWrap_Repeat,
        .wrapW = lvk::SamplerWrap_Repeat,
        .debugName = "Sampler: cloud detail",
    });
    for (const CloudPlace& place : places) {
      if (place.cloud >= sources.size() || !sources[place.cloud].texLatent.valid()) {
        return false;
      }
      const Source& s = sources[place.cloud];
      const uint32_t scale = 1u << clouds::kDecodeLod;
      const lvk::Dimensions decoded = {s.dims.width / scale, s.dims.height / scale, s.dims.depth / scale};
      const lvk::Dimensions light = {
          s.dims.width / clouds::kLightScale, s.dims.height / clouds::kLightScale, s.dims.depth / clouds::kLightScale};
      Cloud cloud = {
          .source = place.cloud,
          .decoded = decoded,
          .light = light,
          .texDensity = ctx->createTexture({
              .type = lvk::TextureType_3D,
              .format = lvk::Format_R_UN8,
              .dimensions = decoded,
              .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
              .debugName = "Texture: cloud density (decoded)",
          }),
          .texLight = ctx->createTexture({
              .type = lvk::TextureType_3D,
              .format = lvk::Format_R_F16,
              .dimensions = light,
              .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
              .debugName = "Texture: cloud sun optical depth",
          }),
      };
      const float yaw = glm::radians(place.yaw);
      const vec4 rotation = vec4(cosf(yaw), sinf(yaw), 0.0f, 0.0f);
      const vec3 half = 0.5f * vec3(s.dims.width, s.dims.height, s.dims.depth);
      const vec3 halfWorld =
          vec3(rotation.x * half.x + rotation.y * half.y, 0.0f, rotation.x * half.y - rotation.y * half.x) * clouds::kVoxelSize;
      const vec3 center = vec3(place.center.x, place.altitude, place.center.y);
      instances_.push_back({
          .originScale = vec4(center - halfWorld, clouds::kVoxelSize),
          .rotation = rotation,
          .dims = vec4(float(s.dims.width), float(s.dims.height), float(s.dims.depth), outputLimit_),
          .sunLocal = vec4(0.0f),
          .texDensity = cloud.texDensity.index(),
          .texLight = cloud.texLight.index(),
          .lightScale = clouds::kLightScale,
          .padding = 0,
      });
      clouds_.push_back(std::move(cloud));
    }
    sources_ = std::move(sources);
    bufInstances_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = instances_.size() * sizeof(CloudInstance),
        .data = instances_.data(),
        .debugName = "Buffer: cloud instances",
    });
    return true;
  }

  bool createPipelines(lvk::IContext* ctx, const std::string& prefix) {
    const std::string types = prefix + kCodeCloudTypes;
    const std::string constants = "const uint kDecodeLod = " + std::to_string(clouds::kDecodeLod) +
                                  "u;\nconst float kLightStepVoxels = " + std::to_string(clouds::kLightStepVoxels) +
                                  ";\nconst float kStepVoxels = " + std::to_string(clouds::kStepVoxels) +
                                  ";\nconst float kExtinction = " + std::to_string(clouds::kExtinction) + ";\n";
    const std::string decode = types + constants + kCodeCloudDecodePush + glsl_ + kCodeCloudDecodeBody;
    const std::string light = types + constants + kCodeCloudLightCS;
    const std::string march = types + constants + kCodeCloudMarchCS;
    smDecode_ = ctx->createShaderModule({decode.c_str(), lvk::Stage_Comp, "Shader Module: cloud decode (comp)"});
    smLight_ = ctx->createShaderModule({light.c_str(), lvk::Stage_Comp, "Shader Module: cloud light (comp)"});
    smMarch_ = ctx->createShaderModule({march.c_str(), lvk::Stage_Comp, "Shader Module: cloud march (comp)"});
    pipelineDecode_ = ctx->createComputePipeline({.smComp = smDecode_, .debugName = "Pipeline: cloud decode"});
    pipelineLight_ = ctx->createComputePipeline({.smComp = smLight_, .debugName = "Pipeline: cloud light"});
    pipelineMarch_ = ctx->createComputePipeline({.smComp = smMarch_, .debugName = "Pipeline: cloud march"});
    return pipelineDecode_.valid() && pipelineLight_.valid() && pipelineMarch_.valid();
  }

  void decode(lvk::IContext* ctx) {
    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
    for (const Cloud& cloud : clouds_) {
      const Source& s = sources_[cloud.source];
      const CloudDecodePushConstants pc = {
          .latentLo = latentLo_,
          .latentRange = latentRange_,
          .latentSize = s.latentSize,
          .texLatent = s.texLatent.index(),
          .texLeaves = s.texLeaves.index(),
          .texDetail = texDetail_.index(),
          .samplerLinear = samplerLinear_.index(),
          .samplerRepeat = samplerRepeat_.index(),
          .image = cloud.texDensity.index(),
          .sizeX = cloud.decoded.width,
          .sizeY = cloud.decoded.height,
          .sizeZ = cloud.decoded.depth,
          .invLimit = 1.0f / outputLimit_,
      };
      buf.cmdBindComputePipeline(pipelineDecode_);
      buf.cmdPushConstants(pc);
      buf.cmdDispatch({(cloud.decoded.width + 3) / 4, (cloud.decoded.height + 3) / 4, (cloud.decoded.depth + 3) / 4},
                      {.storageImages = {cloud.texDensity}});
    }
    ctx->wait(ctx->submit(buf));
  }

  void updateLight(lvk::ICommandBuffer& buf, const vec3& sunDirection, uint32_t frameIndex) {
    for (uint32_t i = 0; i != (isLit_ ? 1u : uint32_t(clouds_.size())); i++) {
      updateLight(buf, sunDirection, (frameIndex + i) % uint32_t(clouds_.size()), true);
    }
    isLit_ = true;
  }

  void updateLight(lvk::ICommandBuffer& buf, const vec3& sunDirection, uint32_t index, bool) {
    CloudInstance& instance = instances_[index];
    const vec3 sun = glm::normalize(vec3(sunDirection.x, std::max(sunDirection.y, clouds::kMinSunHeight), sunDirection.z));
    const vec3 local =
        vec3(instance.rotation.x * sun.x - instance.rotation.y * sun.z, instance.rotation.y * sun.x + instance.rotation.x * sun.z, sun.y);
    instance.sunLocal = vec4(local, 1.0f);
    buf.cmdUpdateBuffer(bufInstances_, index * sizeof(CloudInstance), sizeof(CloudInstance), &instance);
    const Cloud& cloud = clouds_[index];
    const CloudLightPushConstants pc = {
        .instances = gpuAddress_,
        .instance = index,
        .samplerLinear = samplerLinear_.index(),
    };
    buf.cmdBindComputePipeline(pipelineLight_);
    buf.cmdPushConstants(pc);
    buf.cmdDispatch({(cloud.light.width + 3) / 4, (cloud.light.height + 3) / 4, (cloud.light.depth + 3) / 4},
                    {.sampledImages = {cloud.texDensity}, .storageImages = {cloud.texLight}, .buffers = {bufInstances_}});
  }

  void march(lvk::ICommandBuffer& buf,
             uint64_t frame,
             lvk::TextureHandle out,
             lvk::TextureHandle distance,
             uint32_t width,
             uint32_t height,
             float pixelAngle) {
    std::vector<lvk::TextureHandle> textures;
    for (const Cloud& cloud : clouds_) {
      textures.push_back(cloud.texDensity);
      textures.push_back(cloud.texLight);
    }
    const CloudMarchPushConstants pc = {
        .frame = frame,
        .instances = gpuAddress_,
        .numInstances = uint32_t(instances_.size()),
        .texOut = out.index(),
        .samplerLinear = samplerLinear_.index(),
        .width = width,
        .height = height,
        .pixelAngle = pixelAngle,
        .texDistance = distance.index(),
    };
    buf.cmdBindComputePipeline(pipelineMarch_);
    buf.cmdPushConstants(pc);
    buf.cmdDispatch({(width + 7) / 8, (height + 7) / 8, 1},
                    {.sampledImages = {textures.data(), textures.size()}, .storageImages = {out, distance}, .buffers = {bufInstances_}});
  }

  void finishLoading(lvk::IContext* ctx) {
    gpuAddress_ = ctx->gpuAddress(bufInstances_);
  }

  size_t getNumClouds() const {
    return clouds_.size();
  }

 private:
  struct Source {
    lvk::Dimensions dims = {};
    vec4 latentSize = vec4(0.0f);
    lvk::Holder<lvk::TextureHandle> texLatent;
    lvk::Holder<lvk::TextureHandle> texLeaves;
  };
  struct Cloud {
    uint32_t source = 0;
    lvk::Dimensions decoded = {};
    lvk::Dimensions light = {};
    lvk::Holder<lvk::TextureHandle> texDensity;
    lvk::Holder<lvk::TextureHandle> texLight;
  };

  void appendFloats(const char* name, const std::vector<float>& values) {
    char text[32];
    glsl_ += std::string("const float ") + name + "[" + std::to_string(values.size()) + "] = float[" + std::to_string(values.size()) + "](";
    for (size_t i = 0; i != values.size(); i++) {
      snprintf(text, sizeof(text), i ? ", %.9g" : "%.9g", values[i]);
      glsl_ += text;
    }
    glsl_ += ");\n";
  }

  std::string glsl_;
  float outputLimit_ = 1.0f;
  vec4 latentLo_ = vec4(0.0f);
  vec4 latentRange_ = vec4(0.0f);
  std::vector<Source> sources_;
  std::vector<Cloud> clouds_;
  std::vector<CloudInstance> instances_;
  uint64_t gpuAddress_ = 0;
  bool isLit_ = false;
  lvk::Holder<lvk::TextureHandle> texDetail_;
  lvk::Holder<lvk::SamplerHandle> samplerLinear_;
  lvk::Holder<lvk::SamplerHandle> samplerRepeat_;
  lvk::Holder<lvk::BufferHandle> bufInstances_;
  lvk::Holder<lvk::ShaderModuleHandle> smDecode_;
  lvk::Holder<lvk::ShaderModuleHandle> smLight_;
  lvk::Holder<lvk::ShaderModuleHandle> smMarch_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineDecode_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineLight_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineMarch_;
};

} // namespace dawn
