/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "GlassReflections.h"

#include <string>
#include <vector>

namespace dawn {

namespace oit {
enum : uint32_t {
  kMlpMagic = 0x51504C4D,
  kTableSize = 256,
  kActivationReLU = 1,
  kActivationSigmoid = 2,
  kCooperativeRows = 256,
};
constexpr lvk::Format kFormatColor = lvk::Format_RGBA_F16;
constexpr lvk::Format kFormatCount = lvk::Format_R_F16;
} // namespace oit

struct OitLayer {
  uint32_t numInputs = 0;
  uint32_t numOutputs = 0;
  uint32_t activation = 0;
  int32_t outputZeroPoint = 0;
  const int8_t* weights = nullptr;
  const int32_t* biases = nullptr;
  const int32_t* multipliers = nullptr;
  const int8_t* shifts = nullptr;
  const int8_t* table = nullptr;
};

struct OitMlp {
  uint32_t numInputs = 0;
  int32_t inputZeroPoint = 0;
  std::vector<OitLayer> layers;
};

inline bool parseOitMlp(const std::vector<uint8_t>& blob, OitMlp& out) {
  if (blob.size() < 4 * sizeof(uint32_t)) {
    return false;
  }
  const uint32_t* header = (const uint32_t*)blob.data();
  const uint32_t numLayers = header[2];
  const size_t headerWords = 4 + 3 * size_t(numLayers);
  if (header[0] != oit::kMlpMagic || !header[1] || !numLayers || blob.size() < headerWords * sizeof(uint32_t)) {
    return false;
  }
  out = {.numInputs = header[1], .inputZeroPoint = int32_t(header[3])};
  const uint8_t* data = blob.data() + headerWords * sizeof(uint32_t);
  const uint8_t* end = blob.data() + blob.size();
  const auto take = [&data, end](size_t bytes) -> const uint8_t* {
    if (bytes > size_t(end - data)) {
      return nullptr;
    }
    const uint8_t* start = data;
    data += bytes;
    return start;
  };
  uint32_t numInputs = out.numInputs;
  for (uint32_t i = 0; i != numLayers; i++) {
    const uint32_t* layerHeader = header + 4 + 3 * i;
    const uint32_t numOutputs = layerHeader[0];
    const uint32_t activation = layerHeader[1];
    const bool isSigmoid = activation == oit::kActivationSigmoid;
    const OitLayer layer = {
        .numInputs = numInputs,
        .numOutputs = numOutputs,
        .activation = activation,
        .outputZeroPoint = int32_t(layerHeader[2]),
        .weights = (const int8_t*)take(size_t(numOutputs) * numInputs),
        .biases = (const int32_t*)take(numOutputs * sizeof(int32_t)),
        .multipliers = (const int32_t*)take(numOutputs * sizeof(int32_t)),
        .shifts = (const int8_t*)take(numOutputs),
        .table = isSigmoid ? (const int8_t*)take(oit::kTableSize) : nullptr,
    };
    const bool isValid = numOutputs && (activation == oit::kActivationReLU || isSigmoid) && layer.weights && layer.biases &&
                         layer.multipliers && layer.shifts && (!isSigmoid || layer.table);
    if (!isValid) {
      return false;
    }
    out.layers.push_back(layer);
    numInputs = numOutputs;
  }
  return true;
}

inline std::string buildOitCooperative(const OitMlp& mlp,
                                       const lvk::CooperativeMatrixShape& tile,
                                       std::vector<int8_t>& outWeights,
                                       std::vector<int32_t>& outParams,
                                       uint32_t& outSharedMemory) {
  const auto roundUp = [](uint32_t value, uint32_t multiple) { return (value + multiple - 1) / multiple * multiple; };
  const auto list = [](const std::vector<int32_t>& values, const char* type) {
    std::string s = std::string(type) + "[](";
    for (size_t i = 0; i != values.size(); i++) {
      s += (i ? ", " : "") + std::to_string(values[i]);
    }
    return s + ")";
  };
  std::vector<int32_t> paddedInputs;
  std::vector<int32_t> paddedOutputs;
  std::vector<int32_t> outputs;
  std::vector<int32_t> zeroPoints;
  std::vector<int32_t> weightsAt;
  std::vector<int32_t> paramsAt;
  int32_t inputZeroPoint = mlp.inputZeroPoint;
  uint32_t strideA = 0;
  uint32_t strideC = 0;
  outWeights.clear();
  outParams.clear();
  for (const OitLayer& layer : mlp.layers) {
    const uint32_t k = roundUp(layer.numInputs, tile.k);
    const uint32_t n = roundUp(layer.numOutputs, tile.n);
    paddedInputs.push_back(int32_t(k));
    paddedOutputs.push_back(int32_t(n));
    outputs.push_back(int32_t(layer.numOutputs));
    zeroPoints.push_back(layer.outputZeroPoint);
    outWeights.resize(roundUp(uint32_t(outWeights.size()), 16), 0);
    weightsAt.push_back(int32_t(outWeights.size()));
    outWeights.resize(outWeights.size() + size_t(k) * n, 0);
    int8_t* b = outWeights.data() + weightsAt.back();
    paramsAt.push_back(int32_t(outParams.size()));
    outParams.resize(outParams.size() + 3 * size_t(n), 0);
    int32_t* params = outParams.data() + paramsAt.back();
    for (uint32_t o = 0; o != layer.numOutputs; o++) {
      int32_t sum = 0;
      for (uint32_t i = 0; i != layer.numInputs; i++) {
        const int8_t w = layer.weights[size_t(o) * layer.numInputs + i];
        b[size_t(i) * n + o] = w;
        sum += w;
      }
      params[o] = layer.biases[o] - inputZeroPoint * sum;
      params[n + o] = layer.multipliers[o];
      params[2 * n + o] = layer.shifts[o];
    }
    inputZeroPoint = layer.outputZeroPoint;
    strideA = std::max(strideA, k);
    strideC = std::max(strideC, n);
  }
  const OitLayer& last = mlp.layers.back();
  const uint32_t tableAt = uint32_t(outParams.size());
  for (uint32_t i = 0; last.table && i != oit::kTableSize; i++) {
    outParams.push_back(last.table[i]);
  }
  outSharedMemory = oit::kCooperativeRows * roundUp(strideA, 16) +
                    oit::kCooperativeRows / tile.minSubgroupSize * tile.m * roundUp(strideC, 4) * uint32_t(sizeof(int32_t));
  return "const uint kDfaoitCooperativeRows = " + std::to_string(oit::kCooperativeRows) +
         ";\nconst uint kTileM = " + std::to_string(tile.m) + ";\nconst uint kTileN = " + std::to_string(tile.n) +
         ";\nconst uint kTileK = " + std::to_string(tile.k) + ";\nconst uint kStrideA = " + std::to_string(roundUp(strideA, 16)) +
         ";\nconst uint kStrideC = " + std::to_string(roundUp(strideC, 4)) +
         ";\nconst uint kNumLayers = " + std::to_string(mlp.layers.size()) +
         ";\nconst uint kPaddedInputs[] = " + list(paddedInputs, "uint") +
         ";\nconst uint kPaddedOutputs[] = " + list(paddedOutputs, "uint") + ";\nconst uint kOutputs[] = " + list(outputs, "uint") +
         ";\nconst int kOutputZeroPoints[] = " + list(zeroPoints, "int") + ";\nconst uint kWeightsAt[] = " + list(weightsAt, "uint") +
         ";\nconst uint kParamsAt[] = " + list(paramsAt, "uint") +
         ";\nconst uint kMinSubgroupSize = " + std::to_string(tile.minSubgroupSize) +
         ";\nconst uint kTableAt = " + std::to_string(tableAt) + ";\nconst bool kHasTable = " + (last.table ? "true" : "false") + ";\n";
}

struct GlassPushConstants {
  SceneRefs scene;
  uint64_t nearest = 0;
  uint64_t exposure = 0;
  uint32_t viewWidth = 0;
};
static_assert(offsetof(GlassPushConstants, viewWidth) == 80);

struct GlassSurfacePushConstants {
  uint64_t frame = 0;
  uint64_t vertices = 0;
};
static_assert(offsetof(GlassPushConstants, scene.vertices) == offsetof(GlassSurfacePushConstants, vertices));

struct OitResolvePushConstants {
  uint64_t nearest = 0;
  uint64_t weights = 0;
  uint64_t params = 0;
  uint64_t exposure = 0;
  uint32_t texSum = 0;
  uint32_t texAccumulated = 0;
  uint32_t texCount = 0;
  uint32_t texBackground = 0;
  uint32_t imageOut = 0;
  uint32_t viewWidth = 0;
  uint32_t viewHeight = 0;
  float hdrScale = 1.0f;
};
static_assert(sizeof(OitResolvePushConstants) == 64);

const char* kCodeGlassPush = R"(
layout(std430, buffer_reference) coherent buffer Keys {
  kKeyType keys[];
};

layout(std430, buffer_reference) readonly buffer Exposure {
  float exposure;
};

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  Keys nearest;
  Exposure exposure;
  uint viewWidth;
} pc;
)";

const char* kCodeGlassVS = R"(
layout (location=0) out vec3 v_Normal;
layout (location=1) out vec2 v_UV;
layout (location=2) out vec3 v_World;
layout (location=3) flat out uint v_Material;

vec3 decodeNormal(uint packed) {
  vec2 e = (vec2(float(packed & 0xffu), float((packed >> 8) & 0xffu)) - 127.5) / 127.5;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(n);
}

void main() {
  Vertex v = pc.vertices.v[gl_VertexIndex];
  vec3 world = vec3(v.x, v.y, v.z) * pc.frame.worldScale;
  gl_Position = pc.frame.viewProj * vec4(world, 1.0);
  v_Normal = decodeNormal(v.normalAndMaterial & 0xffffu);
  v_UV = unpackHalf2x16(v.uv);
  v_World = world;
  v_Material = v.normalAndMaterial >> 16;
}
)";

const char* kCodeGlassFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec2 v_UV;
layout (location=2) in vec3 v_World;
layout (location=3) flat in uint v_Material;

layout (location=0) out vec4 out_Sum;
layout (location=1) out vec4 out_Accumulated;
layout (location=2) out float out_Count;

const uint64_t kEmptyKey = 0xFFFFFFFFFFFFFFFFul;
const float kGlassScatter = 0.5;
const float kGlassRoughness = 0.08;
const float kGlassEdgePower = 2.0;
const float kGlassEdgeAlpha = 0.85;

void insertKey(vec4 color) {
  if (gl_HelperInvocation) {
    return;
  }
  uint first = (uint(gl_FragCoord.y) * pc.viewWidth + uint(gl_FragCoord.x)) * kDfaoitNumNearest;
  uint64_t key = (uint64_t(floatBitsToUint(gl_FragCoord.z)) << 32) | uint64_t(packUnorm4x8(color));
  if (key >= pc.nearest.keys[first + kDfaoitNumNearest - 1u]) {
    return;
  }
  for (uint slot = 0u; slot != kDfaoitNumNearest && key != kEmptyKey; slot++) {
    uint64_t previous = atomicMin(pc.nearest.keys[first + slot], key);
    key = previous > key ? previous : key;
  }
}

void main() {
  float baseAlpha = clamp(pc.params.m[v_Material].f0.w - 1.0, 0.0, 1.0);
  vec3 v = normalize(pc.frame.camera.xyz - v_World);
  vec3 n = normalize(v_Normal);
  n = gl_FrontFacing ? n : -n;
  float nDotV = max(dot(n, v), 1e-3);
  float fresnel = 0.04 + 0.96 * pow(1.0 - nDotV, 5.0);
  vec3 r = reflect(-v, n);
  vec3 irradiance = nlgIrradianceSky(pc.frame, v_World, n);
  vec3 reflection;
  float sunVisible;
  bool isSkyHit;
  if (!getTracedGlass(reflection, sunVisible, isSkyHit)) {
    reflection = getGlassFallback(v_World, n, r);
    sunVisible = getGlassSunFallback();
  }
  vec3 l = pc.frame.sunDirection.xyz;
  vec3 h = normalize(l + v);
  float nDotL = dot(n, l);
  vec3 highlight = vec3(0.0);
  if (nDotL > 0.0 && pc.frame.sunIlluminance.g > 0.0) {
    float a2 = kGlassRoughness * kGlassRoughness * kGlassRoughness * kGlassRoughness;
    float d = max(dot(n, h), 0.0);
    d = d * d * (a2 - 1.0) + 1.0;
    float ndf = a2 / (kPi * d * d);
    highlight = pc.frame.sunIlluminance.rgb * fresnel * ndf * 0.25 / max(nDotV, 0.05) * sunVisible;
  }
  highlight += lampHighlights(pc.lamps, pc.numLamps, v_World, n, v, kGlassRoughness, 0.04);
  float edge = pow(1.0 - nDotV, kGlassEdgePower);
  float alpha = clamp(fresnel + (1.0 - fresnel) * max(baseAlpha, kGlassEdgeAlpha * edge), 0.0, 0.98);
  vec3 radiance = fresnel * reflection + highlight + (1.0 - fresnel) * baseAlpha * kGlassScatter * irradiance / kPi;
  vec3 color = radiance / max(alpha, 1e-3) * pc.exposure.exposure;
  color = clamp(color / (1.0 + color), vec3(0.0), vec3(1.0));
  if (alpha < 1.0 / 255.0) {
    discard;
  }
  out_Sum = vec4(color, alpha);
  out_Accumulated = vec4(color * alpha, alpha);
  out_Count = 1.0;
  insertKey(vec4(color, alpha));
}
)";

const char* kCodeOitExtensions = R"(
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_cooperative_matrix : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
)";

const char* kCodeOitCommon = R"(

layout(std430, buffer_reference) readonly buffer Nearest {
  uint words[];
};

layout(std430, buffer_reference) readonly buffer CooperativeWeights {
  int8_t v[];
};

layout(std430, buffer_reference) readonly buffer CooperativeParams {
  int v[];
};

layout(std430, buffer_reference) readonly buffer OitExposure {
  float exposure;
};

layout(push_constant) uniform PushConstants {
  Nearest nearest;
  CooperativeWeights weights;
  CooperativeParams params;
  OitExposure exposure;
  uint texSum;
  uint texAccumulated;
  uint texCount;
  uint texBackground;
  uint imageOut;
  uint viewWidth;
  uint viewHeight;
  float hdrScale;
} pc;

struct Pixel {
  uint count;
  vec3 nearest;
  float attenuation;
  float transmittance;
  float inputs[kDfaoitNumInputs];
};

Pixel loadPixel(ivec2 coord) {
  vec4 sum = texelFetch(kTextures2D[pc.texSum], coord, 0);
  vec4 accumulated = texelFetch(kTextures2D[pc.texAccumulated], coord, 0);
  uint index = uint(coord.y) * pc.viewWidth + uint(coord.x);
  Pixel p;
  p.count = uint(texelFetch(kTextures2D[pc.texCount], coord, 0).r + 0.5);
  p.transmittance = accumulated.a;
  vec4 nearSum = vec4(0.0);
  vec3 exact = vec3(0.0);
  float alphas[kDfaoitNumNearest];
  p.attenuation = 1.0;
  for (uint i = 0u; i != kDfaoitNumNearest; i++) {
    vec4 f = p.count > i ? unpackUnorm4x8(pc.nearest.words[2u * kDfaoitNumNearest * index + 2u * i]) : vec4(0.0);
    exact += p.attenuation * f.a * f.rgb;
    p.attenuation *= 1.0 - f.a;
    nearSum += f;
    alphas[i] = f.a;
  }
  p.nearest = exact;
  vec4 average = p.count > kDfaoitNumNearest ? max(sum - nearSum, vec4(0.0)) / float(p.count - kDfaoitNumNearest) : vec4(0.0);
  vec3 squashed = accumulated.rgb / (1.0 + accumulated.rgb);
  p.inputs[0] = average.a;
  p.inputs[1] = average.r;
  p.inputs[2] = average.g;
  p.inputs[3] = average.b;
  p.inputs[4] = squashed.r;
  p.inputs[5] = squashed.g;
  p.inputs[6] = squashed.b;
  p.inputs[7] = p.nearest.r;
  p.inputs[8] = p.nearest.g;
  p.inputs[9] = p.nearest.b;
  for (uint i = 0u; i != kDfaoitNumNearest; i++) {
    p.inputs[10u + i] = alphas[i];
  }
  return p;
}

void storeResult(ivec2 coord, Pixel p, vec3 tail) {
  if (p.count == 0u) {
    imageStore(kTextures2DInOut[pc.imageOut], coord, texelFetch(kTextures2D[pc.texBackground], coord, 0));
    return;
  }
  float exposure = pc.exposure.exposure / pc.hdrScale;
  vec3 background = texelFetch(kTextures2D[pc.texBackground], coord, 0).rgb * exposure;
  vec3 color = p.nearest + p.attenuation * tail + p.transmittance * background / (1.0 + background);
  color = min(color, vec3(0.999));
  imageStore(kTextures2DInOut[pc.imageOut], coord, vec4(color / (1.0 - color) / exposure, 1.0));
}
)";

const char* kCodeOitAnalyticCS = R"(
layout (local_size_x = 16, local_size_y = 16) in;

void main() {
  ivec2 coord = ivec2(gl_GlobalInvocationID.xy);
  if (coord.x >= int(pc.viewWidth) || coord.y >= int(pc.viewHeight)) {
    return;
  }
  Pixel p = loadPixel(coord);
  vec3 tail = vec3(0.0);
  if (p.count > kDfaoitNumNearest) {
    float coverage = 1.0 - pow(1.0 - p.inputs[0], float(p.count - kDfaoitNumNearest));
    tail = coverage * vec3(p.inputs[1], p.inputs[2], p.inputs[3]);
  }
  storeResult(coord, p, tail);
}
)";

const char* kCodeOitCooperativeCS = R"(
layout (local_size_x = 256) in;

const uint kRows = kDfaoitCooperativeRows;

shared int8_t sA[kRows * kStrideA];
shared int sC[kRows / kMinSubgroupSize * kTileM * kStrideC];

int rescale(int value, int multiplier, int shift, int zeroPoint) {
  int hi;
  int lo;
  imulExtended(value, multiplier, hi, lo);
  uint carry;
  const uint low = uaddCarry(uint(lo), shift <= 32 ? 1u << (shift - 1) : 0u, carry);
  const int high = hi + int(carry) + (shift > 32 ? 1 << (shift - 33) : 0);
  int result;
  if (shift >= 32) {
    result = high >> (shift - 32);
  } else {
    const int top = high >> shift;
    const int bottom = int((low >> shift) | (uint(high) << (32 - shift)));
    result = top == (bottom >> 31) ? bottom : (high < 0 ? -1024 : 1024);
  }
  return clamp(clamp(result, -1024, 1024) + zeroPoint, -128, 127);
}

void storeOutput(uint row, uint column, int q, bool last) {
  sA[row * kStrideA + column] = int8_t(last && kHasTable ? pc.params.v[kTableAt + (uint(q + 128) & 255u)] : q);
}

void main() {
  const uint firstRow = gl_SubgroupID * gl_SubgroupSize;
  const uint row = firstRow + gl_SubgroupInvocationID;
  const uint tileC = gl_SubgroupID * kTileM * kStrideC;
  const ivec2 coord = ivec2(gl_WorkGroupID.xy * 16u + uvec2(row % 16u, row / 16u));
  const bool inside = coord.x < int(pc.viewWidth) && coord.y < int(pc.viewHeight);
  Pixel p;
  bool wanted = false;
  if (inside) {
    p = loadPixel(coord);
    wanted = p.count > kDfaoitNumNearest;
  }
  [[unroll]] for (uint i = 0u; i != kDfaoitNumInputs; i++) {
    sA[row * kStrideA + i] = wanted ? int8_t(clamp(int(round(p.inputs[i] * 255.0)) - 128, -128, 127)) : int8_t(0);
  }
  subgroupMemoryBarrierShared();
  subgroupBarrier();
  for (uint tileRow = firstRow; tileRow != firstRow + gl_SubgroupSize; tileRow += kTileM) {
    [[unroll]] for (uint layer = 0u; layer != kNumLayers; layer++) {
      const uint paddedOutputs = kPaddedOutputs[layer];
      [[unroll]] for (uint n = 0u; n != paddedOutputs; n += kTileN) {
        coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator> c =
            coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator>(0);
        [[unroll]] for (uint k = 0u; k != kPaddedInputs[layer]; k += kTileK) {
          coopmat<int8_t, gl_ScopeSubgroup, kTileM, kTileK, gl_MatrixUseA> a;
          coopMatLoad(a, sA, tileRow * kStrideA + k, kStrideA, gl_CooperativeMatrixLayoutRowMajor);
          coopmat<int8_t, gl_ScopeSubgroup, kTileK, kTileN, gl_MatrixUseB> b;
          coopMatLoad(b, pc.weights.v, kWeightsAt[layer] + k * paddedOutputs + n, paddedOutputs, gl_CooperativeMatrixLayoutRowMajor);
          c = coopMatMulAdd(a, b, c);
        }
        coopMatStore(c, sC, tileC + n, kStrideC, gl_CooperativeMatrixLayoutRowMajor);
      }
      subgroupMemoryBarrierShared();
      subgroupBarrier();
      const bool last = layer + 1u == kNumLayers;
      const uint outputs = kOutputs[layer];
      const uint params = kParamsAt[layer];
      const int zeroPoint = kOutputZeroPoints[layer];
      for (uint i = gl_SubgroupInvocationID; i < kTileM * outputs; i += gl_SubgroupSize) {
        const uint r = i / outputs;
        const uint o = i % outputs;
        const int acc = sC[tileC + r * kStrideC + o] + pc.params.v[params + o];
        storeOutput(tileRow + r,
                    o,
                    rescale(acc, pc.params.v[params + paddedOutputs + o], pc.params.v[params + 2u * paddedOutputs + o], zeroPoint),
                    last);
      }
      subgroupMemoryBarrierShared();
      subgroupBarrier();
    }
  }
  if (!inside) {
    return;
  }
  vec3 tail = vec3(0.0);
  if (wanted) {
    tail = (vec3(sA[row * kStrideA], sA[row * kStrideA + 1u], sA[row * kStrideA + 2u]) + 128.0) / 255.0;
  }
  storeResult(coord, p, tail);
}
)";

class Transparency {
 public:
  bool create(lvk::IContext* ctx, const std::vector<uint8_t>& blob, uint32_t width, uint32_t height, const LightGrid& grid) {
    const std::string prefixGraphics = grid.getShaderPrefix(ShaderPrefix_Graphics);
    const std::string prefixCompute = grid.getShaderPrefix(ShaderPrefix_Compute);
    width_ = width;
    height_ = height;
    if (blob.empty() || !parseOitMlp(blob, mlp_) || mlp_.layers.size() != 3 || mlp_.numInputs < 12 || mlp_.layers.back().numOutputs != 3) {
      return false;
    }
    blob_ = blob;
    if (!parseOitMlp(blob_, mlp_)) {
      return false;
    }
    uint32_t widestLayer = 0;
    for (const OitLayer& layer : mlp_.layers) {
      widestLayer = std::max(widestLayer, layer.numOutputs);
    }
    const lvk::CooperativeMatrixShape tile =
        lvk::getCooperativeMatrixShape(*ctx, lvk::Format_R_I8, lvk::Format_R_I8, lvk::Format_R_I32, widestLayer);
    std::vector<int8_t> weights;
    std::vector<int32_t> params;
    uint32_t sharedMemory = 0;
    const std::string cooperative = tile.m ? buildOitCooperative(mlp_, tile, weights, params, sharedMemory) : std::string();
    isNeural_ = tile.m && sharedMemory <= tile.maxSharedMemorySize;
    if (isNeural_) {
      bufWeights_ = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                       .storage = lvk::StorageType_Device,
                                       .size = weights.size(),
                                       .data = weights.data(),
                                       .debugName = "Buffer: DFAOIT weights"});
      bufParams_ = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                      .storage = lvk::StorageType_Device,
                                      .size = sizeof(int32_t) * params.size(),
                                      .data = params.data(),
                                      .debugName = "Buffer: DFAOIT parameters"});
    }
    const uint32_t numNearest = mlp_.numInputs - 10;
    const std::string constants = "const uint kDfaoitNumNearest = " + std::to_string(numNearest) +
                                  "u;\nconst uint kDfaoitNumInputs = " + std::to_string(mlp_.numInputs) + "u;\n";
    numNearest_ = numNearest;
    const std::string vs = prefixGraphics + "#define kKeyType uvec2\n" + kCodeGlassPush + kCodeGlassVS;
    const std::string fs =
        prefixGraphics + constants + "#define kKeyType uint64_t\n" + kCodeGlassPush + kCodeGridProbes + kCodeGlassTraced + kCodeGlassFS;
    const std::string resolve = kCodeOitExtensions + prefixCompute + constants + kCodeOitCommon +
                                (isNeural_ ? cooperative + kCodeOitCooperativeCS : std::string(kCodeOitAnalyticCS));
    smGlassVS_ = ctx->createShaderModule({vs.c_str(), lvk::Stage_Vert, "Shader Module: glass (vert)"});
    smGlassFS_ = ctx->createShaderModule({fs.c_str(), lvk::Stage_Frag, "Shader Module: glass DFAOIT features (frag)"});
    smResolve_ = ctx->createShaderModule({resolve.c_str(), lvk::Stage_Comp, "Shader Module: DFAOIT resolve (comp)"});
    const auto additive = [](lvk::Format format) -> lvk::ColorAttachment {
      return {
          .format = format,
          .blendEnabled = true,
          .srcRGBBlendFactor = lvk::BlendFactor_One,
          .srcAlphaBlendFactor = lvk::BlendFactor_One,
          .dstRGBBlendFactor = lvk::BlendFactor_One,
          .dstAlphaBlendFactor = lvk::BlendFactor_One,
      };
    };
    const lvk::ColorAttachment transmittance = {
        .format = oit::kFormatColor,
        .blendEnabled = true,
        .srcRGBBlendFactor = lvk::BlendFactor_One,
        .srcAlphaBlendFactor = lvk::BlendFactor_Zero,
        .dstRGBBlendFactor = lvk::BlendFactor_One,
        .dstAlphaBlendFactor = lvk::BlendFactor_OneMinusSrcAlpha,
    };
    pipelineGlass_ = ctx->createRenderPipeline({
        .smVert = smGlassVS_,
        .smFrag = smGlassFS_,
        .color = {additive(oit::kFormatColor), transmittance, additive(oit::kFormatCount)},
        .depthFormat = GBuffer::kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = "Pipeline: glass DFAOIT features",
    });
    pipelineResolve_ = ctx->createComputePipeline({.smComp = smResolve_, .debugName = "Pipeline: DFAOIT resolve"});
    for (uint32_t i = 0; i != kGlassLayers; i++) {
      pipelineSurface_[i] = createGlassSurfacePipeline(
          ctx, smGlassVS_, prefixGraphics + "#define kKeyType uvec2\n" + kCodeGlassPush, 2, i, smSurfaceFS_[i], "Pipeline: glass surfaces");
    }
    const auto target = [&](lvk::Format format, const char* name) {
      return ctx->createTexture({
          .format = format,
          .dimensions = {width, height, 1},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .debugName = name,
      });
    };
    texSum_ = target(oit::kFormatColor, "Texture: DFAOIT sum");
    texAccumulated_ = target(oit::kFormatColor, "Texture: DFAOIT accumulated");
    texCount_ = target(oit::kFormatCount, "Texture: DFAOIT count");
    texOut_ = ctx->createTexture({
        .format = lvk::Format_RGBA_F16,
        .dimensions = {width, height, 1},
        .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
        .debugName = "Texture: lit scene with glass",
    });
    bufNearest_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(uint64_t) * width * height * numNearest,
        .debugName = "Buffer: DFAOIT nearest fragments",
    });
    return pipelineGlass_.valid() && pipelineResolve_.valid() && pipelineSurface_[0].valid() && pipelineSurface_[1].valid();
  }

  bool isNeural() const {
    return isNeural_;
  }
  lvk::TextureHandle getOutput() const {
    return texOut_;
  }

  void drawGlassSurfaces(lvk::ICommandBuffer& buf,
                         const SceneRefs& scene,
                         lvk::BufferHandle indexBuffer,
                         uint32_t firstIndex,
                         uint32_t numIndices,
                         uint32_t layer) {
    if (!numIndices) {
      return;
    }
    buf.cmdBindRenderPipeline(pipelineSurface_[layer]);
    buf.cmdPushConstants(GlassSurfacePushConstants{.frame = scene.frame, .vertices = scene.vertices});
    buf.cmdBindIndexBuffer(indexBuffer, lvk::IndexFormat_UI32);
    buf.cmdDrawIndexed(numIndices, 1, firstIndex);
  }

  void render(lvk::IContext* ctx,
              lvk::ICommandBuffer& buf,
              const GBuffer& gbuffer,
              const SceneRefs& scene,
              lvk::BufferHandle indexBuffer,
              uint32_t firstIndex,
              uint32_t numIndices,
              lvk::TextureHandle background,
              const GlassReflections& glass,
              lvk::TextureHandle sunVisibility,
              float hdrScale) {
    lvk::TextureHandle glassTextures[kGlassSampledTextures];
    glass.getSampledTextures(sunVisibility, glassTextures);
    buf.cmdFillBuffer(bufNearest_, 0, sizeof(uint64_t) * width_ * height_ * numNearest_, 0xFFFFFFFFu);
    buf.cmdBeginRendering(
        {.color = {{.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}},
                   {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 1.0f}},
                   {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
         .depth = {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}},
        {.color = {{.texture = texSum_}, {.texture = texAccumulated_}, {.texture = texCount_}}, .depthStencil = {.texture = gbuffer.depth}},
        {.sampledImages = {glassTextures, kGlassSampledTextures}, .buffers = {bufNearest_}});
    buf.cmdBindViewport(gbuffer.getViewport());
    buf.cmdBindScissorRect(gbuffer.getScissor());
    buf.cmdBindRenderPipeline(pipelineGlass_);
    buf.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = false});
    buf.cmdPushConstants(GlassPushConstants{
        .scene = scene,
        .nearest = ctx->gpuAddress(bufNearest_),
        .exposure = ctx->gpuAddress(gbuffer.exposure),
        .viewWidth = width_,
    });
    buf.cmdBindIndexBuffer(indexBuffer, lvk::IndexFormat_UI32);
    if (numIndices) {
      buf.cmdDrawIndexed(numIndices, 1, firstIndex);
    }
    buf.cmdEndRendering();
    buf.cmdBindComputePipeline(pipelineResolve_);
    buf.cmdPushConstants(OitResolvePushConstants{
        .nearest = ctx->gpuAddress(bufNearest_),
        .weights = isNeural_ ? ctx->gpuAddress(bufWeights_) : 0,
        .params = isNeural_ ? ctx->gpuAddress(bufParams_) : 0,
        .exposure = ctx->gpuAddress(gbuffer.exposure),
        .texSum = texSum_.index(),
        .texAccumulated = texAccumulated_.index(),
        .texCount = texCount_.index(),
        .texBackground = background.index(),
        .imageOut = texOut_.index(),
        .viewWidth = width_,
        .viewHeight = height_,
        .hdrScale = hdrScale,
    });
    buf.cmdDispatch(
        {(width_ + 15) / 16, (height_ + 15) / 16, 1},
        {.sampledImages = {texSum_, texAccumulated_, texCount_, background}, .storageImages = {texOut_}, .buffers = {bufNearest_}});
  }

 private:
  std::vector<uint8_t> blob_;
  OitMlp mlp_;
  bool isNeural_ = false;
  uint32_t numNearest_ = 4;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  lvk::Holder<lvk::BufferHandle> bufWeights_;
  lvk::Holder<lvk::BufferHandle> bufParams_;
  lvk::Holder<lvk::BufferHandle> bufNearest_;
  lvk::Holder<lvk::TextureHandle> texSum_;
  lvk::Holder<lvk::TextureHandle> texAccumulated_;
  lvk::Holder<lvk::TextureHandle> texCount_;
  lvk::Holder<lvk::TextureHandle> texOut_;
  lvk::Holder<lvk::ShaderModuleHandle> smGlassVS_;
  lvk::Holder<lvk::ShaderModuleHandle> smGlassFS_;
  lvk::Holder<lvk::ShaderModuleHandle> smResolve_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineGlass_;
  lvk::Holder<lvk::ShaderModuleHandle> smSurfaceFS_[kGlassLayers];
  lvk::Holder<lvk::RenderPipelineHandle> pipelineSurface_[kGlassLayers];
  lvk::Holder<lvk::ComputePipelineHandle> pipelineResolve_;
};

} // namespace dawn
