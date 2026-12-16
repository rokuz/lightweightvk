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
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <lvk/HelpersVgf.h>
#include <lvk/LVK.h>

#define FFX_CPU 1
#include <neural-graphics-sdk/sdk/include/FidelityFX/gpu/nss/ffx_nss_resources.h>
#undef FFX_CPU

#include "../Bistro.h"
#include "../VulkanApp.h"

namespace dawn {

const char* kNssModelFile = "src/neural/nss/2_nss-960x540-v1_0_1.vgf";

// clang-format off

#define DAWN_NSS_CONFIG_GLSL R"(
#define FFX_GPU 1
#define FFX_GLSL 1
#define FFX_HALF 1

#define QUANTIZED 1
#define REVERSE_Z 0
#define NSS_SHADER_QUALITY_MODE 0
#define SCALE_PRESET_MODE NSS_SCALE_PRESET_X2
#define NSS_SUPPORT_TENSOR 0
#define NSS_BINDLESS 1
#define MANAGE_HISTORY 0
)"

const char* kCodeNssDepthScatter = DAWN_NSS_CONFIG_GLSL R"(

#define NSS_BIND_SRV_INPUT_DEPTH 1
#define NSS_BIND_SRV_INPUT_MOTION_VECTORS 2
#define NSS_BIND_UAV_DEPTH_TM1 3
#define NSS_BIND_CB_NSS 4

#include "ffx_nss_depth_scatter.h"

layout(local_size_x = FFX_NSS_THREAD_GROUP_WIDTH, local_size_y = FFX_NSS_THREAD_GROUP_HEIGHT, local_size_z = FFX_NSS_THREAD_GROUP_DEPTH) in;

void main() {
  DepthScatter(int32_t2(gl_GlobalInvocationID.xy));
}
)";

const char* kCodeNssPreprocess = DAWN_NSS_CONFIG_GLSL R"(

#define NSS_BIND_SRV_INPUT_COLOR_JITTERED 0
#define NSS_BIND_SRV_INPUT_DEPTH 1
#define NSS_BIND_SRV_INPUT_MOTION_VECTORS 2
#define NSS_BIND_SRV_HISTORY_UPSCALED_COLOR 3
#define NSS_BIND_SRV_FEEDBACK_TENSOR 4
#define NSS_BIND_SRV_INPUT_DEPTH_TM1 5
#define NSS_BIND_SRV_LUMA_DERIV_TM1 6
#define NSS_BIND_PREPROCESS_INPUT_TENSOR 8
#define NSS_BIND_UAV_LUMA_DERIV 9
#define NSS_BIND_UAV_NEAREST_DEPTH_COORD 10
#define NSS_BIND_CB_NSS 12

#define NSS_PREPROCESS 1

#include "ffx_nss_preprocess.h"

layout(local_size_x = FFX_NSS_THREAD_GROUP_WIDTH, local_size_y = FFX_NSS_THREAD_GROUP_HEIGHT, local_size_z = FFX_NSS_THREAD_GROUP_DEPTH) in;

void main() {
  Preprocess(int32_t2(gl_GlobalInvocationID.xy));
}
)";

const char* kCodeNssPostprocess = DAWN_NSS_CONFIG_GLSL R"(

#define NSS_BIND_SRV_INPUT_COLOR_JITTERED 0
#define NSS_BIND_SRV_INPUT_MOTION_VECTORS 1
#define NSS_BIND_SRV_HISTORY_UPSCALED_COLOR 2
#define NSS_BIND_KPN_TENSOR 3
#define NSS_BIND_SRV_FEEDBACK_TENSOR 4
#define NSS_BIND_SRV_NEAREST_DEPTH_COORD 5
#define NSS_BIND_UAV_UPSCALED_OUTPUT 7
#define NSS_BIND_CB_NSS 9

#define NSS_POSTPROCESS 1

#include "ffx_nss_postprocess.h"

layout(local_size_x = FFX_NSS_THREAD_GROUP_WIDTH, local_size_y = FFX_NSS_THREAD_GROUP_HEIGHT, local_size_z = FFX_NSS_THREAD_GROUP_DEPTH) in;

void main() {
  Postprocess(int32_t2(gl_GlobalInvocationID.xy));
}
)";

const char* kCodeNssFeedbackToTexture = DAWN_NSS_CONFIG_GLSL R"(
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 2, rgba8_snorm) uniform writeonly image2D kImagesRGBA8Snorm[];

layout(std430, buffer_reference) readonly buffer FeedbackTensor {
  i8vec4 texels[];
};

layout(push_constant) uniform PushConstants {
  FeedbackTensor tensor;
  uint image;
  uint width;
  uint height;
} pc;

void main() {
  const uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= pc.width || p.y >= pc.height) {
    return;
  }
  const vec4 snorm = max(vec4(pc.tensor.texels[p.y * pc.width + p.x]) / 127.0, vec4(-1.0));
  imageStore(kImagesRGBA8Snorm[pc.image], ivec2(p), snorm);
}
)";

const char* kCodeNssCooperativeExtensions = R"(
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
)";

const char* kCodeNssLayerCS = R"(
layout (local_size_x = 64) in;

layout(std430, buffer_reference) readonly buffer Words {
  uint v[];
};
layout(std430, buffer_reference) readonly buffer Weights {
  int8_t v[];
};
layout(std430, buffer_reference) writeonly buffer Activations {
  int8_t v[];
};
layout(std430, buffer_reference) readonly buffer Params {
  int v[];
};

layout(push_constant) uniform constants {
  Words source0;
  Words source1;
  Activations destination;
  Weights weights;
  Params params;
} pc;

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

void storeOutput(uint pixel, uint channel, int acc, int multiplier, int shift) {
  const int q = rescale(acc, multiplier, shift, kOutputZeroPoint);
  pc.destination.v[pixel * kOutputs + channel] = int8_t(kHasTable ? pc.params.v[kTableAt + (uint(q + 128) & 255u)] : q);
}

)";

const char* kCodeNssCooperativeCS = R"(
const uint kSpan = (kTileM - 1u) * kStride + kKernelWidth;
const uint kStagedRows = (kRows - 1u) * kStride + kKernelHeight;
const uint kStaged = kStagedRows * kSpan * kStagedChannels + kTileK;
const uint kRowStep = kStride * kSpan * kStagedChannels;
const uint kMaxSubgroups = 64u / kMinSubgroupSize;

shared int8_t sA[kMaxSubgroups * kStaged];
shared int sC[kMaxSubgroups * kTileM * kTileN];

void storeOutputs(uint firstPixel, uint ox0, uint n, uint cAt) {
  if (gl_SubgroupSize % kTileN == 0u) {
    const uint col = gl_SubgroupInvocationID % kTileN;
    const uint o = n + col;
    const int bias = pc.params.v[o];
    const int multiplier = pc.params.v[kPaddedOutputs + o];
    const int shift = pc.params.v[2u * kPaddedOutputs + o];
    for (uint r = gl_SubgroupInvocationID / kTileN; r < kTileM; r += gl_SubgroupSize / kTileN) {
      if (o < kOutputs && ox0 + r < kOutputWidth) {
        storeOutput(firstPixel + r, o, sC[cAt + r * kTileN + col] + bias, multiplier, shift);
      }
    }
  } else {
    for (uint i = gl_SubgroupInvocationID; i < kTileM * kTileN; i += gl_SubgroupSize) {
      const uint r = i / kTileN;
      const uint o = n + i % kTileN;
      if (o < kOutputs && ox0 + r < kOutputWidth) {
        storeOutput(firstPixel + r, o, sC[cAt + i] + pc.params.v[o], pc.params.v[kPaddedOutputs + o], pc.params.v[2u * kPaddedOutputs + o]);
      }
    }
  }
}

void main() {
  const uint tilesPerRow = (kOutputWidth + kTileM - 1u) / kTileM;
  const uint stagedAt = gl_SubgroupID * kStaged;
  const uint cAt = gl_SubgroupID * kTileM * kTileN;
  for (uint t = gl_SubgroupID; t < kTilesPerGroup; t += gl_NumSubgroups) {
    const uint tile = gl_WorkGroupID.x * kTilesPerGroup + t;
    const uint oy0 = tile / tilesPerRow * kRows;
    if (oy0 >= kOutputHeight) {
      break;
    }
    const uint ox0 = tile % tilesPerRow * kTileM;
    const int iy0 = int(oy0 * kStride) - kPadTop;
    const int ix0 = int(ox0 * kStride) - kPadLeft;
    for (uint w = gl_SubgroupInvocationID; w < kStagedRows * kSpan * (kChannels / 4u); w += gl_SubgroupSize) {
      const uint c4 = w % (kChannels / 4u);
      const uint pixel = w / (kChannels / 4u);
      const int iy = iy0 + int(pixel / kSpan);
      const int ix = ix0 + int(pixel % kSpan);
      uint word = kInputZeroPointWord;
      if (iy >= 0 && iy < int(kInputHeight) && ix >= 0 && ix < int(kInputWidth)) {
        const uint source = (uint(iy) >> kUpsample) * (kInputWidth >> kUpsample) + (uint(ix) >> kUpsample);
        word = c4 < kChannels0 / 4u ? pc.source0.v[source * (kChannels0 / 4u) + c4]
                                    : pc.source1.v[source * (kChannels1 / 4u) + c4 - kChannels0 / 4u];
      }
      const uint at = stagedAt + pixel * kStagedChannels + 4u * c4;
      [[unroll]] for (uint b = 0u; b != 4u; b++) {
        sA[at + b] = int8_t(bitfieldExtract(int(word), int(8u * b), 8));
      }
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    [[unroll]] for (uint n = 0u; n != kPaddedOutputs; n += kTileN) {
      coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator> c0 = coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator>(0);
      coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator> c1 = coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator>(0);
      coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator> c2 = coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator>(0);
      coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator> c3 = coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator>(0);
      [[unroll]] for (uint ky = 0u; ky != kKernelHeight; ky++) {
        [[unroll]] for (uint k = 0u; k != kRowK; k += kTileK) {
          coopmat<int8_t, gl_ScopeSubgroup, kTileK, kTileN, gl_MatrixUseB> b;
          coopMatLoad(b, pc.weights.v, (ky * kRowK + k) * kPaddedOutputs + n, kPaddedOutputs, gl_CooperativeMatrixLayoutRowMajor);
          const uint aAt = stagedAt + ky * kSpan * kStagedChannels + k;
          coopmat<int8_t, gl_ScopeSubgroup, kTileM, kTileK, gl_MatrixUseA> a;
          coopMatLoad(a, sA, aAt, kStride * kStagedChannels, gl_CooperativeMatrixLayoutRowMajor);
          c0 = coopMatMulAdd(a, b, c0);
          if (kRows > 1u) {
            coopMatLoad(a, sA, aAt + kRowStep, kStride * kStagedChannels, gl_CooperativeMatrixLayoutRowMajor);
            c1 = coopMatMulAdd(a, b, c1);
          }
          if (kRows > 2u) {
            coopMatLoad(a, sA, aAt + 2u * kRowStep, kStride * kStagedChannels, gl_CooperativeMatrixLayoutRowMajor);
            c2 = coopMatMulAdd(a, b, c2);
            coopMatLoad(a, sA, aAt + 3u * kRowStep, kStride * kStagedChannels, gl_CooperativeMatrixLayoutRowMajor);
            c3 = coopMatMulAdd(a, b, c3);
          }
        }
      }
      [[unroll]] for (uint row = 0u; row != kRows; row++) {
        if (oy0 + row >= kOutputHeight) {
          break;
        }
        if (row == 0u) {
          coopMatStore(c0, sC, cAt, kTileN, gl_CooperativeMatrixLayoutRowMajor);
        } else if (row == 1u) {
          coopMatStore(c1, sC, cAt, kTileN, gl_CooperativeMatrixLayoutRowMajor);
        } else if (row == 2u) {
          coopMatStore(c2, sC, cAt, kTileN, gl_CooperativeMatrixLayoutRowMajor);
        } else {
          coopMatStore(c3, sC, cAt, kTileN, gl_CooperativeMatrixLayoutRowMajor);
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        storeOutputs((oy0 + row) * kOutputWidth + ox0, ox0, n, cAt);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
      }
    }
  }
}
)";

const char* kCodeNssDirectCS = R"(
const uint kTaps = kKernelHeight * kKernelWidth;

shared int sW[kTaps * kChannels * kOutputs];

void main() {
  for (uint i = gl_LocalInvocationIndex; i < kTaps * kChannels * kOutputs; i += gl_WorkGroupSize.x) {
    sW[i] = int(pc.weights.v[i]);
  }
  barrier();
  const uint pixel = gl_GlobalInvocationID.x;
  if (pixel >= kOutputWidth * kOutputHeight) {
    return;
  }
  const int iy0 = int(pixel / kOutputWidth * kStride) - kPadTop;
  const int ix0 = int(pixel % kOutputWidth * kStride) - kPadLeft;
  int acc[kOutputs];
  [[unroll]] for (uint o = 0u; o != kOutputs; o++) {
    acc[o] = pc.params.v[o];
  }
  [[unroll]] for (uint tap = 0u; tap != kTaps; tap++) {
    const int iy = iy0 + int(tap / kKernelWidth);
    const int ix = ix0 + int(tap % kKernelWidth);
    const bool isInside = iy >= 0 && iy < int(kInputHeight) && ix >= 0 && ix < int(kInputWidth);
    const uint source = (uint(iy) >> kUpsample) * (kInputWidth >> kUpsample) + (uint(ix) >> kUpsample);
    [[unroll]] for (uint c4 = 0u; c4 != kChannels / 4u; c4++) {
      uint word = kInputZeroPointWord;
      if (isInside) {
        word = c4 < kChannels0 / 4u ? pc.source0.v[source * (kChannels0 / 4u) + c4]
                                    : pc.source1.v[source * (kChannels1 / 4u) + c4 - kChannels0 / 4u];
      }
      [[unroll]] for (uint b = 0u; b != 4u; b++) {
        const int x = bitfieldExtract(int(word), int(8u * b), 8);
        const uint w = (tap * kChannels + 4u * c4 + b) * kOutputs;
        [[unroll]] for (uint o = 0u; o != kOutputs; o++) {
          acc[o] += x * sW[w + o];
        }
      }
    }
  }
  [[unroll]] for (uint o = 0u; o != kOutputs; o++) {
    storeOutput(pixel, o, acc[o], pc.params.v[kPaddedOutputs + o], pc.params.v[2u * kPaddedOutputs + o]);
  }
}
)";

// clang-format on

struct NssConstants {
  float deviceToViewDepth[4];
  float jitterOffset[4];
  float jitterOffsetTm1[4];
  float scaleFactor[4];
  int32_t outputDims[2];
  int32_t inputDims[2];
  float invOutputDims[2];
  float invInputDims[2];
  int32_t depthTm1Size[2];
  float invDepthTm1Size[2];
  int32_t inputTensorSize[2];
  float inputTensorSizeRcp[2];
  int32_t kpnDimension[2];
  float motionVectorScale[2];
  float paddingScale[2];
  float depthClipRequiredSepScale;
  float depthClipPower;
  float kpnScale[2];
  int32_t debugViewMode;
  float notHistoryReset;
  float exposure[2];
  int32_t indexModulo[2];
  int32_t reducedInputModulo[2];
  int32_t lutOffset[2];
};

static_assert(sizeof(NssConstants) == 208);

struct NssPushConstants {
  uint64_t constants;
  uint32_t samplerPoint;
  uint32_t samplerLinear;
  uint32_t texColor;
  uint32_t texDepth;
  uint32_t texMotion;
  uint32_t texHistory;
  uint32_t texFeedback;
  uint32_t texLumaDerivTm1;
  uint32_t texDepthTm1;
  uint32_t texNearestDepthCoord;
  uint32_t imgDepthTm1;
  uint32_t imgLumaDeriv;
  uint32_t imgNearestDepthCoord;
  uint32_t imgOutput;
  uint64_t tensorInput;
  uint64_t tensorKpn;
};

struct NssCooperativePushConstants {
  uint64_t source0;
  uint64_t source1;
  uint64_t destination;
  uint64_t weights;
  uint64_t params;
};

struct NssCamera {
  float nearPlane = 0.0f;
  float farPlane = 0.0f;
  float fovY = 0.0f;
};

struct NssFrame {
  lvk::TextureHandle color;
  lvk::TextureHandle depth;
  lvk::TextureHandle motion;
  glm::vec2 jitter = glm::vec2(0.0f);
  NssCamera camera;
  bool reset = false;
};

struct NssFeedbackPushConstants {
  uint64_t tensor;
  uint32_t image;
  uint32_t width;
  uint32_t height;
};
static_assert(offsetof(NssFeedbackPushConstants, height) == 16);

class NeuralSuperSampling {
 public:
  enum {
    kAlignment = FFX_NSS_RESOURCE_ALIGNMENT,
    kThreadGroup = FFX_NSS_THREAD_GROUP_WIDTH,
    kKpnChannels = 36,
    kInputChannels = 12,
    kFeedbackChannels = 4,
    kJitterPhaseCount = 8 * 2 * 2,
    kCooperativeTilesPerGroup = 4,
    kCooperativeMaxMultiRowTile = 16 * 16,
  };
  static_assert(FFX_NSS_THREAD_GROUP_WIDTH == FFX_NSS_THREAD_GROUP_HEIGHT);

  static glm::vec2 getJitter(uint32_t frame) {
    const int32_t index = int32_t(frame % kJitterPhaseCount) + 1;
    return glm::vec2(halton(index, 2) - 0.5f, halton(index, 3) - 0.5f);
  }

  bool init(lvk::IContext* ctx, const VulkanApp& app, uint32_t renderWidth, uint32_t renderHeight, bool preferCooperative) {
    ctx_ = ctx;
    app_ = &app;
    const std::filesystem::path sdk =
        std::filesystem::path(app.folderThirdParty_) / "neural-graphics-sdk" / "sdk" / "include" / "FidelityFX" / "gpu";
    shaderFolders_ = {(sdk / "").string(), (sdk / "nss" / "").string()};
    renderWidth_ = renderWidth;
    renderHeight_ = renderHeight;
    outputWidth_ = 2 * renderWidth;
    outputHeight_ = 2 * renderHeight;
    graphWidth_ = (renderWidth + kAlignment - 1) / kAlignment * kAlignment;
    graphHeight_ = (renderHeight + kAlignment - 1) / kAlignment * kAlignment;
    kpnWidth_ = graphWidth_ / 4;
    kpnHeight_ = graphHeight_ / 4;
    depthTm1Width_ = renderWidth / 2;
    depthTm1Height_ = renderHeight / 2;

    lvk::VgfModel vgf;
    const std::vector<uint8_t> blobVGF = app.loadFile((app.folderContentRoot_ + kNssModelFile).c_str());
    if (blobVGF.empty() || !vgf.load(blobVGF.data(), blobVGF.size())) {
      LLOGW("NSS: cannot load `%s`\n", kNssModelFile);
      return false;
    }
    const bool isInt8 = vgf.getNumInputs() == 1 && vgf.getNumOutputs() == 2 && vgf.getInput(0).format == lvk::Format_R_I8 &&
                        vgf.getOutput(0).format == lvk::Format_R_I8 && vgf.getOutput(1).format == lvk::Format_R_I8;
    std::vector<uint32_t> spirv;
    glm::ivec4 outputShapes[2] = {};
    const glm::ivec4 shapeInput(1, graphHeight_, graphWidth_, kInputChannels);
    if (!isInt8 ||
        !reshapeGraph((const uint32_t*)vgf.getSpirv(), uint32_t(vgf.getSpirvSize() / sizeof(uint32_t)), shapeInput, spirv, outputShapes)) {
      LLOGW("NSS: cannot reshape the graph for %ux%u\n", graphWidth_, graphHeight_);
      return false;
    }
    const int64_t dimsInput[] = {1, graphHeight_, graphWidth_, kInputChannels};
    const int64_t dimsKpn[] = {1, kpnHeight_, kpnWidth_, kKpnChannels};
    const int64_t dimsFeedback[] = {1, graphHeight_, graphWidth_, kFeedbackChannels};
    const glm::ivec4 shapeKpn(1, kpnHeight_, kpnWidth_, kKpnChannels);
    const glm::ivec4 shapeFeedback(1, graphHeight_, graphWidth_, kFeedbackChannels);
    const uint32_t indexKpn = outputShapes[0] == shapeKpn ? 0 : 1;
    const uint32_t indexFeedback = 1 - indexKpn;
    if (outputShapes[indexKpn] != shapeKpn || outputShapes[indexFeedback] != shapeFeedback) {
      LLOGW("NSS: unexpected graph interface\n");
      return false;
    }

    const auto tensorDesc = [](const int64_t (&dims)[4]) -> lvk::TensorDesc {
      return {
          .format = lvk::Format_R_I8,
          .rank = 4,
          .dimensions = {dims[0], dims[1], dims[2], dims[3]},
          .usage = lvk::TensorUsageBits_DataGraph,
      };
    };
    const auto tensorBuffer = [ctx, &tensorDesc](const int64_t (&dims)[4], const char* debugName) -> lvk::Holder<lvk::BufferHandle> {
      return ctx->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = ctx->getTensorBufferSize(tensorDesc(dims)),
          .debugName = debugName,
      });
    };
    bufTensorInput_ = tensorBuffer(dimsInput, "NSS: input tensor");
    bufTensorKpn_ = tensorBuffer(dimsKpn, "NSS: KPN coefficients");
    bufTensorFeedback_ = tensorBuffer(dimsFeedback, "NSS: temporal feedback");

    const lvk::CooperativeMatrixShape tile =
        lvk::getCooperativeMatrixShape(*ctx, lvk::Format_R_I8, lvk::Format_R_I8, lvk::Format_R_I32, 16);
    std::vector<CooperativeLayer> layers;
    std::vector<glm::ivec4> activations;
    uint32_t cooperativeOutputs[2] = {};
    const bool isComputable = tile.m && buildCooperativeLayers(spirv, vgf.getConstants(), layers, activations, cooperativeOutputs);
    uint32_t sharedMemory = 0;
    for (const CooperativeLayer& layer : layers) {
      sharedMemory = std::max(sharedMemory, getCooperativeSharedMemory(layer, tile, 1));
    }
    const bool isCooperative = isComputable && sharedMemory <= tile.maxSharedMemorySize && activations[0] == shapeInput &&
                               activations[cooperativeOutputs[indexKpn]] == shapeKpn &&
                               activations[cooperativeOutputs[indexFeedback]] == shapeFeedback;

    const bool hasTensors = ctx->supportsTensorsARM() && ctx->supportsDataGraphARM();
    lvk::Result result;
    bool tensorsReady = hasTensors;
    if (tensorsReady) {
      tensorInput_ = ctx->createTensorBufferAliasing(bufTensorInput_, 0, tensorDesc(dimsInput), "NSS: input tensor", &result);
      tensorsReady = result.isOk();
    }
    if (tensorsReady) {
      tensorKpn_ = ctx->createTensorBufferAliasing(bufTensorKpn_, 0, tensorDesc(dimsKpn), "NSS: KPN coefficients", &result);
      tensorsReady = result.isOk();
    }
    feedbackAliasing_ = tensorsReady && !preferCooperative &&
                        (ctx->getTensorFormatSupport(lvk::Format_R_I8, lvk::TensorTiling_Optimal) & lvk::TensorUsageBits_ImageAliasing);
    if (feedbackAliasing_) {
      texFeedback_ = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_SN8,
          .dimensions = {graphWidth_, graphHeight_},
          .usage = lvk::TextureUsageFlags(lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_TensorAliasing |
                                          (isCooperative ? lvk::TextureUsageBits_Storage : 0)),
          .debugName = "NSS: temporal feedback (texture)",
      });
      tensorFeedback_ = ctx->createTensorTextureAliasing(texFeedback_, tensorDesc(dimsFeedback), "NSS: temporal feedback", &result);
      feedbackAliasing_ = result.isOk();
      if (!feedbackAliasing_) {
        texFeedback_ = nullptr;
      }
    }
    if (!feedbackAliasing_) {
      if (tensorsReady) {
        tensorFeedback_ =
            ctx->createTensorBufferAliasing(bufTensorFeedback_, 0, tensorDesc(dimsFeedback), "NSS: temporal feedback", &result);
        tensorsReady = result.isOk();
      }
      texFeedback_ = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_SN8,
          .dimensions = {graphWidth_, graphHeight_},
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
          .debugName = "NSS: temporal feedback (texture)",
      });
    }

    for (uint32_t i = 0; i != 2; i++) {
      texLumaDeriv_[i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_SN8,
          .dimensions = {graphWidth_, graphHeight_},
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
          .debugName = "NSS: luma derivative",
      });
      texOutput_[i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_F16,
          .dimensions = {outputWidth_, outputHeight_},
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
          .debugName = "NSS: upscaled output",
      });
    }
    texNearestDepthCoord_ = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_R_UN8,
        .dimensions = {graphWidth_, graphHeight_},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
        .debugName = "NSS: nearest depth coord",
    });
    texDepthTm1_ = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_R_UI32,
        .dimensions = {depthTm1Width_, depthTm1Height_},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
        .debugName = "NSS: reconstructed previous depth",
    });
    samplerPoint_ = ctx->createSampler({
        .minFilter = lvk::SamplerFilter_Nearest,
        .magFilter = lvk::SamplerFilter_Nearest,
        .wrapU = lvk::SamplerWrap_Clamp,
        .wrapV = lvk::SamplerWrap_Clamp,
        .debugName = "NSS: point clamp",
    });
    samplerLinear_ = ctx->createSampler({
        .minFilter = lvk::SamplerFilter_Linear,
        .magFilter = lvk::SamplerFilter_Linear,
        .wrapU = lvk::SamplerWrap_Clamp,
        .wrapV = lvk::SamplerWrap_Clamp,
        .debugName = "NSS: linear clamp",
    });
    bufConstants_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(NssConstants),
        .debugName = "NSS: constants",
    });

    struct ComputePass {
      const char* code;
      lvk::Holder<lvk::ShaderModuleHandle>* sm;
      lvk::Holder<lvk::ComputePipelineHandle>* pipeline;
      const char* debugName;
    };
    const ComputePass passes[] = {
        {kCodeNssDepthScatter, &smDepthScatter_, &pipelineDepthScatter_, "NSS: depth scatter"},
        {kCodeNssPreprocess, &smPreprocess_, &pipelinePreprocess_, "NSS: preprocess"},
        {kCodeNssPostprocess, &smPostprocess_, &pipelinePostprocess_, "NSS: postprocess"},
        {kCodeNssFeedbackToTexture, &smFeedbackToTexture_, &pipelineFeedbackToTexture_, "NSS: feedback to texture"},
    };
    for (const ComputePass& pass : passes) {
      std::vector<std::string> included;
      bool ok = true;
      const std::string source = expandIncludes(pass.code, included, ok);
      if (!ok || source.empty()) {
        return false;
      }
      lvk::ShaderModuleDesc desc(source.c_str(), lvk::Stage_Comp, pass.debugName);
      desc.optimizeSPIRV = false;
      *pass.sm = ctx->createShaderModule(desc);
      if (pass.sm->empty()) {
        LLOGW("NSS: cannot compile `%s`\n", pass.debugName);
        return false;
      }
      *pass.pipeline = ctx->createComputePipeline({.smComp = *pass.sm, .debugName = pass.debugName});
    }

    bool graphReady = false;
    if (tensorsReady && !preferCooperative) {
      graphInputs_[0] = tensorInput_;
      graphOutputs_[indexKpn] = tensorKpn_;
      graphOutputs_[indexFeedback] = tensorFeedback_;
      const lvk::Holder<lvk::ShaderModuleHandle> smGraph =
          ctx->createShaderModule({spirv.data(), spirv.size() * sizeof(uint32_t), lvk::Stage_DataGraph, "NSS: data graph"});
      const lvk::TensorDesc boundInputs[] = {ctx->getTensorDesc(graphInputs_[0])};
      const lvk::TensorDesc boundOutputs[] = {ctx->getTensorDesc(graphOutputs_[0]), ctx->getTensorDesc(graphOutputs_[1])};
      pipelineGraph_ = ctx->createDataGraphPipeline(
          {
              .smGraph = smGraph,
              .entryPoint = vgf.getEntryPoint(),
              .inputs = {boundInputs, 1},
              .outputs = {boundOutputs, 2},
              .constants = vgf.getConstants(),
              .debugName = "NSS: data graph",
          },
          &result);
      graphReady = result.isOk();
    }

    bool cooperativeReady = false;
    if (!graphReady && isCooperative) {
      activationBuffers_.assign(activations.size(), {});
      activationBuffers_[0] = bufTensorInput_;
      activationBuffers_[cooperativeOutputs[indexKpn]] = bufTensorKpn_;
      activationBuffers_[cooperativeOutputs[indexFeedback]] = bufTensorFeedback_;
      for (uint32_t i = 1; i != activations.size(); i++) {
        if (activationBuffers_[i].valid()) {
          continue;
        }
        const glm::ivec4 shape = activations[i];
        cooperativeActivations_.push_back(ctx->createBuffer({
            .usage = lvk::BufferUsageBits_Storage,
            .storage = lvk::StorageType_Device,
            .size = size_t(shape.x) * shape.y * shape.z * shape.w,
            .debugName = "NSS: activation",
        }));
        activationBuffers_[i] = cooperativeActivations_.back();
      }
      std::vector<int8_t> weights;
      std::vector<int32_t> params;
      for (const CooperativeLayer& layer : layers) {
        const size_t weightsAt = weights.size();
        const size_t paramsAt = sizeof(int32_t) * params.size();
        const bool isMostlyPadding = uint32_t(layer.kernelShape.x) * 4 <= tile.n;
        const bool isDirect = isMostlyPadding && tile.m * tile.n > kCooperativeMaxMultiRowTile;
        const std::string code = kCodeNssCooperativeExtensions + buildCooperativeLayer(layer, tile, isDirect, weights, params) +
                                 kCodeNssLayerCS + (isDirect ? kCodeNssDirectCS : kCodeNssCooperativeCS);
        const uint32_t rows = getCooperativeRows(layer, tile);
        const uint32_t pixels = uint32_t(layer.outputShape.z * layer.outputShape.y);
        const uint32_t tiles = uint32_t(layer.outputShape.z + tile.m - 1) / tile.m * ((uint32_t(layer.outputShape.y) + rows - 1) / rows);
        CooperativeDispatch dispatch = {
            .sm = ctx->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: NSS cooperative matrices (comp)"}),
            .sources = {layer.sources[0], layer.sources[1]},
            .output = layer.output,
            .groups = isDirect ? (pixels + 63) / 64 : (tiles + kCooperativeTilesPerGroup - 1) / kCooperativeTilesPerGroup,
            .weightsAt = weightsAt,
            .paramsAt = paramsAt,
        };
        dispatch.pipeline = ctx->createComputePipeline({.smComp = dispatch.sm, .debugName = "NSS: cooperative matrices"});
        cooperativeDispatches_.push_back(std::move(dispatch));
      }
      cooperativeWeights_ = ctx->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = weights.size(),
          .data = weights.data(),
          .debugName = "NSS: cooperative matrix weights",
      });
      cooperativeParams_ = ctx->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = sizeof(int32_t) * params.size(),
          .data = params.data(),
          .debugName = "NSS: cooperative matrix parameters",
      });
      cooperativeReady = true;
    }

    isGraph_ = graphReady;
    if (!graphReady && !cooperativeReady) {
      LLOGW("NSS: neither VK_ARM_data_graph nor int8 VK_KHR_cooperative_matrix can run the network\n");
      return false;
    }
    LLOGL("NSS: %ux%u -> %ux%u, %s\n",
          renderWidth_,
          renderHeight_,
          outputWidth_,
          outputHeight_,
          graphReady ? "data graph" : "int8 cooperative matrices");
    return true;
  }

  lvk::TextureHandle getOutput() const {
    return texOutput_[frameIndex_ & 1];
  }
  uint32_t getOutputWidth() const {
    return outputWidth_;
  }
  uint32_t getOutputHeight() const {
    return outputHeight_;
  }

  void dispatch(lvk::ICommandBuffer& buffer, const NssFrame& frame) {
    frameIndex_++;
    const bool reset = frame.reset || !hasHistory_;
    hasHistory_ = true;
    const glm::vec2 jitterPrev = reset ? frame.jitter : jitterPrev_;
    jitterPrev_ = frame.jitter;

    const NssConstants constants = makeConstants(frame, jitterPrev, reset);
    buffer.cmdUpdateBuffer(bufConstants_, 0, sizeof(constants), &constants);

    const lvk::TextureHandle lumaDerivTm1 = texLumaDeriv_[(frameIndex_ + 1) & 1];
    const lvk::TextureHandle lumaDeriv = texLumaDeriv_[frameIndex_ & 1];
    const lvk::TextureHandle texHistory = texOutput_[(frameIndex_ + 1) & 1];
    const lvk::TextureHandle texOut = texOutput_[frameIndex_ & 1];

    if (reset) {
      const lvk::TextureHandle clearTargets[] = {
          texLumaDeriv_[0], texLumaDeriv_[1], texNearestDepthCoord_, texOutput_[0], texOutput_[1], texFeedback_};
      for (const lvk::TextureHandle tex : clearTargets) {
        buffer.cmdClearColorImage(tex, {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}});
      }
    }

    const NssPushConstants pc = {
        .constants = ctx_->gpuAddress(bufConstants_),
        .samplerPoint = samplerPoint_.index(),
        .samplerLinear = samplerLinear_.index(),
        .texColor = frame.color.index(),
        .texDepth = frame.depth.index(),
        .texMotion = frame.motion.index(),
        .texHistory = texHistory.index(),
        .texFeedback = texFeedback_.index(),
        .texLumaDerivTm1 = lumaDerivTm1.index(),
        .texDepthTm1 = texDepthTm1_.index(),
        .texNearestDepthCoord = texNearestDepthCoord_.index(),
        .imgDepthTm1 = texDepthTm1_.index(),
        .imgLumaDeriv = lumaDeriv.index(),
        .imgNearestDepthCoord = texNearestDepthCoord_.index(),
        .imgOutput = texOut.index(),
        .tensorInput = ctx_->gpuAddress(bufTensorInput_),
        .tensorKpn = ctx_->gpuAddress(bufTensorKpn_),
    };
    const auto groups = [](uint32_t size) -> uint32_t { return (size + kThreadGroup - 1) / kThreadGroup; };

    buffer.cmdPushDebugGroupLabel("NSS", 0xff0000ff);
    buffer.cmdClearColorImage(texDepthTm1_, {.uint32 = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff}});
    buffer.cmdBindComputePipeline(pipelineDepthScatter_);
    buffer.cmdPushConstants(pc);
    buffer.cmdDispatch({groups(depthTm1Width_), groups(depthTm1Height_), 1},
                       {
                           .sampledImages = {frame.depth, frame.motion},
                           .storageImages = {texDepthTm1_},
                           .buffers = {bufConstants_},
                       });

    lvk::TensorHandle tensorsInput[] = {tensorInput_};
    lvk::TensorHandle tensorsOutput[] = {tensorKpn_, tensorFeedback_};
    lvk::TensorHandle tensorsFeedback[] = {tensorFeedback_};

    buffer.cmdBindComputePipeline(pipelinePreprocess_);
    buffer.cmdPushConstants(pc);
    buffer.cmdDispatch({groups(graphWidth_), groups(graphHeight_), 1},
                       {
                           .sampledImages = {frame.color, frame.depth, frame.motion, texHistory, texFeedback_, lumaDerivTm1, texDepthTm1_},
                           .storageImages = {lumaDeriv, texNearestDepthCoord_},
                           .buffers = {bufConstants_, bufTensorInput_},
                           .tensors = {tensorsInput, isGraph_ ? 1u : 0u},
                       });

    if (isGraph_) {
      buffer.cmdDispatchDataGraph(pipelineGraph_, graphInputs_, graphOutputs_);
    } else {
      for (const CooperativeDispatch& layer : cooperativeDispatches_) {
        const lvk::BufferHandle source0 = activationBuffers_[layer.sources[0]];
        const lvk::BufferHandle source1 = activationBuffers_[layer.sources[1]];
        const lvk::BufferHandle destination = activationBuffers_[layer.output];
        buffer.cmdBindComputePipeline(layer.pipeline);
        buffer.cmdPushConstants(NssCooperativePushConstants{
            .source0 = ctx_->gpuAddress(source0),
            .source1 = ctx_->gpuAddress(source1),
            .destination = ctx_->gpuAddress(destination),
            .weights = ctx_->gpuAddress(cooperativeWeights_, layer.weightsAt),
            .params = ctx_->gpuAddress(cooperativeParams_, layer.paramsAt),
        });
        buffer.cmdDispatch({layer.groups, 1, 1}, {.buffers = {source0, source1, destination}});
      }
    }

    if (!isGraph_ || !feedbackAliasing_) {
      buffer.cmdBindComputePipeline(pipelineFeedbackToTexture_);
      const NssFeedbackPushConstants pcFeedback = {
          .tensor = ctx_->gpuAddress(bufTensorFeedback_),
          .image = texFeedback_.index(),
          .width = graphWidth_,
          .height = graphHeight_,
      };
      buffer.cmdPushConstants(pcFeedback);
      buffer.cmdDispatch({groups(graphWidth_), groups(graphHeight_), 1},
                         {
                             .storageImages = {texFeedback_},
                             .buffers = {bufTensorFeedback_},
                             .tensors = {tensorsFeedback, isGraph_ ? 1u : 0u},
                         });
    }

    buffer.cmdBindComputePipeline(pipelinePostprocess_);
    buffer.cmdPushConstants(pc);
    buffer.cmdDispatch({groups(outputWidth_), groups(outputHeight_), 1},
                       {
                           .sampledImages = {frame.color, frame.motion, texHistory, texFeedback_, texNearestDepthCoord_},
                           .storageImages = {texOut},
                           .buffers = {bufConstants_, bufTensorKpn_},
                           .tensors = {tensorsOutput, isGraph_ ? 2u : 0u},
                       });
    buffer.cmdPopDebugGroupLabel();
  }

 private:
  struct CooperativeLayer {
    uint32_t sources[2] = {};
    uint32_t sourceChannels[2] = {};
    bool upsample = false;
    glm::ivec4 inputShape = glm::ivec4(0);
    glm::ivec4 outputShape = glm::ivec4(0);
    glm::ivec4 kernelShape = glm::ivec4(0);
    uint32_t stride = 0;
    int32_t padTop = 0;
    int32_t padLeft = 0;
    int32_t inputZeroPoint = 0;
    int32_t outputZeroPoint = 0;
    std::vector<int32_t> weights;
    std::vector<int32_t> biases;
    std::vector<int32_t> multipliers;
    std::vector<int32_t> shifts;
    std::vector<int32_t> table;
    uint32_t output = 0;
  };

  struct CooperativeDispatch {
    lvk::Holder<lvk::ShaderModuleHandle> sm;
    lvk::Holder<lvk::ComputePipelineHandle> pipeline;
    uint32_t sources[2] = {};
    uint32_t output = 0;
    uint32_t groups = 0;
    size_t weightsAt = 0;
    size_t paramsAt = 0;
  };

  static float halton(int32_t index, int32_t base) {
    float f = 1.0f;
    float result = 0.0f;
    for (int32_t i = index; i > 0; i /= base) {
      f /= float(base);
      result += f * float(i % base);
    }
    return result;
  }

  std::string loadShaderWithIncludes(const std::string& fileName, std::vector<std::string>& included, bool& ok) const {
    included.push_back(std::filesystem::path(fileName).filename().string());
    std::vector<uint8_t> blob;
    for (const std::string& root : shaderFolders_) {
      blob = app_->loadFile((root + fileName).c_str());
      if (!blob.empty()) {
        break;
      }
    }
    if (blob.empty()) {
      LLOGW("NSS: cannot open shader `%s`\n", fileName.c_str());
      ok = false;
      return {};
    }
    return expandIncludes(std::string(blob.begin(), blob.end()), included, ok);
  }

  std::string expandIncludes(const std::string& text, std::vector<std::string>& included, bool& ok) const {
    std::string result;
    size_t lineStart = 0;
    while (lineStart <= text.size()) {
      size_t lineEnd = text.find('\n', lineStart);
      if (lineEnd == std::string::npos) {
        lineEnd = text.size();
      }
      std::string line = text.substr(lineStart, lineEnd - lineStart);
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      lineStart = lineEnd + 1;
      const size_t pos = line.find("#include \"");
      if (pos != std::string::npos && line.find_first_not_of(" \t") == pos) {
        const size_t start = pos + strlen("#include \"");
        const size_t end = line.find('"', start);
        const std::string includeName = line.substr(start, end - start);
        const std::string includeFileName = std::filesystem::path(includeName).filename().string();
        if (std::find(included.begin(), included.end(), includeFileName) == included.end()) {
          result += loadShaderWithIncludes(includeName, included, ok);
        }
        continue;
      }
      result += line;
      result += '\n';
    }
    return result;
  }

  static bool reshapeGraph(const uint32_t* words,
                           uint32_t numWords,
                           const glm::ivec4& inputShape,
                           std::vector<uint32_t>& outWords,
                           glm::ivec4 (&outShapes)[2]) {
    enum {
      SpvOpExtInst = 12,
      SpvOpTypeInt = 21,
      SpvOpConstant = 43,
      SpvOpConstantComposite = 44,
      SpvOpConstantNull = 46,
      SpvOpTypeTensorARM = 4163,
      SpvOpGraphConstantARM = 4181,
      SpvOpGraphInputARM = 4184,
      SpvOpGraphSetOutputARM = 4185,
      SpvOpConstantCompositeReplicateEXT = 4461,
      TOSA_CONV2D = 2,
      TOSA_TABLE = 30,
      TOSA_CONCAT = 54,
      TOSA_RESIZE = 63,
      TOSA_RESCALE = 65,
    };
    if (numWords < 5) {
      return false;
    }
    const uint32_t bound = words[3];
    std::vector<uint32_t> definitions(bound, 0);
    std::vector<glm::ivec4> shapes(bound, glm::ivec4(0));
    uint32_t typeUint = 0;
    uint32_t endOfTypeUint = 0;
    uint32_t outputs[2] = {};

    const auto opcode = [&](uint32_t id) -> uint32_t { return words[definitions[id]] & 0xFFFF; };
    const auto value = [&](uint32_t id, uint32_t i) -> int32_t {
      const uint32_t offset = definitions[id];
      const uint32_t scalar = opcode(id) == SpvOpConstantComposite               ? words[offset + 3 + i]
                              : opcode(id) == SpvOpConstantCompositeReplicateEXT ? words[offset + 3]
                                                                                 : id;
      return opcode(id) == SpvOpConstantNull ? 0 : int32_t(words[definitions[scalar] + 3]);
    };
    const auto shapeOfType = [&](uint32_t type) -> glm::ivec4 {
      const uint32_t shape = words[definitions[type] + 4];
      return glm::ivec4(value(shape, 0), value(shape, 1), value(shape, 2), value(shape, 3));
    };

    for (uint32_t offset = 5; offset < numWords;) {
      const uint32_t length = words[offset] >> 16;
      const uint32_t op = words[offset] & 0xFFFF;
      if (!length || offset + length > numWords) {
        return false;
      }
      const bool isType = op == SpvOpTypeInt || op == SpvOpTypeTensorARM;
      const bool isValue = op == SpvOpConstant || op == SpvOpConstantComposite || op == SpvOpConstantNull ||
                           op == SpvOpConstantCompositeReplicateEXT || op == SpvOpGraphConstantARM || op == SpvOpGraphInputARM ||
                           op == SpvOpExtInst;
      const uint32_t id = isType ? words[offset + 1] : isValue ? words[offset + 2] : 0;
      if ((isType || isValue) && (!id || id >= bound)) {
        return false;
      }
      definitions[id] = isType || isValue ? offset : 0;
      if (op == SpvOpTypeInt && words[offset + 2] == 32 && !words[offset + 3]) {
        typeUint = id;
        endOfTypeUint = offset + length;
      }
      if (op == SpvOpGraphInputARM) {
        shapes[id] = inputShape;
      }
      if (op == SpvOpGraphSetOutputARM) {
        const int32_t index = value(words[offset + 2], 0);
        if (index < 0 || index > 1) {
          return false;
        }
        outputs[index] = words[offset + 1];
      }
      if (op == SpvOpExtInst) {
        const uint32_t* operands = words + offset + 5;
        const uint32_t instruction = words[offset + 4];
        const uint32_t source = instruction == TOSA_CONV2D    ? operands[5]
                                : instruction == TOSA_RESIZE  ? operands[1]
                                : instruction == TOSA_RESCALE ? operands[5]
                                : instruction == TOSA_CONCAT  ? operands[1]
                                                              : operands[0];
        const glm::ivec4 src = shapes[source];
        if (!src.x) {
          return false;
        }
        if (instruction == TOSA_CONV2D) {
          const glm::ivec4 kernel = shapeOfType(words[definitions[operands[6]] + 1]);
          glm::ivec4 result(src.x, 0, 0, kernel.x);
          for (int32_t i = 0; i != 2; i++) {
            const int32_t padded =
                src[1 + i] + value(operands[0], 2 * i) + value(operands[0], 2 * i + 1) - value(operands[2], i) * (kernel[1 + i] - 1) - 1;
            const int32_t stride = value(operands[1], i);
            if (padded < 0 || padded % stride) {
              LLOGW("NSS: CONV2D on %ix%i does not produce whole dimensions\n", src.z, src.y);
              return false;
            }
            result[1 + i] = padded / stride + 1;
          }
          shapes[id] = result;
        } else if (instruction == TOSA_RESIZE) {
          glm::ivec4 result = src;
          for (int32_t i = 0; i != 2; i++) {
            const int32_t scaled = (src[1 + i] - 1) * value(operands[2], 2 * i) - value(operands[3], i) + value(operands[4], i);
            const int32_t denominator = value(operands[2], 2 * i + 1);
            if (scaled < 0 || scaled % denominator) {
              return false;
            }
            result[1 + i] = scaled / denominator + 1;
          }
          shapes[id] = result;
        } else if (instruction == TOSA_CONCAT) {
          const int32_t axis = value(operands[0], 0);
          glm::ivec4 result = src;
          for (uint32_t i = 2; i != length - 5; i++) {
            result[axis] += shapes[operands[i]][axis];
          }
          shapes[id] = result;
        } else if (instruction == TOSA_RESCALE || instruction == TOSA_TABLE) {
          shapes[id] = src;
        } else {
          return false;
        }
      }
      offset += length;
    }
    if (!typeUint || !outputs[0] || !outputs[1]) {
      return false;
    }

    std::vector<glm::uvec2> constants;
    for (uint32_t id = 0; id != bound; id++) {
      const bool isUint = definitions[id] && opcode(id) == SpvOpConstant && words[definitions[id] + 1] == typeUint;
      if (isUint) {
        constants.push_back(glm::uvec2(words[definitions[id] + 3], id));
      }
    }
    std::vector<uint32_t> newConstants;
    uint32_t nextId = bound;
    const auto constantUint = [&](uint32_t v, uint32_t user) -> uint32_t {
      for (const glm::uvec2& c : constants) {
        const bool isDeclaredBefore = c.y >= bound || definitions[c.y] < definitions[user];
        if (c.x == v && isDeclaredBefore) {
          return c.y;
        }
      }
      constants.push_back(glm::uvec2(v, nextId));
      newConstants.insert(newConstants.end(), {(4u << 16) | SpvOpConstant, typeUint, nextId, v});
      return nextId++;
    };
    std::vector<glm::ivec4> newShapes(bound, glm::ivec4(0));
    for (uint32_t id = 0; id != bound; id++) {
      if (!shapes[id].x) {
        continue;
      }
      const uint32_t type = words[definitions[id] + 1];
      const bool isShapedTensor = opcode(type) == SpvOpTypeTensorARM && (words[definitions[type]] >> 16) == 5;
      const uint32_t shape = isShapedTensor ? words[definitions[type] + 4] : 0;
      const bool isShape = shape && opcode(shape) == SpvOpConstantComposite && (words[definitions[shape]] >> 16) == 7;
      const bool isConflicting = isShape && newShapes[shape].x && newShapes[shape] != shapes[id];
      if (!isShape || isConflicting) {
        return false;
      }
      newShapes[shape] = shapes[id];
    }
    outWords.assign(words, words + numWords);
    for (uint32_t id = 0; id != bound; id++) {
      for (int32_t i = 0; newShapes[id].x && i != 4; i++) {
        outWords[definitions[id] + 3 + i] = constantUint(newShapes[id][i], id);
      }
    }
    outWords.insert(outWords.begin() + endOfTypeUint, newConstants.begin(), newConstants.end());
    outWords[3] = nextId;
    outShapes[0] = shapes[outputs[0]];
    outShapes[1] = shapes[outputs[1]];
    return true;
  }

  static bool buildCooperativeLayers(const std::vector<uint32_t>& words,
                                     ldr::Span<const lvk::DataGraphConstant> constants,
                                     std::vector<CooperativeLayer>& outLayers,
                                     std::vector<glm::ivec4>& outActivations,
                                     uint32_t (&outOutputs)[2]) {
    enum {
      SpvOpExtInst = 12,
      SpvOpTypeInt = 21,
      SpvOpConstantTrue = 41,
      SpvOpConstantFalse = 42,
      SpvOpConstant = 43,
      SpvOpConstantComposite = 44,
      SpvOpConstantNull = 46,
      SpvOpTypeTensorARM = 4163,
      SpvOpGraphConstantARM = 4181,
      SpvOpGraphInputARM = 4184,
      SpvOpGraphSetOutputARM = 4185,
      SpvOpConstantCompositeReplicateEXT = 4461,
      TOSA_CONV2D = 2,
      TOSA_TABLE = 30,
      TOSA_CONCAT = 54,
      TOSA_RESIZE = 63,
      TOSA_RESCALE = 65,
      kAccumulatorInt32 = 1,
      kResizeNearest = 1,
      kRoundingSingle = 1,
      kTableSize = 256,
    };
    const uint32_t bound = words.size() > 5 ? words[3] : 0;
    std::vector<uint32_t> definitions(bound, 0);
    std::vector<uint32_t> operators;
    uint32_t input = 0;
    uint32_t outputs[2] = {};
    for (uint32_t offset = 5; offset < words.size();) {
      const uint32_t length = words[offset] >> 16;
      const uint32_t op = words[offset] & 0xFFFF;
      if (!length || offset + length > words.size()) {
        return false;
      }
      const bool isType = op == SpvOpTypeInt || op == SpvOpTypeTensorARM;
      const bool isValue = op == SpvOpConstant || op == SpvOpConstantComposite || op == SpvOpConstantNull || op == SpvOpConstantTrue ||
                           op == SpvOpConstantFalse || op == SpvOpConstantCompositeReplicateEXT || op == SpvOpGraphConstantARM ||
                           op == SpvOpGraphInputARM || op == SpvOpExtInst;
      const uint32_t id = isType ? words[offset + 1] : isValue ? words[offset + 2] : 0;
      if (id >= bound) {
        return false;
      }
      definitions[id] = id ? offset : definitions[id];
      input = op == SpvOpGraphInputARM ? id : input;
      if (op == SpvOpExtInst) {
        operators.push_back(offset);
      }
      if (op == SpvOpGraphSetOutputARM) {
        const uint32_t index = words[definitions[words[offset + 2]] + 3];
        if (index > 1) {
          return false;
        }
        outputs[index] = words[offset + 1];
      }
      offset += length;
    }

    const auto opcode = [&](uint32_t id) -> uint32_t { return words[definitions[id]] & 0xFFFF; };
    const auto typeOf = [&](uint32_t id) -> uint32_t { return words[definitions[id] + 1]; };
    const auto scalar = [&](uint32_t id) -> int32_t {
      if (opcode(id) != SpvOpConstant) {
        return opcode(id) == SpvOpConstantTrue ? 1 : 0;
      }
      const uint32_t width = words[definitions[typeOf(id)] + 2];
      const uint32_t v = words[definitions[id] + 3];
      return width >= 32 ? int32_t(v) : int32_t(v << (32 - width)) >> (32 - width);
    };
    const auto shapeOf = [&](uint32_t type) -> glm::ivec4 {
      const uint32_t rank = uint32_t(scalar(words[definitions[type] + 3]));
      const uint32_t shape = words[definitions[type] + 4];
      glm::ivec4 result(1);
      for (uint32_t i = 0; i != std::min(rank, 4u); i++) {
        result[i] = opcode(shape) == SpvOpConstantComposite ? scalar(words[definitions[shape] + 3 + i]) : 1;
      }
      return result;
    };
    const auto countOf = [&](uint32_t type) -> size_t {
      const glm::ivec4 shape = shapeOf(type);
      return size_t(shape.x) * shape.y * shape.z * shape.w;
    };
    const auto ints = [&](uint32_t id) -> std::vector<int32_t> {
      const uint32_t offset = definitions[id];
      const uint32_t op = opcode(id);
      if (op == SpvOpConstantComposite) {
        std::vector<int32_t> result;
        for (uint32_t i = 3; i != (words[offset] >> 16); i++) {
          result.push_back(scalar(words[offset + i]));
        }
        return result;
      }
      if (op == SpvOpConstantNull) {
        return std::vector<int32_t>(countOf(typeOf(id)), 0);
      }
      if (op == SpvOpConstantCompositeReplicateEXT) {
        return std::vector<int32_t>(countOf(typeOf(id)), scalar(words[offset + 3]));
      }
      if (op == SpvOpGraphConstantARM) {
        for (const lvk::DataGraphConstant& c : constants) {
          if (c.id != words[offset + 3]) {
            continue;
          }
          size_t count = 1;
          for (uint32_t i = 0; i != c.rank; i++) {
            count *= size_t(c.dimensions[i]);
          }
          std::vector<int32_t> result(count);
          for (size_t i = 0; i != count; i++) {
            result[i] = c.format == lvk::Format_R_I32   ? ((const int32_t*)c.data)[i]
                        : c.format == lvk::Format_R_I16 ? ((const int16_t*)c.data)[i]
                                                        : ((const int8_t*)c.data)[i];
          }
          return result;
        }
        return {};
      }
      return {scalar(id)};
    };

    std::vector<uint32_t> readers(bound, 0);
    for (const uint32_t offset : operators) {
      const uint32_t instruction = words[offset + 4];
      const uint32_t first = instruction == TOSA_CONV2D || instruction == TOSA_RESCALE ? 10
                             : instruction == TOSA_RESIZE                              ? 6
                             : instruction == TOSA_CONCAT                              ? 6
                                                                                       : 5;
      const uint32_t last = instruction == TOSA_CONCAT ? (words[offset] >> 16) : first + 1;
      for (uint32_t i = first; i != last; i++) {
        readers[words[offset + i]]++;
      }
    }

    std::vector<int32_t> activationOf(bound, -1);
    std::vector<int32_t> layerOf(bound, -1);
    std::vector<int32_t> resized(bound, -1);
    std::vector<glm::ivec2> concatenated(bound, glm::ivec2(-1));
    outLayers.clear();
    outActivations = {shapeOf(typeOf(input))};
    activationOf[input] = 0;
    for (const uint32_t offset : operators) {
      const uint32_t type = words[offset + 1];
      const uint32_t result = words[offset + 2];
      const uint32_t instruction = words[offset + 4];
      const uint32_t* operands = &words[offset + 5];
      const uint32_t numOperands = (words[offset] >> 16) - 5;
      if (instruction == TOSA_CONV2D) {
        const uint32_t source = operands[5];
        CooperativeLayer layer;
        const bool isActivation = activationOf[source] >= 0;
        const bool isResized = resized[source] >= 0;
        const bool isConcatenated = concatenated[source].x >= 0;
        if (!isActivation && !isResized && !isConcatenated) {
          return false;
        }
        layer.sources[0] = isActivation ? activationOf[source] : isResized ? resized[source] : concatenated[source].x;
        layer.sources[1] = isConcatenated ? concatenated[source].y : layer.sources[0];
        layer.sourceChannels[0] = outActivations[layer.sources[0]].w;
        layer.sourceChannels[1] = isConcatenated ? outActivations[layer.sources[1]].w : 0;
        layer.upsample = isResized;
        layer.inputShape = shapeOf(typeOf(source));
        layer.outputShape = shapeOf(type);
        layer.kernelShape = shapeOf(typeOf(operands[6]));
        const std::vector<int32_t> pad = ints(operands[0]);
        const std::vector<int32_t> stride = ints(operands[1]);
        const std::vector<int32_t> dilation = ints(operands[2]);
        layer.weights = ints(operands[6]);
        layer.biases = ints(operands[7]);
        layer.inputZeroPoint = ints(operands[8])[0];
        const uint32_t channels = layer.sourceChannels[0] + layer.sourceChannels[1];
        const bool isSupported = pad.size() == 4 && stride.size() == 2 && stride[0] == stride[1] && stride[0] > 0 && dilation.size() == 2 &&
                                 dilation[0] == 1 && dilation[1] == 1 && scalar(operands[3]) == kAccumulatorInt32 &&
                                 ints(operands[9])[0] == 0 && layer.kernelShape.w == int32_t(channels) &&
                                 layer.inputShape.w == int32_t(channels) && layer.sourceChannels[0] % 4 == 0 &&
                                 layer.sourceChannels[1] % 4 == 0 && layer.weights.size() == countOf(typeOf(operands[6])) &&
                                 layer.biases.size() == size_t(layer.kernelShape.x);
        if (!isSupported) {
          return false;
        }
        layer.stride = uint32_t(stride[0]);
        layer.padTop = pad[0];
        layer.padLeft = pad[2];
        layerOf[result] = int32_t(outLayers.size());
        outLayers.push_back(std::move(layer));
      } else if (instruction == TOSA_RESCALE) {
        const uint32_t source = operands[5];
        if (layerOf[source] < 0 || readers[source] != 1) {
          return false;
        }
        CooperativeLayer& layer = outLayers[layerOf[source]];
        layer.multipliers = ints(operands[6]);
        layer.shifts = ints(operands[7]);
        layer.outputZeroPoint = ints(operands[9])[0];
        const bool isSupported = scalar(operands[0]) == 1 && scalar(operands[1]) == kRoundingSingle && scalar(operands[2]) == 1 &&
                                 !scalar(operands[3]) && !scalar(operands[4]) && ints(operands[8])[0] == 0 &&
                                 layer.multipliers.size() == size_t(layer.kernelShape.x) &&
                                 layer.shifts.size() == size_t(layer.kernelShape.x) && shapeOf(type) == layer.outputShape;
        if (!isSupported) {
          return false;
        }
        layer.output = uint32_t(outActivations.size());
        activationOf[result] = int32_t(layer.output);
        outActivations.push_back(layer.outputShape);
      } else if (instruction == TOSA_TABLE) {
        const uint32_t source = operands[0];
        const int32_t activation = activationOf[source];
        CooperativeLayer* producer = nullptr;
        for (CooperativeLayer& layer : outLayers) {
          producer = activation > 0 && layer.output == uint32_t(activation) ? &layer : producer;
        }
        if (!producer || readers[source] != 1 || !producer->table.empty()) {
          return false;
        }
        producer->table = ints(operands[1]);
        if (producer->table.size() != kTableSize) {
          return false;
        }
        activationOf[result] = activation;
      } else if (instruction == TOSA_RESIZE) {
        const int32_t activation = activationOf[operands[1]];
        const std::vector<int32_t> scale = ints(operands[2]);
        const std::vector<int32_t> offsets = ints(operands[3]);
        if (activation < 0 || scalar(operands[0]) != kResizeNearest || scale.size() != 4 || offsets.size() != 2) {
          return false;
        }
        const glm::ivec4 from = outActivations[activation];
        const glm::ivec4 to = shapeOf(type);
        for (int32_t axis = 0; axis != 2; axis++) {
          const int32_t n = scale[2 * axis];
          const int32_t d = scale[2 * axis + 1];
          const int32_t size = from[1 + axis];
          if (to[1 + axis] != 2 * size || n <= 0 || d <= 0) {
            return false;
          }
          for (int32_t o = 0; o != to[1 + axis]; o++) {
            const int32_t v = o * d + offsets[axis];
            const int32_t floor = v >= 0 ? v / n : -((-v + n - 1) / n);
            const int32_t i = std::clamp(floor + (2 * (v - floor * n) >= n ? 1 : 0), 0, size - 1);
            if (i != o / 2) {
              return false;
            }
          }
        }
        resized[result] = activation;
      } else if (instruction == TOSA_CONCAT) {
        const bool isSupported = numOperands == 3 && ints(operands[0])[0] == 3 && activationOf[operands[1]] >= 0 &&
                                 activationOf[operands[2]] >= 0;
        if (!isSupported) {
          return false;
        }
        concatenated[result] = glm::ivec2(activationOf[operands[1]], activationOf[operands[2]]);
      } else {
        return false;
      }
    }
    for (uint32_t i = 0; i != 2; i++) {
      if (!outputs[i] || activationOf[outputs[i]] <= 0) {
        return false;
      }
      outOutputs[i] = uint32_t(activationOf[outputs[i]]);
    }
    for (const CooperativeLayer& layer : outLayers) {
      if (layer.multipliers.empty()) {
        return false;
      }
    }
    return true;
  }

  static uint32_t getCooperativeSharedMemory(const CooperativeLayer& layer, const lvk::CooperativeMatrixShape& tile, uint32_t rows) {
    const uint32_t span = (tile.m - 1) * layer.stride + uint32_t(layer.kernelShape.z);
    const uint32_t stagedRows = (rows - 1) * layer.stride + uint32_t(layer.kernelShape.y);
    const uint32_t stagedChannels = (uint32_t(layer.kernelShape.w) + 15) / 16 * 16;
    return 64 / tile.minSubgroupSize * (stagedRows * span * stagedChannels + tile.k + uint32_t(sizeof(int32_t)) * tile.m * tile.n);
  }

  static uint32_t getCooperativeRows(const CooperativeLayer& layer, const lvk::CooperativeMatrixShape& tile) {
    for (uint32_t rows = 4; rows; rows /= 2) {
      const bool isFewEnough = tile.m * tile.n <= kCooperativeMaxMultiRowTile;
      const bool isSharedMemoryEnough = getCooperativeSharedMemory(layer, tile, rows) <= tile.maxSharedMemorySize;
      if ((isFewEnough || rows == 1) && isSharedMemoryEnough) {
        return rows;
      }
    }
    return 0;
  }

  static std::string buildCooperativeLayer(const CooperativeLayer& layer,
                                           const lvk::CooperativeMatrixShape& tile,
                                           bool isDirect,
                                           std::vector<int8_t>& weights,
                                           std::vector<int32_t>& params) {
    const auto roundUp = [](uint32_t value, uint32_t multiple) { return (value + multiple - 1) / multiple * multiple; };
    const uint32_t outputs = uint32_t(layer.kernelShape.x);
    const uint32_t kernelHeight = uint32_t(layer.kernelShape.y);
    const uint32_t kernelWidth = uint32_t(layer.kernelShape.z);
    const uint32_t taps = kernelHeight * kernelWidth;
    const uint32_t channels = uint32_t(layer.kernelShape.w);
    const uint32_t stagedChannels = roundUp(channels, 16);
    const uint32_t rowK = roundUp(kernelWidth * stagedChannels, tile.k);
    const uint32_t paddedOutputs = isDirect ? outputs : roundUp(outputs, tile.n);
    const size_t weightsAt = weights.size();
    weights.resize(weightsAt + (isDirect ? size_t(taps) * channels : size_t(kernelHeight) * rowK) * paddedOutputs, 0);
    const size_t paramsAt = params.size();
    params.resize(paramsAt + 3 * size_t(paddedOutputs), 0);
    for (uint32_t o = 0; o != outputs; o++) {
      int32_t sum = 0;
      for (uint32_t tap = 0; tap != taps; tap++) {
        for (uint32_t c = 0; c != channels; c++) {
          const int32_t w = layer.weights[(size_t(o) * taps + tap) * channels + c];
          const size_t row = isDirect ? size_t(tap) * channels + c
                                      : size_t(tap / kernelWidth) * rowK + tap % kernelWidth * stagedChannels + c;
          weights[weightsAt + row * paddedOutputs + o] = int8_t(w);
          sum += w;
        }
      }
      params[paramsAt + o] = layer.biases[o] - layer.inputZeroPoint * sum;
      params[paramsAt + paddedOutputs + o] = layer.multipliers[o];
      params[paramsAt + 2 * paddedOutputs + o] = layer.shifts[o];
    }
    params.insert(params.end(), layer.table.begin(), layer.table.end());
    const uint32_t zeroPoint = uint32_t(layer.inputZeroPoint) & 0xFF;
    struct Constant {
      const char* name;
      int64_t value;
    };
    const Constant values[] = {
        {"kTilesPerGroup", kCooperativeTilesPerGroup},
        {"kTileM", tile.m},
        {"kTileN", tile.n},
        {"kTileK", tile.k},
        {"kRows", getCooperativeRows(layer, tile)},
        {"kMinSubgroupSize", tile.minSubgroupSize},
        {"kKernelHeight", layer.kernelShape.y},
        {"kKernelWidth", layer.kernelShape.z},
        {"kStride", layer.stride},
        {"kInputWidth", layer.inputShape.z},
        {"kInputHeight", layer.inputShape.y},
        {"kUpsample", layer.upsample ? 1 : 0},
        {"kChannels", channels},
        {"kChannels0", layer.sourceChannels[0]},
        {"kChannels1", layer.sourceChannels[1]},
        {"kStagedChannels", stagedChannels},
        {"kRowK", rowK},
        {"kOutputWidth", layer.outputShape.z},
        {"kOutputHeight", layer.outputShape.y},
        {"kOutputs", outputs},
        {"kPaddedOutputs", paddedOutputs},
        {"kInputZeroPointWord", zeroPoint * 0x01010101u},
        {"kTableAt", 3 * paddedOutputs},
    };
    std::string code;
    for (const Constant& v : values) {
      code += std::string("const uint ") + v.name + " = " + std::to_string(v.value) + "u;\n";
    }
    code += "const int kPadTop = " + std::to_string(layer.padTop) + ";\nconst int kPadLeft = " + std::to_string(layer.padLeft) +
            ";\nconst int kOutputZeroPoint = " + std::to_string(layer.outputZeroPoint) +
            ";\nconst bool kHasTable = " + (layer.table.empty() ? "false" : "true") + ";\n";
    return code;
  }

  NssConstants makeConstants(const NssFrame& frame, glm::vec2 jitterTm1, bool reset) const {
    const float fMin = std::min(frame.camera.nearPlane, frame.camera.farPlane);
    const float fMax = std::max(frame.camera.nearPlane, frame.camera.farPlane);
    const float fQ = fMax / (fMin - fMax);
    const float aspect = float(renderWidth_) / float(renderHeight_);
    const float cotHalfFovY = cosf(0.5f * frame.camera.fovY) / sinf(0.5f * frame.camera.fovY);
    const float tanHalfFovX = 1.0f / (cotHalfFovY / aspect);
    const float tanHalfFovY = 1.0f / cotHalfFovY;
    const float halfViewport = sqrtf(float(renderWidth_ * renderWidth_ + renderHeight_ * renderHeight_));
    const float cornerViewDirLen = sqrtf(tanHalfFovX * tanHalfFovX + tanHalfFovY * tanHalfFovY + 1.0f);
    const float kReferenceViewportLength = 2202.9071700822983f;
    const float resolutionFactor = std::clamp(halfViewport / kReferenceViewportLength, 0.0f, 1.0f);
    const glm::vec2 scale = glm::vec2(float(outputWidth_) / renderWidth_, float(outputHeight_) / renderHeight_);
    const int32_t indexModulo[2] = {int32_t(outputWidth_ / renderWidth_), int32_t(outputHeight_ / renderHeight_)};
    const auto lutOffset = [](float jitter, float scale, int32_t modulo) -> int32_t {
      const int32_t base = int32_t(floorf(0.5f * scale));
      const int32_t jittered = int32_t(floorf((jitter + 0.5f) * scale));
      const int32_t d = (jittered - base) % modulo;
      return d < 0 ? d + modulo : d;
    };
    const glm::vec2 jitter = frame.jitter;
    return {
        .deviceToViewDepth = {-1.0f * fQ, fQ * fMin, tanHalfFovX, tanHalfFovY},
        .jitterOffset = {jitter.x, jitter.y, jitter.x / renderWidth_, jitter.y / renderHeight_},
        .jitterOffsetTm1 = {jitterTm1.x, jitterTm1.y, jitterTm1.x / renderWidth_, jitterTm1.y / renderHeight_},
        .scaleFactor = {scale.x, scale.y, float(renderWidth_) / outputWidth_, float(renderHeight_) / outputHeight_},
        .outputDims = {int32_t(outputWidth_), int32_t(outputHeight_)},
        .inputDims = {int32_t(renderWidth_), int32_t(renderHeight_)},
        .invOutputDims = {1.0f / outputWidth_, 1.0f / outputHeight_},
        .invInputDims = {1.0f / renderWidth_, 1.0f / renderHeight_},
        .depthTm1Size = {int32_t(depthTm1Width_), int32_t(depthTm1Height_)},
        .invDepthTm1Size = {1.0f / depthTm1Width_, 1.0f / depthTm1Height_},
        .inputTensorSize = {int32_t(graphWidth_), int32_t(graphHeight_)},
        .inputTensorSizeRcp = {1.0f / graphWidth_, 1.0f / graphHeight_},
        .kpnDimension = {int32_t(kpnWidth_), int32_t(kpnHeight_)},
        .motionVectorScale = {float(renderWidth_), float(renderHeight_)},
        .paddingScale = {float(renderWidth_) / graphWidth_, float(renderHeight_) / graphHeight_},
        .depthClipRequiredSepScale = 1.37e-05f * cornerViewDirLen * halfViewport,
        .depthClipPower = 1.0f + 2.0f * resolutionFactor,
        .kpnScale = {float(kpnWidth_) / graphWidth_, float(kpnHeight_) / graphHeight_},
        .debugViewMode = 0,
        .notHistoryReset = reset ? 0.0f : 1.0f,
        .exposure = {1.0f, 1.0f},
        .indexModulo = {indexModulo[0], indexModulo[1]},
        .reducedInputModulo = {1, 1},
        .lutOffset = {lutOffset(jitter.x, scale.x, indexModulo[0]), lutOffset(jitter.y, scale.y, indexModulo[1])},
    };
  }

  lvk::IContext* ctx_ = nullptr;
  const VulkanApp* app_ = nullptr;
  std::vector<std::string> shaderFolders_;
  uint32_t renderWidth_ = 0;
  uint32_t renderHeight_ = 0;
  uint32_t outputWidth_ = 0;
  uint32_t outputHeight_ = 0;
  uint32_t graphWidth_ = 0;
  uint32_t graphHeight_ = 0;
  uint32_t kpnWidth_ = 0;
  uint32_t kpnHeight_ = 0;
  uint32_t depthTm1Width_ = 0;
  uint32_t depthTm1Height_ = 0;
  bool isGraph_ = false;
  bool feedbackAliasing_ = false;
  bool hasHistory_ = false;
  uint32_t frameIndex_ = 0;
  glm::vec2 jitterPrev_ = glm::vec2(0.0f);

  lvk::Holder<lvk::BufferHandle> bufTensorInput_;
  lvk::Holder<lvk::BufferHandle> bufTensorKpn_;
  lvk::Holder<lvk::BufferHandle> bufTensorFeedback_;
  lvk::Holder<lvk::TextureHandle> texFeedback_;
  lvk::Holder<lvk::TensorHandle> tensorInput_;
  lvk::Holder<lvk::TensorHandle> tensorKpn_;
  lvk::Holder<lvk::TensorHandle> tensorFeedback_;
  lvk::Holder<lvk::TextureHandle> texLumaDeriv_[2];
  lvk::Holder<lvk::TextureHandle> texNearestDepthCoord_;
  lvk::Holder<lvk::TextureHandle> texDepthTm1_;
  lvk::Holder<lvk::TextureHandle> texOutput_[2];
  lvk::Holder<lvk::SamplerHandle> samplerPoint_;
  lvk::Holder<lvk::SamplerHandle> samplerLinear_;
  lvk::Holder<lvk::BufferHandle> bufConstants_;
  lvk::Holder<lvk::ShaderModuleHandle> smDepthScatter_;
  lvk::Holder<lvk::ShaderModuleHandle> smPreprocess_;
  lvk::Holder<lvk::ShaderModuleHandle> smPostprocess_;
  lvk::Holder<lvk::ShaderModuleHandle> smFeedbackToTexture_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineDepthScatter_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelinePreprocess_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelinePostprocess_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineFeedbackToTexture_;
  lvk::Holder<lvk::DataGraphPipelineHandle> pipelineGraph_;
  lvk::TensorHandle graphInputs_[1] = {};
  lvk::TensorHandle graphOutputs_[2] = {};
  std::vector<CooperativeDispatch> cooperativeDispatches_;
  std::vector<lvk::Holder<lvk::BufferHandle>> cooperativeActivations_;
  std::vector<lvk::BufferHandle> activationBuffers_;
  lvk::Holder<lvk::BufferHandle> cooperativeWeights_;
  lvk::Holder<lvk::BufferHandle> cooperativeParams_;
};

} // namespace dawn
