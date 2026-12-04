/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "NeuralDenoiser.h"

#include "Common.h"

#include <lvk/HelpersVgf.h>
#include <lvk/vulkan/VulkanUtils.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace npt {

namespace {

// the U-Net of Intel Open Image Denoise: 16 3x3 convolutions; a source of a convolution is read as stored, 2x upsampled
// (nearest) or 2x2 max-pooled, and a second source is concatenated after the first one's channels
enum class SourceMode : uint32_t {
  Direct = 0,
  Upsample = 1,
  Pool = 2,
};

struct LayerTopology {
  int src0; // -1 is the network input, otherwise the output of that layer
  SourceMode mode0;
  int src1; // -2 when there is none
  SourceMode mode1;
  int level; // the output is 2^level times smaller than the input
  bool relu;
};

constexpr int kNone = -2;
constexpr int kInput = -1;

const LayerTopology kTopology[] = {
    {kInput, SourceMode::Direct, kNone, SourceMode::Direct, 0, true}, // enc_conv0
    {0, SourceMode::Direct, kNone, SourceMode::Direct, 0, true}, // enc_conv1
    {1, SourceMode::Pool, kNone, SourceMode::Direct, 1, true}, // enc_conv2
    {2, SourceMode::Pool, kNone, SourceMode::Direct, 2, true}, // enc_conv3
    {3, SourceMode::Pool, kNone, SourceMode::Direct, 3, true}, // enc_conv4
    {4, SourceMode::Pool, kNone, SourceMode::Direct, 4, true}, // enc_conv5a
    {5, SourceMode::Direct, kNone, SourceMode::Direct, 4, true}, // enc_conv5b
    {6, SourceMode::Upsample, 3, SourceMode::Pool, 3, true}, // dec_conv4a
    {7, SourceMode::Direct, kNone, SourceMode::Direct, 3, true}, // dec_conv4b
    {8, SourceMode::Upsample, 2, SourceMode::Pool, 2, true}, // dec_conv3a
    {9, SourceMode::Direct, kNone, SourceMode::Direct, 2, true}, // dec_conv3b
    {10, SourceMode::Upsample, 1, SourceMode::Pool, 1, true}, // dec_conv2a
    {11, SourceMode::Direct, kNone, SourceMode::Direct, 1, true}, // dec_conv2b
    {12, SourceMode::Upsample, kInput, SourceMode::Direct, 0, true}, // dec_conv1a
    {13, SourceMode::Direct, kNone, SourceMode::Direct, 0, true}, // dec_conv1b
    {14, SourceMode::Direct, kNone, SourceMode::Direct, 0, false}, // dec_conv0
};
constexpr uint32_t kNumLayers = LVK_ARRAY_NUM_ELEMENTS(kTopology);
constexpr uint32_t kChannelAlign = 16;

uint32_t alignUp(uint32_t v, uint32_t a) {
  return (v + a - 1) / a * a;
}

float halfToFloat(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000) << 16;
  const uint32_t exponent = (h >> 10) & 0x1F;
  const uint32_t mantissa = h & 0x3FF;
  uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      int e = -1;
      uint32_t m = mantissa;
      do {
        e++;
        m <<= 1;
      } while (!(m & 0x400));
      bits = sign | uint32_t(127 - 15 - e) << 23 | (m & 0x3FF) << 13;
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000 | mantissa << 13;
  } else {
    bits = sign | (exponent + 127 - 15) << 23 | mantissa << 13;
  }
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

// the convolution as an implicit GEMM: a workgroup computes MT output rows of SGM * 16 pixels; its subgroups split the pixels
// (SGM) and the 16-channel output tiles (SGN), and each subgroup keeps MT rows x NTH tiles of accumulators, so one A tile from
// shared memory feeds NTH products and one B tile of weights feeds MT; the input rows (with a pixel of padding all round) go
// through shared memory CH channels at a time, with the pooling, the upsampling and the concatenation done while staging;
// INT8 runs the same loops on int8 activations (zero point -128, so the ReLU is the clamp) and int8 weights with int32
// accumulators, and rescales the outputs exactly as TOSA RESCALE does
const char* kConvShader = R"(
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x = SGM * SGN * SUBGROUP) in;

const uint THREADS = SGM * SGN * SUBGROUP;
const uint SPAN = SGM * 16u + 2u;
const uint ROWS = MT + 2u;
const uint NT = NPAD / 16u;
const uint KT = KPAD / TK;
const uint NCH = (KPAD + CH - 1u) / CH;
#define G (CH / VECCH)
#define GS (CHS / VECCH)

#if INT8
#define ELEM int8_t
#define ACC int
#define VEC uvec4
#define VECCH 16u
layout(std430, buffer_reference, buffer_reference_align = 16) readonly buffer Src { uvec4 v[]; };
layout(std430, buffer_reference, buffer_reference_align = 16) readonly buffer Weights { int8_t v[]; };
layout(std430, buffer_reference, buffer_reference_align = 4) writeonly buffer Dst { uint v[]; };
layout(std430, buffer_reference, buffer_reference_align = 4) readonly buffer Params { int v[]; };
shared uvec4 sA[ROWS * SPAN * GS + 4u];
shared int sC[SGM * SGN * 256u];
const VEC ZERO = uvec4(0x80808080u);
#else
#define ELEM float16_t
#define ACC float
#define VEC f16vec4
#define VECCH 4u
layout(std430, buffer_reference, buffer_reference_align = 8) readonly buffer Src { f16vec4 v[]; };
layout(std430, buffer_reference, buffer_reference_align = 16) readonly buffer Weights { float16_t v[]; };
layout(std430, buffer_reference, buffer_reference_align = 16) writeonly buffer Dst { float16_t v[]; };
layout(std430, buffer_reference, buffer_reference_align = 16) readonly buffer Params { float v[]; };
shared f16vec4 sA[ROWS * SPAN * GS + 16u];
const VEC ZERO = f16vec4(0.0);
#endif

layout(push_constant) uniform Push {
  Src src0;
  Src src1;
  Dst dst;
  Weights weights;
  Params params;
} pc;

#if INT8
uint maxOf4(uint a, uint b) {
  return uint(pack32(i8vec4(max(ivec4(unpack8(int(a))), ivec4(unpack8(int(b)))))));
}
#endif

VEC maxOf(VEC a, VEC b) {
#if INT8
  return uvec4(maxOf4(a.x, b.x), maxOf4(a.y, b.y), maxOf4(a.z, b.z), maxOf4(a.w, b.w));
#else
  return max(a, b);
#endif
}

// `g` counts groups of VECCH channels, `ws` is the row stride of the source in pixels
VEC fetch(Src src, uint mode, uint channels, uint ws, int y, int x, uint g) {
  const uint px = channels / VECCH;
  if (mode == 1u) {
    return src.v[(uint(y >> 1) * ws + uint(x >> 1)) * px + g];
  }
  if (mode == 2u) {
    const uint i = (uint(2 * y) * ws + uint(2 * x)) * px + g;
    const uint row = ws * px;
    return maxOf(maxOf(src.v[i], src.v[i + px]), maxOf(src.v[i + row], src.v[i + row + px]));
  }
  return src.v[(uint(y) * ws + uint(x)) * px + g];
}

void stage(uint chunk, uint gx0, uint gy0) {
  for (uint i = gl_LocalInvocationIndex; i < ROWS * SPAN * G; i += THREADS) {
    const uint g = i % G;
    const uint p = (i / G) % SPAN;
    const uint r = i / (G * SPAN);
    const int iy = int(gy0 + r) - 1;
    const int ix = int(gx0 + p) - 1;
    const uint c4 = chunk * G + g;
    VEC v = ZERO;
    if (iy >= 0 && iy < int(H) && ix >= 0 && ix < int(W) && c4 < CPAD / VECCH) {
      v = c4 < C0P / VECCH ? fetch(pc.src0, MODE0, C0P, WS0, iy, ix, c4) : fetch(pc.src1, MODE1, C1P, WS1, iy, ix, c4 - C0P / VECCH);
    }
    sA[(r * SPAN + p) * GS + g] = v;
  }
}

#if INT8
// TOSA RESCALE with SINGLE_ROUND, a 32-bit multiplier and a shift in [2, 62], on the 64-bit product as two 32-bit halves; a
// result outside [-2^30, 2^30] saturates, which the final clamp to 8 or 16 bits cannot tell apart
int rescale(int value, int multiplier, int shift, int zeroPoint, int lo, int hi) {
  int high;
  int low;
  imulExtended(value, multiplier, high, low);
  uint carry;
  const uint roundLow = shift <= 32 ? 1u << (shift - 1) : 0u;
  const uint sumLow = uaddCarry(uint(low), roundLow, carry);
  const int sumHigh = high + int(carry) + (shift > 32 ? 1 << (shift - 33) : 0);
  int r;
  if (shift >= 32) {
    r = sumHigh >> (shift - 32);
  } else {
    const int top = sumHigh >> shift;
    const int bottom = int((sumLow >> shift) | (uint(sumHigh) << (32 - shift)));
    r = top == (bottom >> 31) ? clamp(bottom, -(1 << 30), 1 << 30) : (sumHigh < 0 ? -(1 << 30) : 1 << 30);
  }
  return clamp(r + zeroPoint, lo, hi);
}
#endif

void main() {
  const uint sg = gl_SubgroupID;
  const uint sx = sg % SGM;
  const uint sn = sg / SGM;
  const uint gx0 = gl_WorkGroupID.x * SGM * 16u;
  const uint gy0 = gl_WorkGroupID.y * MT;
  const uint x0 = gx0 + sx * 16u;

  coopmat<ACC, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[MT * NTH];
  [[unroll]] for (uint j = 0u; j < NTH; j++) {
    const uint nt = min(sn + j * SGN, NT - 1u);
#if INT8
    coopmat<ACC, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> init = coopmat<ACC, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0);
#else
    coopmat<ACC, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> init;
    coopMatLoad(init, pc.params.v, nt * 16u, NPAD, gl_CooperativeMatrixLayoutRowMajor);
#endif
    [[unroll]] for (uint r = 0u; r < MT; r++) {
      acc[r * NTH + j] = init;
    }
  }

  [[dont_unroll]] for (uint c = 0u; c < NCH; c++) {
    if (c > 0u) {
      barrier();
    }
    stage(c, gx0, gy0);
    barrier();
    const uint steps = min(CH, KPAD - c * CH) / TK;
    [[unroll]] for (uint tap = 0u; tap < 9u; tap++) {
      const uint ky = tap / 3u;
      const uint kx = tap % 3u;
      [[dont_unroll]] for (uint kk = 0u; kk < steps; kk++) {
        const uint kt = c * (CH / TK) + kk;
        coopmat<ELEM, gl_ScopeSubgroup, TK, 16, gl_MatrixUseB> b[NTH];
        [[unroll]] for (uint j = 0u; j < NTH; j++) {
          const uint nt = min(sn + j * SGN, NT - 1u);
          coopMatLoad(b[j], pc.weights.v, ((tap * KT + kt) * NT + nt) * (TK * 16u), 16u, gl_CooperativeMatrixLayoutRowMajor);
        }
        [[unroll]] for (uint r = 0u; r < MT; r++) {
          coopmat<ELEM, gl_ScopeSubgroup, 16, TK, gl_MatrixUseA> a;
          coopMatLoad(a, sA, ((r + ky) * SPAN + sx * 16u + kx) * GS + kk * (TK / VECCH), GS, gl_CooperativeMatrixLayoutRowMajor);
          [[unroll]] for (uint j = 0u; j < NTH; j++) {
            if (sn + j * SGN < NT) {
              acc[r * NTH + j] = coopMatMulAdd(a, b[j], acc[r * NTH + j]);
            }
          }
        }
      }
    }
  }

  if (x0 >= WS) {
    return;
  }
  [[unroll]] for (uint r = 0u; r < MT; r++) {
    const uint y = gy0 + r;
    if (y >= H) {
      break;
    }
    [[unroll]] for (uint j = 0u; j < NTH; j++) {
      const uint nt = sn + j * SGN;
      if (nt >= NT) {
        break;
      }
#if INT8
      const uint at = sg * 256u;
      coopMatStore(acc[r * NTH + j], sC, at, 16u, gl_CooperativeMatrixLayoutRowMajor);
      subgroupMemoryBarrierShared();
      subgroupBarrier();
#if FINAL
      // int16 outputs, two channels per word
      for (uint w = gl_SubgroupInvocationID; w < 128u; w += SUBGROUP) {
        const uint row = w / 8u;
        const uint col = (w % 8u) * 2u;
        uint word = 0u;
        [[unroll]] for (uint e = 0u; e < 2u; e++) {
          const uint o = nt * 16u + col + e;
          const int q = rescale(sC[at + row * 16u + col + e] + pc.params.v[o], pc.params.v[NPAD + o], pc.params.v[2u * NPAD + o], 0, -32768, 32767);
          word |= (uint(q) & 0xFFFFu) << (16u * e);
        }
        pc.dst.v[((y * WS + x0 + row) * NPAD + nt * 16u + col) / 2u] = word;
      }
#else
      for (uint w = gl_SubgroupInvocationID; w < 64u; w += SUBGROUP) {
        const uint row = w / 4u;
        const uint col = (w % 4u) * 4u;
        uint word = 0u;
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
          const uint o = nt * 16u + col + e;
          const int q = rescale(sC[at + row * 16u + col + e] + pc.params.v[o], pc.params.v[NPAD + o], pc.params.v[2u * NPAD + o], -128, -128, 127);
          word |= (uint(q) & 0xFFu) << (8u * e);
        }
        pc.dst.v[((y * WS + x0 + row) * NPAD + nt * 16u + col) / 4u] = word;
      }
#endif
      subgroupMemoryBarrierShared();
      subgroupBarrier();
#else
      coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> v = acc[r * NTH + j];
      for (int i = 0; i < v.length(); i++) {
        v[i] = RELU != 0u ? clamp(v[i], 0.0, 65504.0) : clamp(v[i], -65504.0, 65504.0);
      }
      coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> h = coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(v);
      coopMatStore(h, pc.dst.v, (y * WS + x0) * NPAD + nt * 16u, NPAD, gl_CooperativeMatrixLayoutRowMajor);
#endif
    }
  }
}
)";

struct CooperativeShape {
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t k = 0;
  uint32_t subgroupSize = 0;
  uint32_t maxSharedMemory = 0;
};

CooperativeShape queryCooperativeShape(lvk::IContext* ctx, bool int8) {
  if (!ctx->supportsCooperativeMatrix()) {
    return {};
  }
  const VkPhysicalDevice physicalDevice = lvk::getVkPhysicalDevice(ctx);
  VkPhysicalDeviceVulkan13Properties properties13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
  VkPhysicalDeviceProperties2 properties2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &properties13};
  vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
  uint32_t count = 0;
  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &count, nullptr);
  std::vector<VkCooperativeMatrixPropertiesKHR> properties(count, {.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &count, properties.data());
  for (const VkCooperativeMatrixPropertiesKHR& p : properties) {
    // the channels are staged 32 at a time, so K must divide 32; the output tiles are 16 pixels by 16 channels
    const VkComponentTypeKHR ab = int8 ? VK_COMPONENT_TYPE_SINT8_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;
    const VkComponentTypeKHR c = int8 ? VK_COMPONENT_TYPE_SINT32_KHR : VK_COMPONENT_TYPE_FLOAT32_KHR;
    const bool isMatch = p.AType == ab && p.BType == ab && p.CType == c && p.ResultType == c && p.scope == VK_SCOPE_SUBGROUP_KHR &&
                         !p.saturatingAccumulation && p.MSize == 16 && p.NSize == 16 && 32 % p.KSize == 0 && p.KSize >= 8;
    if (isMatch && properties13.minSubgroupSize == properties13.maxSubgroupSize) {
      return {p.MSize, p.NSize, p.KSize, properties13.minSubgroupSize, properties2.properties.limits.maxComputeSharedMemorySize};
    }
  }
  return {};
}

} // namespace

struct NeuralDenoiser::Impl {
  lvk::IContext* ctx = nullptr;
  NeuralBackend backend = NeuralBackend::CooperativeMatrix;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t paddedHeight = 0;
  uint32_t inputStride = 0;
  uint32_t outputStride = 0;
  uint32_t rowStride0 = 0;
  bool quantized = false;
  uint32_t numBinsX = 0;
  uint32_t numBinsY = 0;

  std::vector<uint8_t> vgfData;
  lvk::VgfModel vgf;

  lvk::Holder<lvk::ComputePipelineHandle> bins;
  lvk::Holder<lvk::ComputePipelineHandle> autoexposure;
  lvk::Holder<lvk::ComputePipelineHandle> input;
  lvk::Holder<lvk::ComputePipelineHandle> output;
  lvk::Holder<lvk::BufferHandle> binsBuffer;
  lvk::Holder<lvk::BufferHandle> exposureBuffer;
  lvk::Holder<lvk::BufferHandle> inputBuffer;
  lvk::Holder<lvk::BufferHandle> outputBuffer;

  lvk::Holder<lvk::TensorHandle> inputTensor;
  lvk::Holder<lvk::TensorHandle> outputTensor;
  lvk::Holder<lvk::DataGraphPipelineHandle> graph;

  struct Layer {
    lvk::Holder<lvk::ShaderModuleHandle> module;
    lvk::Holder<lvk::ComputePipelineHandle> pipeline;
    uint32_t groupsX = 0;
    uint32_t groupsY = 0;
    size_t weightsOffset = 0;
    size_t paramsOffset = 0;
    int src0 = 0;
    int src1 = 0;
  };
  std::vector<Layer> layers;
  std::vector<lvk::Holder<lvk::BufferHandle>> activations;
  lvk::Holder<lvk::BufferHandle> weights;
  lvk::Holder<lvk::BufferHandle> params;

  // GPU time of the denoiser: a ring of timestamp pairs, read back when a slot comes round again, so reading never waits
  // with profiling there is a timestamp after every pass, otherwise only at the start and the end
  static constexpr uint32_t kTimerSlots = 4;
  static constexpr uint32_t kTimerReport = 240;
  lvk::Holder<lvk::QueryPoolHandle> timer;
  bool profile = false;
  uint32_t marks = 2;
  uint32_t frame = 0;
  std::vector<double> timeSums;
  uint32_t timeCount = 0;
  std::vector<std::string> passNames;
  void mark(lvk::ICommandBuffer& cmd, uint32_t slot, uint32_t& at, const char* name) {
    if (profile || at == 0) {
      if (frame == 1 && profile) {
        passNames.emplace_back(name);
      }
      cmd.cmdWriteTimestamp(timer, slot * marks + at++);
    }
  }

  bool initGraph();
  bool initCooperative();
};

NeuralDenoiser::NeuralDenoiser() = default;
NeuralDenoiser::~NeuralDenoiser() = default;

NeuralBackend NeuralDenoiser::backend() const {
  return impl_->backend;
}

bool NeuralDenoiser::init(lvk::IContext* ctx,
                          const ShaderLibrary& shaders,
                          const char* vgfPath,
                          uint32_t width,
                          uint32_t height,
                          NeuralBackend backend,
                          bool profile) {
  std::unique_ptr<Impl> impl = std::make_unique<Impl>();
  impl->ctx = ctx;
  impl->backend = backend;
  impl->width = width;
  impl->height = height;
  impl->paddedHeight = alignUp(height, 16);
  impl->numBinsX = divUp(width, 16);
  impl->numBinsY = divUp(height, 16);

  std::ifstream file(vgfPath, std::ios::binary | std::ios::ate);
  if (!file) {
    LLOGW("Denoiser: cannot open `%s`\n", vgfPath);
    return false;
  }
  impl->vgfData.resize(size_t(file.tellg()));
  file.seekg(0);
  file.read(reinterpret_cast<char*>(impl->vgfData.data()), std::streamsize(impl->vgfData.size()));
  if (!impl->vgf.load(impl->vgfData.data(), impl->vgfData.size())) {
    LLOGW("Denoiser: `%s` is not a valid VGF model\n", vgfPath);
    return false;
  }
  const int64_t inputDims[] = {1, impl->paddedHeight, width, 9};
  if (impl->vgf.getNumInputs() != 1 || impl->vgf.getNumOutputs() != 1 || !impl->vgf.getInput(0).matches(inputDims)) {
    LLOGW("Denoiser: the model must take one [1, %u, %u, 9] tensor\n", impl->paddedHeight, width);
    return false;
  }
  // an fp16 model, or an int8 one with int16 outputs (see tools/make_oidn_vgf.cpp)
  impl->quantized = impl->vgf.getInput(0).format == lvk::Format_R_I8;
  const lvk::Format outputFormat = impl->quantized ? lvk::Format_R_I16 : lvk::Format_R_F16;
  if ((!impl->quantized && impl->vgf.getInput(0).format != lvk::Format_R_F16) || impl->vgf.getOutput(0).format != outputFormat) {
    LLOGW("Denoiser: the model must be fp16, or int8 with int16 outputs\n");
    return false;
  }

  impl->bins = shaders.createCompute("nn_autoexposure_bins.comp", "Denoiser: autoexposure bins");
  impl->autoexposure = shaders.createCompute("nn_autoexposure.comp", "Denoiser: autoexposure");
  impl->input = shaders.createCompute("nn_input.comp", "Denoiser: input");
  impl->output = shaders.createCompute("nn_output.comp", "Denoiser: output");
  impl->binsBuffer = createStorageBuffer(ctx, size_t(impl->numBinsX) * impl->numBinsY * 4, nullptr, "Denoiser: autoexposure bins");
  impl->exposureBuffer = createStorageBuffer(ctx, 16, nullptr, "Denoiser: autoexposure");

  const bool ok = backend == NeuralBackend::DataGraph ? impl->initGraph() : impl->initCooperative();
  if (!ok) {
    return false;
  }
  impl->profile = profile;
  impl->marks = profile ? uint32_t(impl->layers.size()) + 6 : 2;
  impl->timeSums.assign(impl->marks, 0.0);
  impl->timer = ctx->createQueryPool(impl->marks * Impl::kTimerSlots, "Denoiser: timestamps");
  LLOGL("Denoiser: %s %s, %ux%u (padded to %u rows)\n",
        impl->quantized ? "int8" : "fp16",
        backend == NeuralBackend::DataGraph ? "data graph" : "cooperative matrices",
        width,
        height,
        impl->paddedHeight);
  impl_ = std::move(impl);
  return true;
}

bool NeuralDenoiser::Impl::initGraph() {
  if (!ctx->supportsTensorsARM() || !ctx->supportsDataGraphARM()) {
    LLOGW("Denoiser: VK_ARM_tensors and VK_ARM_data_graph are not available\n");
    return false;
  }
  inputStride = 9;
  outputStride = 3;
  rowStride0 = width;
  auto desc = [](lvk::Format format, int64_t h, int64_t w, int64_t c) -> lvk::TensorDesc {
    return {.format = format, .rank = 4, .dimensions = {1, h, w, c}, .usage = lvk::TensorUsageBits_DataGraph};
  };
  const lvk::TensorDesc inDesc = desc(vgf.getInput(0).format, paddedHeight, width, inputStride);
  const lvk::TensorDesc outDesc = desc(vgf.getOutput(0).format, paddedHeight, width, outputStride);
  inputBuffer = createStorageBuffer(ctx, ctx->getTensorBufferSize(inDesc), nullptr, "Denoiser: input tensor");
  outputBuffer = createStorageBuffer(ctx, ctx->getTensorBufferSize(outDesc), nullptr, "Denoiser: output tensor");
  lvk::Result result;
  inputTensor = ctx->createTensorBufferAliasing(inputBuffer, 0, inDesc, "Denoiser: input tensor", &result);
  if (!result.isOk()) {
    LLOGW("Denoiser: cannot create the input tensor: %s\n", result.message);
    return false;
  }
  outputTensor = ctx->createTensorBufferAliasing(outputBuffer, 0, outDesc, "Denoiser: output tensor", &result);
  if (!result.isOk()) {
    LLOGW("Denoiser: cannot create the output tensor: %s\n", result.message);
    return false;
  }
  const lvk::TensorDesc boundInputs[] = {ctx->getTensorDesc(inputTensor)};
  const lvk::TensorDesc boundOutputs[] = {ctx->getTensorDesc(outputTensor)};
  const lvk::Holder<lvk::ShaderModuleHandle> smGraph =
      ctx->createShaderModule({vgf.getSpirv(), vgf.getSpirvSize(), lvk::Stage_DataGraph, "Denoiser: data graph"});
  graph = ctx->createDataGraphPipeline(
      {
          .smGraph = smGraph,
          .entryPoint = vgf.getEntryPoint(),
          .inputs = {boundInputs, 1},
          .outputs = {boundOutputs, 1},
          .constants = vgf.getConstants(),
          .debugName = "Denoiser: data graph",
      },
      &result);
  if (!result.isOk()) {
    LLOGW("Denoiser: cannot create the data graph pipeline: %s\n", result.message);
    return false;
  }
  return true;
}

bool NeuralDenoiser::Impl::initCooperative() {
  const CooperativeShape shape = queryCooperativeShape(ctx, quantized);
  if (!shape.m) {
    LLOGW("Denoiser: no 16x16 %s cooperative matrices with a fixed subgroup size\n", quantized ? "int8 x int8 -> int32" : "fp16 x fp16 -> fp32");
    return false;
  }
  // every convolution has weights and biases, and quantized, the multipliers and the shifts of its RESCALE
  const uint32_t perLayer = quantized ? 4 : 2;
  const lvk::Format weightFormat = quantized ? lvk::Format_R_I8 : lvk::Format_R_F16;
  const ldr::Span<const lvk::DataGraphConstant> constants = vgf.getConstants();
  if (constants.size() != perLayer * kNumLayers) {
    LLOGW("Denoiser: the model has %zu constants, the U-Net needs %u\n", constants.size(), perLayer * kNumLayers);
    return false;
  }
  auto constantById = [&](uint32_t id) -> const lvk::DataGraphConstant* {
    for (const lvk::DataGraphConstant& c : constants) {
      if (c.id == id) {
        return &c;
      }
    }
    return nullptr;
  };

  // the output channels of every layer, padded in memory to a multiple of 16
  std::vector<uint32_t> outputs(kNumLayers);
  for (uint32_t l = 0; l != kNumLayers; l++) {
    const lvk::DataGraphConstant* w = constantById(perLayer * l);
    if (!w || w->rank != 4 || w->dimensions[1] != 3 || w->dimensions[2] != 3 || w->format != weightFormat) {
      LLOGW("Denoiser: constant %u is not 3x3 weights\n", perLayer * l);
      return false;
    }
    outputs[l] = uint32_t(w->dimensions[0]);
  }
  inputStride = kChannelAlign;
  outputStride = alignUp(outputs.back(), kChannelAlign);
  auto paddedChannels = [&](int src) { return src == kInput ? inputStride : alignUp(outputs[size_t(src)], kChannelAlign); };
  auto realChannels = [&](int src) { return src == kInput ? 9u : outputs[size_t(src)]; };
  // every level keeps its rows 16 pixels aligned, so a 16-pixel tile never wraps into the next row
  auto rowStride = [&](int src) { return alignUp(width >> (src == kInput ? 0 : kTopology[src].level), 16); };
  rowStride0 = rowStride(kInput);
  // accumulators per subgroup: more did not help on an RTX 4090
  const uint32_t maxAccumulators = 8;

  const size_t elementSize = quantized ? 1 : 2;
  std::vector<uint8_t> packedWeights;
  std::vector<uint32_t> packedParams;
  activations.resize(kNumLayers);
  layers.resize(kNumLayers);
  for (uint32_t l = 0; l != kNumLayers; l++) {
    const LayerTopology& t = kTopology[l];
    const uint32_t h = paddedHeight >> t.level;
    const uint32_t w = width >> t.level;
    const uint32_t ws = alignUp(w, 16);
    const uint32_t c0 = realChannels(t.src0);
    const uint32_t c0p = paddedChannels(t.src0);
    const uint32_t c1 = t.src1 == kNone ? 0 : realChannels(t.src1);
    const uint32_t c1p = t.src1 == kNone ? 0 : paddedChannels(t.src1);
    const uint32_t cpad = c0p + c1p;
    const uint32_t nout = outputs[l];
    const uint32_t npad = alignUp(nout, kChannelAlign);
    const uint32_t nt = npad / 16;
    const uint32_t tk = shape.k;
    const uint32_t kpad = alignUp(cpad, tk);
    const uint32_t kt = kpad / tk;
    const lvk::DataGraphConstant* wc = constantById(perLayer * l);
    const lvk::DataGraphConstant* bc = constantById(perLayer * l + 1);
    const lvk::DataGraphConstant* mc = quantized ? constantById(perLayer * l + 2) : nullptr;
    const lvk::DataGraphConstant* sc = quantized ? constantById(perLayer * l + 3) : nullptr;
    if (uint32_t(wc->dimensions[3]) != c0 + c1 || !bc || uint32_t(bc->dimensions[0]) != nout ||
        (quantized && (!mc || !sc || uint32_t(mc->dimensions[0]) != nout || uint32_t(sc->dimensions[0]) != nout))) {
      LLOGW("Denoiser: layer %u has %lld inputs, the topology gives %u\n", l, (long long)wc->dimensions[3], c0 + c1);
      return false;
    }
    // B: one 16-column tile after another, TK x 16 each, for every tap and every TK rows of padded channels; the weights are OHWI
    Layer& layer = layers[l];
    layer.weightsOffset = packedWeights.size();
    layer.paramsOffset = packedParams.size() * sizeof(uint32_t);
    const size_t base = packedWeights.size();
    packedWeights.resize(base + size_t(9) * kpad * npad * elementSize, 0);
    const uint8_t* src = static_cast<const uint8_t*>(wc->data);
    // quantized, the input zero point of -128 goes into the biases: sum((q + 128) * w) = sum(q * w) + 128 * sum(w)
    std::vector<int64_t> weightSums(nout, 0);
    for (uint32_t o = 0; o != nout; o++) {
      for (uint32_t tap = 0; tap != 9; tap++) {
        for (uint32_t ci = 0; ci != c0 + c1; ci++) {
          const uint32_t cp = ci < c0 ? ci : c0p + (ci - c0);
          const size_t tile = (size_t(tap) * kt + cp / tk) * nt + o / 16;
          const size_t from = (size_t(o) * 9 + tap) * (c0 + c1) + ci;
          memcpy(&packedWeights[base + (tile * tk * 16 + (cp % tk) * 16 + o % 16) * elementSize], src + from * elementSize, elementSize);
          if (quantized) {
            weightSums[o] += int8_t(src[from]);
          }
        }
      }
    }
    if (quantized) {
      // the biases with the zero point folded in, then the RESCALE multipliers and shifts
      const int32_t* bias = static_cast<const int32_t*>(bc->data);
      const int32_t* multipliers = static_cast<const int32_t*>(mc->data);
      const int8_t* shifts = static_cast<const int8_t*>(sc->data);
      for (uint32_t o = 0; o != npad; o++) {
        packedParams.push_back(o < nout ? uint32_t(int32_t(bias[o] + 128 * weightSums[o])) : 0u);
      }
      for (uint32_t o = 0; o != npad; o++) {
        packedParams.push_back(o < nout ? uint32_t(multipliers[o]) : 0u);
      }
      for (uint32_t o = 0; o != npad; o++) {
        packedParams.push_back(o < nout ? uint32_t(int32_t(shifts[o])) : 2u);
      }
    } else {
      // the biases repeated over 16 rows, loaded straight into the accumulators
      const uint16_t* bias = static_cast<const uint16_t*>(bc->data);
      for (uint32_t row = 0; row != 16; row++) {
        for (uint32_t o = 0; o != npad; o++) {
          float v = o < nout ? halfToFloat(bias[o]) : 0.0f;
          uint32_t bits = 0;
          memcpy(&bits, &v, sizeof(bits));
          packedParams.push_back(bits);
        }
      }
    }
    while (packedWeights.size() % 64) {
      packedWeights.push_back(0);
    }
    while (packedParams.size() % 16) {
      packedParams.push_back(0);
    }

    // split the 16-channel output tiles between two subgroups for the wide layers, and give each subgroup as many rows as
    // the accumulator budget and shared memory allow
    const uint32_t sgn = nt >= 4 ? 2 : 1;
    const uint32_t sgm = 4 / sgn;
    const uint32_t nth = (nt + sgn - 1) / sgn;
    // as many channels staged at a time as shared memory allows (all of them where it can), in multiples of 32, with the
    // pixel stride padded by 16 bytes against bank conflicts
    const bool isFinal = l + 1 == kNumLayers;
    const uint32_t maxChunk = quantized ? 128 : 32;
    uint32_t mt = std::clamp(maxAccumulators / nth, 1u, 4u);
    uint32_t ch = 0;
    auto sharedSize = [&](uint32_t rows, uint32_t chunk) {
      return size_t(rows + 2) * (sgm * 16 + 2) * (chunk + 16 / elementSize) * elementSize + (quantized ? size_t(sgm) * sgn * 1024 : 0);
    };
    for (;; mt--) {
      for (ch = std::min(alignUp(kpad, 32), maxChunk); ch > 32 && sharedSize(mt, ch) > shape.maxSharedMemory; ch -= 32) {
      }
      if (mt == 1 || sharedSize(mt, ch) <= shape.maxSharedMemory) {
        break;
      }
    }
    const uint32_t chs = ch + uint32_t(16 / elementSize);
    char defines[768];
    snprintf(defines,
             sizeof(defines),
             "#define INT8 %u\n#define FINAL %u\n#define SGM %uu\n#define SGN %uu\n#define MT %uu\n#define NTH %uu\n#define SUBGROUP %uu\n"
             "#define TK %uu\n#define CH %uu\n#define CHS %uu\n#define H %uu\n#define W %uu\n#define WS %uu\n#define CPAD %uu\n"
             "#define KPAD %uu\n#define C0P %uu\n#define C1P %uu\n#define WS0 %uu\n#define WS1 %uu\n#define MODE0 %uu\n"
             "#define MODE1 %uu\n#define NPAD %uu\n#define RELU %uu\n",
             quantized ? 1u : 0u,
             isFinal ? 1u : 0u,
             sgm,
             sgn,
             mt,
             nth,
             shape.subgroupSize,
             tk,
             ch,
             chs,
             h,
             w,
             ws,
             cpad,
             kpad,
             c0p,
             c1p,
             rowStride(t.src0),
             t.src1 == kNone ? 1u : rowStride(t.src1),
             uint32_t(t.mode0),
             uint32_t(t.mode1),
             npad,
             t.relu ? 1u : 0u);
    // the layer constants go after the extensions
    std::string code = kConvShader;
    code.insert(code.find("\nlayout(local_size_x") + 1, defines);
    char name[64];
    snprintf(name, sizeof(name), "Denoiser: layer %u", l);
    lvk::ShaderModuleDesc desc(code.c_str(), lvk::Stage_Comp, name);
    layer.module = ctx->createShaderModule(desc);
    if (!layer.module.valid()) {
      LLOGW("Denoiser: cannot compile layer %u\n", l);
      return false;
    }
    layer.pipeline = ctx->createComputePipeline({.smComp = layer.module, .debugName = name});
    layer.groupsX = divUp(ws, sgm * 16);
    layer.groupsY = divUp(h, mt);
    layer.src0 = t.src0;
    layer.src1 = t.src1;
    // int8 activations, int16 outputs of the last layer
    activations[l] = createStorageBuffer(ctx, size_t(h) * ws * npad * (quantized ? (isFinal ? 2 : 1) : 2) + 64, nullptr, name);
    LLOGL("Denoiser: layer %2u %3ux%3u, %3u -> %3u channels, %u x %u subgroups, %u rows x %u tiles each, %u channels staged\n",
          l, w, h, cpad, npad, sgm, sgn, mt, nth, ch);
  }
  weights = createStorageBuffer(ctx, packedWeights.size(), packedWeights.data(), "Denoiser: weights");
  params = createStorageBuffer(ctx, packedParams.size() * 4, packedParams.data(), "Denoiser: layer parameters");
  inputBuffer = createStorageBuffer(ctx, size_t(paddedHeight) * rowStride0 * inputStride * elementSize + 64, nullptr, "Denoiser: input");
  LLOGL("Denoiser: %s cooperative matrices %ux%ux%u, subgroup %u, %zu KB of weights\n",
        quantized ? "int8" : "fp16",
        shape.m,
        shape.n,
        shape.k,
        shape.subgroupSize,
        packedWeights.size() / 1024);
  return true;
}

void NeuralDenoiser::record(lvk::ICommandBuffer& cmd,
                            lvk::BufferHandle film,
                            uint32_t accumulated,
                            lvk::TextureHandle diffuseAlbedo,
                            lvk::TextureHandle specularAlbedo,
                            lvk::TextureHandle normalRoughness) {
  Impl& d = *impl_;
  lvk::IContext* ctx = d.ctx;
  const bool isGraph = d.backend == NeuralBackend::DataGraph;
  const lvk::BufferHandle out = isGraph ? lvk::BufferHandle(d.outputBuffer) : lvk::BufferHandle(d.activations.back());
  struct Push {
    uint64_t film;
    uint64_t input;
    uint64_t output;
    uint64_t bins;
    uint64_t exposure;
    uint32_t width;
    uint32_t height;
    uint32_t paddedHeight;
    uint32_t inputStride;
    uint32_t outputStride;
    uint32_t diffuseAlbedo;
    uint32_t specularAlbedo;
    uint32_t normalRoughness;
    uint32_t numBinsX;
    uint32_t numBinsY;
    uint32_t accumulated;
    uint32_t rowStride;
    uint32_t quantized;
  } push = {
      .film = ctx->gpuAddress(film),
      .input = ctx->gpuAddress(d.inputBuffer),
      .output = ctx->gpuAddress(out),
      .bins = ctx->gpuAddress(d.binsBuffer),
      .exposure = ctx->gpuAddress(d.exposureBuffer),
      .width = d.width,
      .height = d.height,
      .paddedHeight = d.paddedHeight,
      .inputStride = d.inputStride,
      .outputStride = d.outputStride,
      .diffuseAlbedo = diffuseAlbedo.index(),
      .specularAlbedo = specularAlbedo.index(),
      .normalRoughness = normalRoughness.index(),
      .numBinsX = d.numBinsX,
      .numBinsY = d.numBinsY,
      .accumulated = accumulated,
      .rowStride = d.rowStride0,
      .quantized = d.quantized ? 1u : 0u,
  };
  const uint32_t slot = d.frame % Impl::kTimerSlots;
  if (d.frame >= Impl::kTimerSlots) {
    std::vector<uint64_t> ticks(d.marks);
    if (ctx->getQueryPoolResults(d.timer, slot * d.marks, d.marks, ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t)) &&
        ticks.back() > ticks.front()) {
      for (uint32_t i = 1; i != d.marks; i++) {
        d.timeSums[i] += double(ticks[i] - ticks[i - 1]) * ctx->getTimestampPeriodToMs();
      }
      d.timeSums[0] += double(ticks.back() - ticks.front()) * ctx->getTimestampPeriodToMs();
      d.timeCount++;
    }
    if (d.timeCount == Impl::kTimerReport) {
      LLOGL("Denoiser: %.3f ms (%s, average of %u frames)\n",
            d.timeSums[0] / d.timeCount,
            d.backend == NeuralBackend::DataGraph ? "data graph" : "cooperative matrices",
            d.timeCount);
      for (uint32_t i = 1; d.profile && i < d.marks && i < d.passNames.size(); i++) {
        if (d.passNames[i] != "-") {
          LLOGL("  %-24s %.3f ms\n", d.passNames[i].c_str(), d.timeSums[i] / d.timeCount);
        }
      }
      std::fill(d.timeSums.begin(), d.timeSums.end(), 0.0);
      d.timeCount = 0;
    }
  }
  d.frame++;
  uint32_t at = 0;
  cmd.cmdResetQueryPool(d.timer, slot * d.marks, d.marks);
  d.mark(cmd, slot, at, "");
  cmd.cmdPushDebugGroupLabel("Neural denoiser", 0xff00ffff);
  cmd.cmdBindComputePipeline(d.bins);
  cmd.cmdPushConstants(push);
  cmd.cmdDispatch({divUp(d.numBinsX, 8), divUp(d.numBinsY, 8), 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(d.autoexposure);
  cmd.cmdPushConstants(push);
  cmd.cmdDispatch({1, 1, 1});
  barrierComputeToCompute(cmd);
  d.mark(cmd, slot, at, "autoexposure");
  cmd.cmdBindComputePipeline(d.input);
  cmd.cmdPushConstants(push);
  lvk::TextureHandle guides[] = {diffuseAlbedo, specularAlbedo, normalRoughness};
  cmd.cmdDispatch({divUp(d.width, 8), divUp(d.paddedHeight, 8), 1}, {.sampledImages = guides});
  barrierComputeToCompute(cmd);
  d.mark(cmd, slot, at, "input");
  if (isGraph) {
    const lvk::TensorHandle inputs[] = {d.inputTensor};
    const lvk::TensorHandle outputs[] = {d.outputTensor};
    cmd.cmdDispatchDataGraph(d.graph, inputs, outputs);
    d.mark(cmd, slot, at, "graph");
  } else {
    struct LayerPush {
      uint64_t src0;
      uint64_t src1;
      uint64_t dst;
      uint64_t weights;
      uint64_t params;
    };
    auto source = [&](int src) -> uint64_t {
      if (src == kNone) {
        return ctx->gpuAddress(d.inputBuffer);
      }
      return src == kInput ? ctx->gpuAddress(d.inputBuffer) : ctx->gpuAddress(d.activations[size_t(src)]);
    };
    for (size_t l = 0; l != d.layers.size(); l++) {
      const Impl::Layer& layer = d.layers[l];
      const LayerPush lp = {
          .src0 = source(layer.src0),
          .src1 = source(layer.src1),
          .dst = ctx->gpuAddress(d.activations[l]),
          .weights = ctx->gpuAddress(d.weights) + layer.weightsOffset,
          .params = ctx->gpuAddress(d.params) + layer.paramsOffset,
      };
      cmd.cmdBindComputePipeline(layer.pipeline);
      cmd.cmdPushConstants(lp);
      cmd.cmdDispatch({layer.groupsX, layer.groupsY, 1});
      barrierComputeToCompute(cmd);
      char name[32];
      snprintf(name, sizeof(name), "layer %zu", l);
      d.mark(cmd, slot, at, name);
    }
  }
  cmd.cmdBindComputePipeline(d.output);
  cmd.cmdPushConstants(push);
  if (isGraph) {
    lvk::TensorHandle tensors[] = {d.outputTensor};
    cmd.cmdDispatch({divUp(d.width, 8), divUp(d.height, 8), 1}, {.tensors = tensors});
  } else {
    cmd.cmdDispatch({divUp(d.width, 8), divUp(d.height, 8), 1});
  }
  barrierComputeToCompute(cmd);
  cmd.cmdPopDebugGroupLabel();
  if (d.profile) {
    d.mark(cmd, slot, at, "output");
    while (at < d.marks) {
      d.mark(cmd, slot, at, "-");
    }
  } else {
    cmd.cmdWriteTimestamp(d.timer, slot * d.marks + 1);
  }
}

bool NeuralDenoiser::dump(const char* path) const {
  const Impl& d = *impl_;
  const bool isGraph = d.backend == NeuralBackend::DataGraph;
  const size_t inSize = size_t(d.paddedHeight) * d.rowStride0 * d.inputStride * (d.quantized ? 1 : 2);
  const size_t outSize = size_t(d.paddedHeight) * d.rowStride0 * d.outputStride * 2;
  std::vector<uint8_t> in(inSize);
  std::vector<uint8_t> out(outSize);
  float exposure = 0.0f;
  d.ctx->wait({});
  if (!downloadBuffer(d.ctx, d.inputBuffer, in.data(), inSize, 0) ||
      !downloadBuffer(d.ctx, isGraph ? lvk::BufferHandle(d.outputBuffer) : lvk::BufferHandle(d.activations.back()), out.data(), outSize, 0) ||
      !downloadBuffer(d.ctx, d.exposureBuffer, &exposure, sizeof(exposure), 0)) {
    return false;
  }
  for (const auto& [suffix, data] : {std::pair<const char*, const std::vector<uint8_t>*>{".in.f16", &in}, {".out.f16", &out}}) {
    FILE* f = fopen((std::string(path) + suffix).c_str(), "wb");
    if (!f) {
      return false;
    }
    fwrite(data->data(), 1, data->size(), f);
    fclose(f);
  }
  LLOGL("Denoiser: dumped %ux%u, %u input and %u output channels, exposure %f, to %s.{in,out}.f16\n",
        d.width,
        d.paddedHeight,
        d.inputStride,
        d.outputStride,
        exposure,
        path);
  return true;
}

} // namespace npt
