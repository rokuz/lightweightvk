/*
 * LightweightVK
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "Bistro.h"

enum MotionOp : uint32_t {
  MotionOp_Conv = 0,
  MotionOp_Quant,
  MotionOp_Resid,
  MotionOp_Norm,
  MotionOp_Attn,
  MotionOp_Add,
  MotionOp_Clamp,
  MotionOp_Select,
  MotionOp_Concat,
  MotionOp_Slice,
  MotionOp_Upsample,
  MotionOp_Reshape,
  MotionOp_NormStats = 100,
  MotionOp_Split,
  MotionOp_CopyIn,
  MotionOp_CopyOut,
};

enum MotionKind : uint32_t {
  MotionKind_I8 = 0,
  MotionKind_U8,
  MotionKind_I16,
  MotionKind_I32,
};

struct MotionArray {
  uint32_t elementSize = 0;
  uint32_t count = 0;
  const uint8_t* data = nullptr;
};

struct MotionTensor {
  uint32_t rows = 0;
  uint32_t channels = 0;
  uint32_t kind = 0;
  std::vector<int32_t> constant;
};

struct MotionPort {
  std::string name;
  uint32_t tensor = 0;
  std::vector<double> scale;
};

struct MotionOperation {
  uint32_t type = 0;
  uint32_t out = 0;
  uint32_t numInputs = 0;
  uint32_t inputs[3] = {};
  int32_t params[8] = {};
  std::vector<MotionArray> arrays;
};

struct MotionProgram {
  std::string name;
  std::vector<MotionTensor> tensors;
  std::vector<MotionOperation> ops;
  std::vector<MotionPort> inputs;
  std::vector<MotionPort> outputs;
};

struct MotionModel {
  std::vector<uint8_t> file;
  std::vector<MotionProgram> programs;
  std::vector<std::pair<std::string, std::vector<int32_t>>> glue;
  std::vector<std::pair<std::string, std::vector<double>>> constants;

  const std::vector<double>& constant(const char* name) const {
    for (const std::pair<std::string, std::vector<double>>& g : constants) {
      if (g.first == name) {
        return g.second;
      }
    }
    LVK_ASSERT(false);
    return constants[0].second;
  }

  const std::vector<int32_t>& array(const char* name) const {
    for (const std::pair<std::string, std::vector<int32_t>>& g : glue) {
      if (g.first == name) {
        return g.second;
      }
    }
    LVK_ASSERT(false);
    return glue[0].second;
  }
};

class MotionReader final {
 public:
  MotionReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  template<typename T>
  T read() {
    T v = {};
    if (pos_ + sizeof(T) <= size_) {
      memcpy(&v, data_ + pos_, sizeof(T));
    } else {
      isValid_ = false;
    }
    pos_ += sizeof(T);
    return v;
  }
  const uint8_t* bytes(size_t count) {
    const uint8_t* p = data_ + std::min(pos_, size_);
    isValid_ = isValid_ && pos_ + count <= size_;
    pos_ += count;
    return p;
  }
  std::string name16() {
    const uint8_t* p = bytes(16);
    return isValid_ ? std::string((const char*)p, strnlen((const char*)p, 16)) : std::string();
  }
  MotionArray array() {
    const uint32_t elementSize = read<uint32_t>();
    const uint32_t count = read<uint32_t>();
    const size_t numBytes = size_t(elementSize) * count;
    return {.elementSize = elementSize, .count = count, .data = bytes((numBytes + 3) / 4 * 4)};
  }
  bool isValid() const {
    return isValid_;
  }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  size_t pos_ = 0;
  bool isValid_ = true;
};

inline bool loadMotionModel(std::vector<uint8_t>&& file, MotionModel& model) {
  model.file = std::move(file);
  MotionReader r(model.file.data(), model.file.size());
  if (r.read<uint32_t>() != 0x3151424d || r.read<uint32_t>() != 1) {
    return false;
  }
  model.programs.resize(r.read<uint32_t>());
  for (MotionProgram& p : model.programs) {
    p.name = r.name16();
    p.tensors.resize(r.read<uint32_t>());
    p.ops.resize(r.read<uint32_t>());
    p.inputs.resize(r.read<uint32_t>());
    p.outputs.resize(r.read<uint32_t>());
    if (!r.isValid()) {
      return false;
    }
    for (MotionTensor& t : p.tensors) {
      t.rows = r.read<uint32_t>();
      t.channels = r.read<uint32_t>();
      t.kind = r.read<uint32_t>();
      const uint32_t numConstants = r.read<uint32_t>();
      const uint8_t* data = r.bytes(size_t(numConstants) * 4);
      if (!r.isValid()) {
        return false;
      }
      t.constant.resize(numConstants);
      memcpy(t.constant.data(), data, size_t(numConstants) * 4);
    }
    for (std::vector<MotionPort>* ports : {&p.inputs, &p.outputs}) {
      for (MotionPort& port : *ports) {
        port.name = r.name16();
        port.tensor = r.read<uint32_t>();
        const bool hasScale = r.read<uint32_t>() != 0;
        if (!r.isValid() || port.tensor >= p.tensors.size()) {
          return false;
        }
        if (hasScale) {
          port.scale.resize(p.tensors[port.tensor].channels);
          const uint8_t* data = r.bytes(port.scale.size() * 8);
          if (!r.isValid()) {
            return false;
          }
          memcpy(port.scale.data(), data, port.scale.size() * 8);
        }
      }
    }
    for (MotionOperation& o : p.ops) {
      o.type = r.read<uint32_t>();
      o.out = r.read<uint32_t>();
      o.numInputs = r.read<uint32_t>();
      for (uint32_t& i : o.inputs) {
        i = r.read<uint32_t>();
      }
      for (int32_t& v : o.params) {
        v = r.read<int32_t>();
      }
      o.arrays.resize(std::min(r.read<uint32_t>(), 8u));
      for (MotionArray& a : o.arrays) {
        a = r.array();
      }
      if (!r.isValid()) {
        return false;
      }
    }
  }
  model.glue.resize(r.read<uint32_t>());
  for (std::pair<std::string, std::vector<int32_t>>& g : model.glue) {
    g.first = r.name16();
    const MotionArray a = r.array();
    if (!r.isValid() || a.elementSize != 4) {
      return false;
    }
    g.second.resize(a.count);
    memcpy(g.second.data(), a.data, size_t(a.count) * 4);
  }
  model.constants.resize(r.read<uint32_t>());
  for (std::pair<std::string, std::vector<double>>& g : model.constants) {
    g.first = r.name16();
    const MotionArray a = r.array();
    if (!r.isValid() || a.elementSize != 8) {
      return false;
    }
    g.second.resize(a.count);
    memcpy(g.second.data(), a.data, size_t(a.count) * 8);
  }
  return r.isValid();
}

const char* kCodeMotionCommon = R"(
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_control_flow_attributes : require

layout(std430, buffer_reference) buffer Ints {
  int v[];
};
layout(std430, buffer_reference) buffer Bytes {
  int8_t v[];
};

layout(push_constant) uniform PushConstants {
  Ints acts;
  Ints params;
  Bytes weights;
  Bytes stage;
  Ints io;
  uint op;
  uint opsAt;
} pc;

#define OP(i) pc.params.v[pc.opsAt + pc.op * 32u + uint(i)]
#define PARAM(i) OP(9 + (i))
#define ARRAY(i) OP(17 + (i))

const int kOp_Quant = 1;
const int kOp_Resid = 2;
const int kOp_Norm = 3;
const int kOp_Attn = 4;
const int kOp_Add = 5;
const int kOp_Clamp = 6;
const int kOp_Select = 7;
const int kOp_Concat = 8;
const int kOp_Slice = 9;
const int kOp_Upsample = 10;
const int kOp_NormStats = 100;
const int kOp_Split = 101;
const int kOp_CopyIn = 102;
const int kOp_CopyOut = 103;
const int kKind_U8 = 1;
const int kKind_I16 = 2;

int rescale(int value, int multiplier, int shift) {
  int hi;
  int lo;
  imulExtended(value, multiplier, hi, lo);
  uint carry;
  const uint low = uaddCarry(uint(lo), shift <= 32 ? 1u << (shift - 1) : 0u, carry);
  const int high = hi + int(carry) + (shift > 32 ? 1 << (shift - 33) : 0);
  if (shift >= 32) {
    return high >> (shift - 32);
  }
  const int top = high >> shift;
  const int bottom = int((low >> shift) | (uint(high) << (32 - shift)));
  return top == (bottom >> 31) ? bottom : (high < 0 ? -2147483647 - 1 : 2147483647);
}
)";

const char* kCodeMotionOpsCS = R"(
layout (local_size_x = 64) in;

const int kNormMax = 1 << 19;
const int kVMax = (1 << 25) - 1;

int normInput(int at, int c) {
  const int x = clamp(rescale(pc.acts.v[OP(2) + at], pc.params.v[ARRAY(0) + c], pc.params.v[ARRAY(1) + c]), -kNormMax, kNormMax);
  const int a = clamp(rescale(pc.acts.v[OP(3) + at], pc.params.v[ARRAY(2) + c], pc.params.v[ARRAY(3) + c]), -kNormMax, kNormMax);
  return x + a;
}

void normStats(int row) {
  const int channels = OP(6);
  int sum = 0;
  for (int c = 0; c != channels; c++) {
    sum += normInput(row * channels + c, c);
  }
  const int mean = (sum + channels / 2) >> findMSB(channels);
  int v = 0;
  for (int c = 0; c != channels; c++) {
    const int d = clamp(normInput(row * channels + c, c) - mean, -32767, 32767);
    v += (d * d + 2048) >> 12;
  }
  const uint value = uint((min(v, kVMax) << 6) + PARAM(0));
  uint r = 1u << ((findMSB(value) + 2) >> 1);
  for (int i = 0; i != 4; i++) {
    r = (r + value / r) >> 1;
  }
  pc.acts.v[OP(26) + 2 * row] = mean;
  pc.acts.v[OP(26) + 2 * row + 1] = int(r);
}

void attention(int index) {
  const int rows = OP(5);
  const int heads = PARAM(0);
  const int e = OP(6);
  const int d = e / heads;
  const int h = index / rows;
  const int s = index % rows;
  if (h >= heads) {
    return;
  }
  const int stride = 3 * e;
  const int q = OP(2) + s * stride + h * d;
  int logits[32];
  int best = -2147483647 - 1;
  for (int t = 0; t != rows; t++) {
    const int k = OP(2) + t * stride + e + h * d;
    int l = 0;
    for (int j = 0; j != d; j++) {
      l += pc.acts.v[q + j] * pc.acts.v[k + j];
    }
    if (OP(3) >= 0) {
      l -= pc.acts.v[OP(3) + t] << 30;
    }
    logits[t] = l;
    best = max(best, l);
  }
  int total = 0;
  for (int t = 0; t != rows; t++) {
    const int z = clamp(rescale(min(best - logits[t], 1 << 30), pc.params.v[ARRAY(0) + h], pc.params.v[ARRAY(1) + h]), 0, 65535);
    const int x = 65535 - z;
    const int i = x >> 7;
    const int f = x & 127;
    logits[t] = (kExp[i] << 7) + (kExp[i + 1] - kExp[i]) * f;
    total += logits[t];
  }
  for (int t = 0; t != rows; t++) {
    logits[t] = int(uint(logits[t] * 255 + (total >> 1)) / uint(total));
  }
  for (int j = 0; j != d; j++) {
    int o = 0;
    for (int t = 0; t != rows; t++) {
      o += logits[t] * pc.acts.v[OP(2) + t * stride + 2 * e + h * d + j];
    }
    const int c = h * d + j;
    pc.acts.v[OP(1) + s * e + c] = clamp(rescale(o, pc.params.v[ARRAY(2) + c], pc.params.v[ARRAY(3) + c]), -128, 127);
  }
}

void split(int index) {
  const int stride = OP(28);
  if (index >= OP(27) * stride) {
    return;
  }
  const int row = index / stride - OP(29);
  const int c = index % stride;
  const bool isValid = row >= 0 && row < OP(7) && c < OP(8);
  const int x = isValid ? pc.acts.v[OP(2) + row * OP(8) + c] : 0;
  int hi = OP(25) == kKind_U8 ? x - 128 : x;
  int lo = 0;
  if (OP(25) == kKind_I16) {
    hi = clamp((x + 128) >> 8, -128, 127);
    lo = clamp(x - 256 * hi, -128, 127);
  }
  pc.stage.v[index] = int8_t(hi);
  if (PARAM(2) != 0) {
    pc.stage.v[OP(30) + index] = int8_t(lo);
  }
}

void main() {
  const int type = OP(0);
  const int index = int(gl_GlobalInvocationID.x);
  const int rows = OP(5);
  const int channels = OP(6);
  if (type == kOp_Attn) {
    attention(index);
    return;
  }
  if (type == kOp_Split) {
    split(index);
    return;
  }
  if (type == kOp_NormStats) {
    if (index < rows) {
      normStats(index);
    }
    return;
  }
  if (index >= rows * channels) {
    return;
  }
  const int row = index / channels;
  const int c = index % channels;
  const int dst = OP(1) + index;
  if (type == kOp_Quant) {
    const int a = pc.acts.v[OP(2) + index];
    int y = rescale(a, pc.params.v[ARRAY(0) + c], pc.params.v[ARRAY(1) + c]);
    if (PARAM(2) != 0) {
      y = max(y, rescale(a, pc.params.v[ARRAY(2) + c], pc.params.v[ARRAY(3) + c]));
    }
    y = clamp(y, PARAM(0), PARAM(1));
    pc.acts.v[dst] = OP(3) >= 0 ? y * pc.acts.v[OP(3) + row] : y;
  } else if (type == kOp_Resid) {
    const int r = clamp(rescale(pc.acts.v[OP(3) + index], pc.params.v[ARRAY(0) + c], pc.params.v[ARRAY(1) + c]), -(1 << 30), 1 << 30);
    const int y = clamp(pc.acts.v[OP(2) + index] + r, -32768, 32767);
    pc.acts.v[dst] = OP(4) >= 0 ? y * pc.acts.v[OP(4) + row] : y;
  } else if (type == kOp_Norm) {
    const int d = clamp(normInput(index, c) - pc.acts.v[OP(26) + 2 * row], -32767, 32767);
    const int n = int(uint(abs(d) << 15) / uint(pc.acts.v[OP(26) + 2 * row + 1])) * (d < 0 ? -1 : 1);
    const int g = rescale(n, pc.params.v[ARRAY(4) + c], pc.params.v[ARRAY(5) + c]) * pc.params.v[ARRAY(6) + c];
    pc.acts.v[dst] = clamp(g + pc.params.v[ARRAY(7) + c], -32768, 32767);
  } else if (type == kOp_Add) {
    pc.acts.v[dst] = clamp(pc.acts.v[OP(2) + index] + pc.acts.v[OP(3) + index], -32768, 32767);
  } else if (type == kOp_Clamp) {
    const int y = clamp(pc.acts.v[OP(2) + index], PARAM(0), PARAM(1));
    pc.acts.v[dst] = OP(3) >= 0 ? y * pc.acts.v[OP(3) + row] : y;
  } else if (type == kOp_Select) {
    const int groups = PARAM(0);
    const int m = pc.acts.v[OP(2) + row * groups + c / (channels / groups)];
    pc.acts.v[dst] = pc.acts.v[(m != 0 ? OP(3) : OP(4)) + index];
  } else if (type == kOp_Concat) {
    if (PARAM(0) != 0) {
      const int c0 = PARAM(1);
      const int c1 = PARAM(2);
      const int c2 = channels - c0 - c1;
      pc.acts.v[dst] = c < c0 ? pc.acts.v[OP(2) + row * c0 + c] : c < c0 + c1 ? pc.acts.v[OP(3) + row * c1 + c - c0] : pc.acts.v[OP(4) + row * c2 + c - c0 - c1];
    } else {
      const int r0 = PARAM(1);
      const int r1 = PARAM(2);
      pc.acts.v[dst] = row < r0 ? pc.acts.v[OP(2) + index] : row < r0 + r1 ? pc.acts.v[OP(3) + index - r0 * channels] : pc.acts.v[OP(4) + index - (r0 + r1) * channels];
    }
  } else if (type == kOp_Slice) {
    pc.acts.v[dst] = pc.acts.v[OP(2) + PARAM(0) * channels + index];
  } else if (type == kOp_Upsample) {
    pc.acts.v[dst] = pc.acts.v[OP(2) + (row / 2) * channels + c];
  } else if (type == kOp_CopyIn) {
    pc.acts.v[dst] = pc.io.v[OP(2) + index];
  } else if (type == kOp_CopyOut) {
    pc.io.v[dst] = pc.acts.v[OP(2) + index];
  }
}
)";

const char* kCodeMotionConvCS = R"(
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require

layout (local_size_x = SUBGROUP) in;

shared int sMajor[TILE_M * TILE_N];
shared int sMinor[TILE_M * TILE_N];

void main() {
  if (gl_SubgroupID != 0u) {
    return;
  }
  const uint n0 = gl_WorkGroupID.x * TILE_N;
  const uint s0 = gl_WorkGroupID.y * TILE_M;
  const uint taps = uint(PARAM(0));
  const uint dilation = uint(PARAM(1));
  const uint stride = uint(OP(28));
  const uint outStride = uint(OP(31));
  coopmat<int, gl_ScopeSubgroup, TILE_M, TILE_N, gl_MatrixUseAccumulator> major = coopmat<int, gl_ScopeSubgroup, TILE_M, TILE_N, gl_MatrixUseAccumulator>(0);
#if PIECES == 3
  coopmat<int, gl_ScopeSubgroup, TILE_M, TILE_N, gl_MatrixUseAccumulator> minor = coopmat<int, gl_ScopeSubgroup, TILE_M, TILE_N, gl_MatrixUseAccumulator>(0);
#endif
  for (uint t = 0u; t != taps; t++) {
    const uint rowAt = (s0 + t * dilation) * stride;
    const uint weightAt = t * stride * outStride + n0;
    for (uint k = 0u; k < stride; k += TILE_K) {
      coopmat<int8_t, gl_ScopeSubgroup, TILE_M, TILE_K, gl_MatrixUseA> a;
      coopMatLoad(a, pc.stage.v, rowAt + k, stride, gl_CooperativeMatrixLayoutRowMajor);
      coopmat<int8_t, gl_ScopeSubgroup, TILE_K, TILE_N, gl_MatrixUseB> b;
      coopMatLoad(b, pc.weights.v, uint(ARRAY(0)) + weightAt + k * outStride, outStride, gl_CooperativeMatrixLayoutRowMajor);
      major = coopMatMulAdd(a, b, major);
#if PIECES == 3
      coopmat<int8_t, gl_ScopeSubgroup, TILE_M, TILE_K, gl_MatrixUseA> al;
      coopMatLoad(al, pc.stage.v, uint(OP(30)) + rowAt + k, stride, gl_CooperativeMatrixLayoutRowMajor);
      minor = coopMatMulAdd(al, b, minor);
      coopmat<int8_t, gl_ScopeSubgroup, TILE_K, TILE_N, gl_MatrixUseB> bl;
      coopMatLoad(bl, pc.weights.v, uint(ARRAY(1)) + weightAt + k * outStride, outStride, gl_CooperativeMatrixLayoutRowMajor);
      minor = coopMatMulAdd(a, bl, minor);
#endif
    }
  }
  coopMatStore(major, sMajor, 0u, TILE_N, gl_CooperativeMatrixLayoutRowMajor);
#if PIECES == 3
  coopMatStore(minor, sMinor, 0u, TILE_N, gl_CooperativeMatrixLayoutRowMajor);
#endif
  subgroupMemoryBarrierShared();
  subgroupBarrier();
  const uint rows = uint(OP(5));
  const uint channels = uint(OP(6));
  for (uint i = gl_SubgroupInvocationID; i < TILE_M * TILE_N; i += gl_SubgroupSize) {
    const uint row = s0 + i / TILE_N;
    const uint c = n0 + i % TILE_N;
    if (row < rows && c < channels) {
      int acc = sMajor[i] + pc.params.v[ARRAY(2) + c];
#if PIECES == 3
      acc += (sMinor[i] + 128) >> 8;
#endif
      pc.acts.v[uint(OP(1)) + row * channels + c] = acc;
    }
  }
}
)";

struct MotionPipelines {
  lvk::CooperativeMatrixShape tile;
  lvk::Holder<lvk::ShaderModuleHandle> smOps;
  lvk::Holder<lvk::ShaderModuleHandle> smConv[2];
  lvk::Holder<lvk::ComputePipelineHandle> ops;
  lvk::Holder<lvk::ComputePipelineHandle> conv[2];

  bool create(lvk::IContext* ctx, const std::vector<int32_t>& exponents) {
    tile = lvk::getCooperativeMatrixShape(*ctx, lvk::Format_R_I8, lvk::Format_R_I8, lvk::Format_R_I32, 32);
    if (!tile.m || exponents.size() != 513) {
      return false;
    }
    VkPhysicalDeviceVulkan13Properties properties13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceProperties2 properties2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &properties13};
    vkGetPhysicalDeviceProperties2(lvk::getVkPhysicalDevice(ctx), &properties2);
    std::string table = "const int kExp[513] = int[513](";
    for (int i = 0; i != 513; i++) {
      table += std::to_string(exponents[i]) + (i == 512 ? ");\n" : ",");
    }
    const std::string codeOps = std::string(kCodeMotionCommon) + table + kCodeMotionOpsCS;
    smOps = ctx->createShaderModule({codeOps.c_str(), lvk::Stage_Comp, "Shader Module: motion ops (comp)"});
    ops = ctx->createComputePipeline({.smComp = smOps, .debugName = "Pipeline: motion ops"});
    for (uint32_t i = 0; i != 2; i++) {
      const std::string defines = "#define TILE_M " + std::to_string(tile.m) + "u\n#define TILE_N " + std::to_string(tile.n) +
                                  "u\n#define TILE_K " + std::to_string(tile.k) + "u\n#define SUBGROUP " +
                                  std::to_string(properties13.maxSubgroupSize) + "\n#define PIECES " + std::to_string(i ? 3 : 1) + "\n";
      const std::string code = std::string(kCodeMotionCommon) + defines + kCodeMotionConvCS;
      smConv[i] = ctx->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: motion conv (comp)"});
      conv[i] = ctx->createComputePipeline({.smComp = smConv[i], .debugName = "Pipeline: motion conv"});
    }
    return true;
  }
};

struct IMotionRuntime {
  virtual ~IMotionRuntime() = default;
  virtual int32_t* port(const char* name, uint32_t* count = nullptr) const = 0;
  virtual void flushInputs() const = 0;
  virtual void fetchOutputs() const {}
  virtual uint32_t numSteps() const = 0;
  virtual bool isGraphicsQueueOnly() const {
    return false;
  }
  virtual void dispatch(lvk::ICommandBuffer& buf, uint32_t first, uint32_t count, bool isDumping = false) const = 0;
};

class MotionCooperative final : public IMotionRuntime {
 public:
  bool create(lvk::IContext* ctx, const MotionProgram& program, const MotionPipelines& pipelines) {
    ctx_ = ctx;
    program_ = &program;
    pipelines_ = &pipelines;
    const lvk::CooperativeMatrixShape tile = pipelines.tile;
    const uint32_t numTensors = uint32_t(program.tensors.size());
    offsets_.assign(numTensors, ~0u);
    std::vector<uint32_t> alias(numTensors, ~0u);
    for (const MotionOperation& o : program.ops) {
      if (o.type == MotionOp_Reshape) {
        alias[o.out] = o.inputs[0];
      }
    }
    uint32_t numActs = 0;
    for (uint32_t i = 0; i != numTensors; i++) {
      if (alias[i] == ~0u) {
        offsets_[i] = numActs;
        numActs += program.tensors[i].rows * program.tensors[i].channels;
      } else {
        offsets_[i] = offsets_[alias[i]];
      }
    }
    uint32_t maxNormRows = 0;
    for (const MotionOperation& o : program.ops) {
      if (o.type == MotionOp_Norm) {
        maxNormRows = std::max(maxNormRows, program.tensors[o.out].rows);
      }
    }
    const uint32_t scratch = numActs;
    numActs += 2 * maxNormRows;
    numActs_ = numActs;
    std::vector<int32_t> acts(numActs, 0);
    for (uint32_t i = 0; i != numTensors; i++) {
      const MotionTensor& t = program.tensors[i];
      if (!t.constant.empty()) {
        memcpy(&acts[offsets_[i]], t.constant.data(), t.constant.size() * sizeof(int32_t));
      }
    }
    std::vector<int32_t> params;
    std::vector<int8_t> weights;
    std::vector<int32_t> descs;
    uint32_t maxStage = 4;
    uint32_t numIO = 0;
    const auto addDesc = [&](uint32_t type, uint32_t out, uint32_t rows, uint32_t channels) -> int32_t* {
      descs.resize(descs.size() + 32, 0);
      int32_t* d = &descs[descs.size() - 32];
      d[0] = int32_t(type);
      d[1] = int32_t(out);
      d[2] = d[3] = d[4] = -1;
      d[5] = int32_t(rows);
      d[6] = int32_t(channels);
      d[26] = int32_t(scratch);
      return d;
    };
    const auto addStep = [&](uint32_t pipeline, uint32_t x, uint32_t y) {
      steps_.push_back({.pipeline = pipeline, .op = uint32_t(descs.size() / 32 - 1), .x = x, .y = y});
    };
    const auto addArrays = [&](int32_t* d, const MotionOperation& o, uint32_t first) {
      for (uint32_t i = first; i != o.arrays.size(); i++) {
        const MotionArray& a = o.arrays[i];
        LVK_ASSERT(a.elementSize == 4);
        d[17 + i] = int32_t(params.size());
        params.resize(params.size() + a.count);
        memcpy(&params[params.size() - a.count], a.data, size_t(a.count) * 4);
      }
    };
    for (const MotionPort& port : program.inputs) {
      const MotionTensor& t = program.tensors[port.tensor];
      int32_t* d = addDesc(MotionOp_CopyIn, offsets_[port.tensor], t.rows, t.channels);
      d[2] = int32_t(numIO);
      addStep(0, (t.rows * t.channels + 63) / 64, 1);
      ports_.push_back({.name = port.name, .offset = numIO, .count = t.rows * t.channels});
      numIO += t.rows * t.channels;
    }
    for (const MotionOperation& o : program.ops) {
      const MotionTensor& out = program.tensors[o.out];
      const MotionTensor& in = program.tensors[o.inputs[0]];
      if (o.type == MotionOp_Reshape) {
        continue;
      }
      if (o.type == MotionOp_Conv) {
        const uint32_t taps = uint32_t(o.params[0]);
        const uint32_t dilation = uint32_t(o.params[1]);
        const bool hasLow = o.params[2] != 0;
        const bool hasLowWeights = o.params[3] != 0;
        LVK_ASSERT(hasLow == hasLowWeights);
        const uint32_t pad = (taps / 2) * dilation;
        const uint32_t stride = (in.channels + tile.k - 1) / tile.k * tile.k;
        const uint32_t outStride = (out.channels + tile.n - 1) / tile.n * tile.n;
        const uint32_t rowTiles = (in.rows + tile.m - 1) / tile.m;
        const uint32_t stagedRows = rowTiles * tile.m + 2 * pad;
        maxStage = std::max(maxStage, stagedRows * stride * 2);
        int32_t* s = addDesc(MotionOp_Split, 0, in.rows, in.channels);
        s[2] = int32_t(offsets_[o.inputs[0]]);
        s[7] = int32_t(in.rows);
        s[8] = int32_t(in.channels);
        s[9 + 2] = hasLow ? 1 : 0;
        s[25] = int32_t(in.kind);
        s[27] = int32_t(stagedRows);
        s[28] = int32_t(stride);
        s[29] = int32_t(pad);
        s[30] = int32_t(stagedRows * stride);
        addStep(0, (stagedRows * stride + 63) / 64, 1);
        const size_t numWeights = size_t(taps) * stride * outStride;
        const size_t highAt = weights.size();
        weights.resize(weights.size() + numWeights * (hasLowWeights ? 2 : 1), 0);
        const MotionArray& high = o.arrays[0];
        const MotionArray& bias = o.arrays[hasLowWeights ? 2 : 1];
        LVK_ASSERT(high.count == out.channels * taps * in.channels && bias.count == out.channels);
        std::vector<int32_t> rowSums(out.channels, 0);
        for (uint32_t piece = 0; piece != (hasLowWeights ? 2u : 1u); piece++) {
          const int8_t* src = (const int8_t*)o.arrays[piece].data;
          int8_t* dst = &weights[highAt + piece * numWeights];
          for (uint32_t n = 0; n != out.channels; n++) {
            for (uint32_t t = 0; t != taps; t++) {
              const int8_t* row = src + (size_t(n) * taps + t) * in.channels;
              for (uint32_t c = 0; c != in.channels; c++) {
                dst[(size_t(t) * stride + c) * outStride + n] = row[c];
                rowSums[n] += piece ? 0 : row[c];
              }
            }
          }
        }
        int32_t* d = addDesc(MotionOp_Conv, offsets_[o.out], out.rows, out.channels);
        d[9] = int32_t(taps);
        d[10] = int32_t(dilation);
        d[17] = int32_t(highAt);
        d[18] = int32_t(highAt + numWeights);
        d[19] = int32_t(params.size());
        d[28] = int32_t(stride);
        d[30] = int32_t(stagedRows * stride);
        d[31] = int32_t(outStride);
        for (uint32_t n = 0; n != out.channels; n++) {
          int32_t b = 0;
          memcpy(&b, bias.data + size_t(n) * 4, 4);
          params.push_back(b + (in.kind == MotionKind_U8 ? 128 * rowSums[n] : 0));
        }
        addStep(hasLow ? 2 : 1, outStride / tile.n, rowTiles);
        continue;
      }
      if (o.type == MotionOp_Norm) {
        int32_t* s = addDesc(MotionOp_NormStats, 0, out.rows, out.channels);
        s[2] = int32_t(offsets_[o.inputs[0]]);
        s[3] = int32_t(offsets_[o.inputs[1]]);
        s[9] = o.params[0];
        addArrays(s, o, 0);
        const int32_t arrays[8] = {s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24]};
        addStep(0, (out.rows + 63) / 64, 1);
        int32_t* d = addDesc(MotionOp_Norm, offsets_[o.out], out.rows, out.channels);
        d[2] = int32_t(offsets_[o.inputs[0]]);
        d[3] = int32_t(offsets_[o.inputs[1]]);
        memcpy(d + 17, arrays, sizeof(arrays));
        addStep(0, (out.rows * out.channels + 63) / 64, 1);
        continue;
      }
      int32_t* d = addDesc(o.type, offsets_[o.out], out.rows, out.channels);
      for (uint32_t i = 0; i != o.numInputs; i++) {
        d[2 + i] = int32_t(offsets_[o.inputs[i]]);
      }
      d[7] = int32_t(in.rows);
      d[8] = int32_t(in.channels);
      memcpy(d + 9, o.params, sizeof(o.params));
      addArrays(d, o, 0);
      if (o.type == MotionOp_Concat) {
        const bool isChannels = o.params[0] != 0;
        d[10] = int32_t(isChannels ? in.channels : in.rows);
        const MotionTensor& second = program.tensors[o.inputs[1]];
        d[11] = o.numInputs > 2 ? int32_t(isChannels ? second.channels : second.rows)
                                : int32_t(isChannels ? out.channels - in.channels : out.rows - in.rows);
      }
      if (o.type == MotionOp_Attn) {
        LVK_ASSERT(out.rows <= 32);
        addStep(0, (uint32_t(o.params[0]) * out.rows + 63) / 64, 1);
      } else {
        addStep(0, (out.rows * out.channels + 63) / 64, 1);
      }
    }
    numInputInts_ = numIO;
    for (const MotionPort& port : program.outputs) {
      const MotionTensor& t = program.tensors[port.tensor];
      int32_t* d = addDesc(MotionOp_CopyOut, numIO, t.rows, t.channels);
      d[2] = int32_t(offsets_[port.tensor]);
      addStep(0, (t.rows * t.channels + 63) / 64, 1);
      ports_.push_back({.name = port.name, .offset = numIO, .count = t.rows * t.channels});
      numIO += t.rows * t.channels;
    }
    numProgramSteps_ = uint32_t(steps_.size());
    {
      int32_t* d = addDesc(MotionOp_CopyOut, numIO, 1, numActs);
      d[2] = 0;
      addStep(0, (numActs + 63) / 64, 1);
    }
    opsAt_ = uint32_t(params.size());
    params.insert(params.end(), descs.begin(), descs.end());
    weights.resize(std::max<size_t>(weights.size(), 4));
    bufActs_ = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                  .storage = lvk::StorageType_Device,
                                  .size = acts.size() * sizeof(int32_t),
                                  .data = acts.data(),
                                  .debugName = "Buffer: motion activations"});
    bufParams_ = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                    .storage = lvk::StorageType_Device,
                                    .size = params.size() * sizeof(int32_t),
                                    .data = params.data(),
                                    .debugName = "Buffer: motion parameters"});
    bufWeights_ = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                     .storage = lvk::StorageType_Device,
                                     .size = weights.size(),
                                     .data = weights.data(),
                                     .debugName = "Buffer: motion weights"});
    bufStage_ = ctx->createBuffer(
        {.usage = lvk::BufferUsageBits_Storage, .storage = lvk::StorageType_Device, .size = maxStage, .debugName = "Buffer: motion stage"});
    bufIO_ = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                .storage = lvk::StorageType_HostVisible,
                                .size = size_t(numIO + numActs) * sizeof(int32_t),
                                .debugName = "Buffer: motion inputs and outputs"});
    numWeights_ = weights.size();
    return bufActs_.valid() && bufParams_.valid() && bufWeights_.valid() && bufStage_.valid() && bufIO_.valid();
  }

  int32_t* port(const char* name, uint32_t* count = nullptr) const override {
    for (const Port& p : ports_) {
      if (p.name == name) {
        if (count) {
          *count = p.count;
        }
        return (int32_t*)ctx_->getMappedPtr(bufIO_) + p.offset;
      }
    }
    LVK_ASSERT(false);
    return nullptr;
  }
  const int32_t* dump() const {
    return (const int32_t*)ctx_->getMappedPtr(bufIO_) + ports_.back().offset + ports_.back().count;
  }
  uint32_t offset(uint32_t tensor) const {
    return offsets_[tensor];
  }
  uint32_t numSteps() const override {
    return numProgramSteps_;
  }
  size_t numWeights() const {
    return numWeights_;
  }
  void flushInputs() const override {
    ctx_->flushMappedMemory(bufIO_, 0, size_t(numInputInts_) * sizeof(int32_t));
  }

  void dispatch(lvk::ICommandBuffer& buf, uint32_t first, uint32_t count, bool isDumping = false) const override {
    lvk::BufferHandle buffers[] = {bufActs_, bufParams_, bufWeights_, bufStage_, bufIO_};
    const uint32_t end = std::min(first + count, numProgramSteps_) + (isDumping ? 1 : 0);
    uint32_t bound = ~0u;
    for (uint32_t i = first; i < end; i++) {
      const Step& s = steps_[i];
      if (s.pipeline != bound) {
        buf.cmdBindComputePipeline(s.pipeline ? pipelines_->conv[s.pipeline - 1] : pipelines_->ops);
        bound = s.pipeline;
      }
      const struct {
        uint64_t acts;
        uint64_t params;
        uint64_t weights;
        uint64_t stage;
        uint64_t io;
        uint32_t op;
        uint32_t opsAt;
      } pc = {
          .acts = ctx_->gpuAddress(bufActs_),
          .params = ctx_->gpuAddress(bufParams_),
          .weights = ctx_->gpuAddress(bufWeights_),
          .stage = ctx_->gpuAddress(bufStage_),
          .io = ctx_->gpuAddress(bufIO_),
          .op = s.op,
          .opsAt = opsAt_,
      };
      buf.cmdPushConstants(pc);
      buf.cmdDispatch({s.x, s.y, 1}, {.buffers = {buffers, 5}});
    }
  }

 private:
  struct Step {
    uint32_t pipeline = 0;
    uint32_t op = 0;
    uint32_t x = 0;
    uint32_t y = 0;
  };
  struct Port {
    std::string name;
    uint32_t offset = 0;
    uint32_t count = 0;
  };

  lvk::IContext* ctx_ = nullptr;
  const MotionProgram* program_ = nullptr;
  const MotionPipelines* pipelines_ = nullptr;
  std::vector<uint32_t> offsets_;
  std::vector<Step> steps_;
  std::vector<Port> ports_;
  uint32_t numActs_ = 0;
  uint32_t numInputInts_ = 0;
  uint32_t numProgramSteps_ = 0;
  uint32_t opsAt_ = 0;
  size_t numWeights_ = 0;
  lvk::Holder<lvk::BufferHandle> bufActs_;
  lvk::Holder<lvk::BufferHandle> bufParams_;
  lvk::Holder<lvk::BufferHandle> bufWeights_;
  lvk::Holder<lvk::BufferHandle> bufStage_;
  lvk::Holder<lvk::BufferHandle> bufIO_;
};

struct MotionMatrix {
  double m[3][3] = {};
};

struct MotionPose {
  double position[30][3] = {};
  MotionMatrix rotation[30];
};

inline MotionMatrix motionMul(const MotionMatrix& a, const MotionMatrix& b) {
  MotionMatrix r;
  for (int i = 0; i != 3; i++) {
    for (int j = 0; j != 3; j++) {
      r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    }
  }
  return r;
}

inline MotionMatrix motionTranspose(const MotionMatrix& a) {
  MotionMatrix r;
  for (int i = 0; i != 3; i++) {
    for (int j = 0; j != 3; j++) {
      r.m[i][j] = a.m[j][i];
    }
  }
  return r;
}

inline MotionMatrix motionFrom6D(const double* v) {
  const double lx = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  const double x[3] = {v[0] / lx, v[1] / lx, v[2] / lx};
  const double c[3] = {x[1] * v[5] - x[2] * v[4], x[2] * v[3] - x[0] * v[5], x[0] * v[4] - x[1] * v[3]};
  const double lz = sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
  const double z[3] = {c[0] / lz, c[1] / lz, c[2] / lz};
  const double y[3] = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]};
  MotionMatrix r;
  for (int i = 0; i != 3; i++) {
    r.m[i][0] = x[i];
    r.m[i][1] = y[i];
    r.m[i][2] = z[i];
  }
  return r;
}

inline MotionMatrix motionMatrix(const double* v) {
  MotionMatrix r;
  memcpy(r.m, v, sizeof(r.m));
  return r;
}

inline double motionHeading(const double* right, const double* left) {
  const double ax = right[0] - left[0];
  const double az = right[2] - left[2];
  const double n = sqrt(ax * ax + az * az);
  return n <= 1e-6 ? 0.0 : atan2(az / n, -ax / n);
}

class MotionEngine final {
 public:
  enum { kNumStages = 4, kMinTokens = 6 };

  void create(const MotionModel& model, IMotionRuntime* const runtimes[kNumStages]) {
    model_ = &model;
    for (uint32_t i = 0; i != kNumStages; i++) {
      runtimes_[i] = runtimes[i];
    }
    right_ = model.array("JOINTS")[0];
    left_ = model.array("JOINTS")[1];
  }
  void setRuntimes(IMotionRuntime* const runtimes[kNumStages]) {
    LVK_ASSERT(!isBusy());
    for (uint32_t i = 0; i != kNumStages; i++) {
      runtimes_[i] = runtimes[i];
    }
  }

  bool isBusy() const {
    return stage_ < kNumStages;
  }
  uint32_t numTokens() const {
    return uint32_t(pred_);
  }
  uint32_t stage() const {
    return stage_;
  }
  uint32_t stepsLeft() const {
    return isBusy() ? runtimes_[stage_]->numSteps() - step_ : 0;
  }
  lvk::SubmitHandle submitted() const {
    return submit_;
  }
  const std::vector<MotionPose>& frames() const {
    return frames_;
  }
  const std::vector<double>& contacts() const {
    return contacts_;
  }

  void begin(const MotionPose* poses, const int* has, const int* allowed) {
    LVK_ASSERT(!isBusy());
    const MotionModel& model = *model_;
    const double angle = motionHeading(poses[3].position[right_], poses[3].position[left_]) - atan2(1.0, 0.0);
    q_ = MotionMatrix{.m = {{cos(angle), 0.0, -sin(angle)}, {0.0, 1.0, 0.0}, {sin(angle), 0.0, cos(angle)}}};
    origin_[0] = poses[3].position[0][0];
    origin_[1] = 0.0;
    origin_[2] = poses[3].position[0][2];
    double p[8][30][3];
    double h[8];
    for (int f = 0; f != 8; f++) {
      for (int j = 0; j != 30; j++) {
        const double v[3] = {
            poses[f].position[j][0] - origin_[0], poses[f].position[j][1] - origin_[1], poses[f].position[j][2] - origin_[2]};
        for (int i = 0; i != 3; i++) {
          p[f][j][i] = q_.m[i][0] * v[0] + q_.m[i][1] * v[1] + q_.m[i][2] * v[2];
        }
      }
      h[f] = motionHeading(p[f][right_], p[f][left_]);
      has_[f] = has[f];
    }
    memcpy(allowed_, allowed, sizeof(allowed_));
    const bool isAnyAllowed = std::find(allowed_, allowed_ + 11, 1) != allowed_ + 11;
    if (!isAnyAllowed) {
      std::fill(allowed_, allowed_ + 9, 1);
    }
    const std::vector<double>& capture = model.constant("capture");
    const std::vector<double>& standard = model.constant("standard");
    double l[8][4];
    double poseValues[8][267];
    const auto single = [](double v) { return double(float(v)); };
    for (int f = 0; f != 8; f++) {
      const int n = f == 3 ? f : std::min(f + 1, 7);
      const double d = atan2(sin(h[n] - h[f]), cos(h[n] - h[f]));
      const double g[5] = {p[f][0][0], p[f][0][1], p[f][0][2], cos(h[f]), sin(h[f])};
      const double lf[4] = {d * 30.0, (p[n][0][0] - p[f][0][0]) * 30.0, (p[n][0][2] - p[f][0][2]) * 30.0, p[f][0][1]};
      for (int i = 0; i != 5; i++) {
        g_[f][i] = single(g[i]);
      }
      for (int i = 0; i != 4; i++) {
        l[f][i] = single(lf[i]);
      }
      for (int j = 1; j != 30; j++) {
        poseValues[f][(j - 1) * 3] = single(p[f][j][0] - p[f][0][0]);
        poseValues[f][(j - 1) * 3 + 1] = single(p[f][j][1]);
        poseValues[f][(j - 1) * 3 + 2] = single(p[f][j][2] - p[f][0][2]);
      }
      for (int j = 0; j != 30; j++) {
        const MotionMatrix r = motionMul(q_, poses[f].rotation[j]);
        const double six[6] = {
            single(r.m[0][0]), single(r.m[1][0]), single(r.m[2][0]), single(r.m[0][1]), single(r.m[1][1]), single(r.m[2][1])};
        const MotionMatrix t =
            motionMul(motionMul(motionFrom6D(six), motionMatrix(&capture[j * 9])), motionTranspose(motionMatrix(&standard[j * 9])));
        double* dst = &poseValues[f][87 + j * 6];
        for (int i = 0; i != 3; i++) {
          dst[i] = t.m[i][0];
          dst[3 + i] = t.m[i][1];
        }
      }
    }
    offset_[0] = g_[0][0];
    offset_[1] = g_[0][2];
    refHeading_ = atan2(g_[0][4], g_[0][3]);
    const std::vector<double>& grootMean = model.constant("groot_mean");
    const std::vector<double>& grootScale = model.constant("groot_scale");
    const std::vector<double>& lrootMean = model.constant("lroot_mean");
    const std::vector<double>& lrootScale = model.constant("lroot_scale");
    const std::vector<double>& poseMean = model.constant("pose_mean");
    const std::vector<double>& poseScale = model.constant("pose_scale");
    pn_.assign(8 * 268, 0.0);
    for (int f = 0; f != 8; f++) {
      g_[f][0] -= offset_[0];
      g_[f][2] -= offset_[1];
      for (int i = 0; i != 5; i++) {
        gn_[f][i] = (g_[f][i] - grootMean[i]) / grootScale[i];
      }
      for (int i = 0; i != 4; i++) {
        ln_[f][i] = (l[f][i] - lrootMean[i]) / lrootScale[i];
      }
      for (int i = 0; i != 268; i++) {
        pn_[f * 268 + i] = ((i ? poseValues[f][i - 1] : g_[f][1]) - poseMean[i]) / poseScale[i];
      }
    }
    const IMotionRuntime& rt = *runtimes_[0];
    write(0, "global_root", &gn_[0][0], 8, 5);
    write(0, "local_root", &ln_[0][0], 8, 4);
    write(0, "poses", pn_.data(), 8, 268);
    for (const char* name : {"has_global_root", "has_local_root", "has_poses"}) {
      int32_t* dst = rt.port(name);
      for (int f = 0; f != 8; f++) {
        dst[f] = has_[f];
      }
    }
    start(0);
  }

  // submits the next steps of the current stage once the previous ones are done; true when the request has finished
  bool update(lvk::IContext* ctx, uint32_t maxSteps) {
    if (!isBusy()) {
      return true;
    }
    if (!ctx->isReady(submit_)) {
      return false;
    }
    const IMotionRuntime& rt = *runtimes_[stage_];
    if (step_ == rt.numSteps()) {
      finish();
      if (!isBusy()) {
        return true;
      }
    }
    const IMotionRuntime& current = *runtimes_[stage_];
    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer(ctx->supportsAsyncCompute() && !current.isGraphicsQueueOnly());
    const uint32_t count = std::min(maxSteps, current.numSteps() - step_);
    current.dispatch(buf, step_, count);
    step_ += count;
    submit_ = ctx->submit(buf);
    return false;
  }

  void run(lvk::IContext* ctx) {
    while (!update(ctx, ~0u)) {
      ctx->wait(submit_);
    }
  }

 private:
  static int32_t quantize(double v, double scale) {
    return int32_t(std::clamp(nearbyint(v / scale), -32768.0, 32767.0));
  }
  const MotionPort& findPort(const std::vector<MotionPort>& ports, const char* name) const {
    for (const MotionPort& p : ports) {
      if (p.name == name) {
        return p;
      }
    }
    LVK_ASSERT(false);
    return ports[0];
  }
  int32_t* write(uint32_t stage, const char* name, const double* values, uint32_t rows, uint32_t channels) const {
    const MotionPort& port = findPort(model_->programs[stage].inputs, name);
    int32_t* dst = runtimes_[stage]->port(name);
    LVK_ASSERT(port.scale.size() == channels);
    for (uint32_t r = 0; r != rows; r++) {
      for (uint32_t c = 0; c != channels; c++) {
        dst[r * channels + c] = quantize(values[r * channels + c], port.scale[c]);
      }
    }
    return dst;
  }
  void start(uint32_t stage) {
    stage_ = stage;
    step_ = 0;
    runtimes_[stage]->flushInputs();
  }
  void writeMasks(uint32_t stage) const {
    for (const uint32_t size : {16u, 32u, 64u}) {
      const std::string name = "mask" + std::to_string(size);
      int32_t* dst = runtimes_[stage]->port(name.c_str());
      for (uint32_t i = 0; i != size; i++) {
        dst[i] = int32_t(i / (size / 16)) < pred_ ? 1 : 0;
      }
    }
  }
  // frames 0..3 of 8 rows at 0..3, frames 4..7 at the last token, fill elsewhere
  template<typename T>
  static void scatter(T* dst, const T* src, uint32_t channels, int pred, const T* fill) {
    for (int f = 0; f != 64; f++) {
      const int from = f < 4 ? f : f >= pred * 4 - 4 && f < pred * 4 ? f - (pred * 4 - 4) + 4 : -1;
      for (uint32_t c = 0; c != channels; c++) {
        dst[size_t(f) * channels + c] = from >= 0 ? src[size_t(from) * channels + c] : fill ? fill[c] : T(0);
      }
    }
  }

  void finish() {
    const MotionModel& model = *model_;
    runtimes_[stage_]->fetchOutputs();
    if (stage_ == 0) {
      const int32_t* frame = runtimes_[0]->port("frame_emb");
      const int32_t* logits = runtimes_[0]->port("logits");
      int best = -1;
      for (int i = 0; i != 11; i++) {
        if (allowed_[i] == 1 && (best < 0 || logits[i] > logits[best])) {
          best = i;
        }
      }
      pred_ = best + kMinTokens;
      const std::vector<int32_t>& mid = model.array("MID");
      const std::vector<int32_t>& pos8 = model.array("POS8");
      const std::vector<int32_t>& pos16 = model.array("POS16");
      const std::vector<int32_t>& none = model.array("NONE");
      int32_t* tokens = runtimes_[1]->port("tokens");
      memcpy(tokens, &mid[size_t(best) * 512], 512 * sizeof(int32_t));
      for (int i = 0; i != 8 * 512; i++) {
        tokens[512 + i] = std::clamp(frame[i] + pos8[i], -32768, 32767);
      }
      memcpy(tokens + 9 * 512, pos16.data(), 16 * 512 * sizeof(int32_t));
      int32_t* pad = runtimes_[1]->port("pad");
      for (int i = 0; i != 25; i++) {
        pad[i] = i < 9 || i - 9 < pred_ ? 0 : 1;
      }
      writeMasks(1);
      std::vector<int32_t> frames(8 * 512);
      for (int f = 0; f != 8; f++) {
        for (int c = 0; c != 512; c++) {
          frames[f * 512 + c] = has_[f] ? frame[f * 512 + c] : none[c];
        }
      }
      scatter(runtimes_[1]->port("ext"), frames.data(), 512, pred_, none.data());
      const MotionPort& target = findPort(model.programs[1].inputs, "target");
      int32_t targets[8 * 5];
      for (int f = 0; f != 8; f++) {
        for (int c = 0; c != 5; c++) {
          targets[f * 5 + c] = quantize(gn_[f][c], target.scale[c]);
        }
      }
      scatter<int32_t>(runtimes_[1]->port("target"), targets, 5, pred_, nullptr);
      scatter<int32_t>(runtimes_[1]->port("has_target"), has_, 1, pred_, nullptr);
      start(1);
      return;
    }
    if (stage_ == 1) {
      const std::vector<double>& grootMean = model.constant("groot_mean");
      const std::vector<double>& grootScale = model.constant("groot_scale");
      const std::vector<double>& lrootMean = model.constant("lroot_mean");
      const std::vector<double>& lrootScale = model.constant("lroot_scale");
      const MotionPort& out = findPort(model.programs[1].outputs, "root");
      const int32_t* values = runtimes_[1]->port("root");
      const int n = 4 * pred_;
      double rootCond[64 * 4];
      for (int f = 0; f != 64; f++) {
        for (int c = 0; c != 5; c++) {
          rootN_[f][c] = values[f * 5 + c] * out.scale[c];
          root_[f][c] = rootN_[f][c] * grootScale[c] + grootMean[c];
        }
        const int map[4] = {0, 2, 3, 4};
        for (int c = 0; c != 4; c++) {
          rootCond[f * 4 + c] = rootN_[f][map[c]];
        }
      }
      double angularVelocity[64] = {};
      double velocity[64][3] = {};
      for (int f = 0; f != 63; f++) {
        const double d = atan2(root_[f + 1][4], root_[f + 1][3]) - atan2(root_[f][4], root_[f][3]);
        angularVelocity[f] = 30.0 * atan2(sin(d), cos(d));
        for (int i = 0; i != 3; i++) {
          velocity[f][i] = 30.0 * (root_[f + 1][i] - root_[f][i]);
        }
      }
      angularVelocity[n - 1] = angularVelocity[n - 2];
      memcpy(velocity[n - 1], velocity[n - 2], sizeof(velocity[0]));
      for (int f = 0; f != 64; f++) {
        const double local[4] = {angularVelocity[f], velocity[f][0], velocity[f][2], root_[f][1]};
        for (int c = 0; c != 4; c++) {
          localN_[f][c] = (local[c] - lrootMean[c]) / lrootScale[c];
        }
      }
      if (has_[7]) {
        memcpy(localN_[n - 1], ln_[7], sizeof(localN_[0]));
      }
      cond_.assign(64 * 268, 0.0);
      scatter<double>(cond_.data(), pn_.data(), 268, pred_, nullptr);
      scatter<int32_t>(hasCond_, has_, 1, pred_, nullptr);
      write(2, "root", rootCond, 16, 16);
      write(2, "poses", cond_.data(), 64, 268);
      memcpy(runtimes_[2]->port("has_pose"), hasCond_, sizeof(hasCond_));
      const std::vector<int32_t>& ntok = model.array("NTOK");
      int32_t* dst = runtimes_[2]->port("ntok");
      for (int t = 0; t != 16; t++) {
        memcpy(dst + t * 128, &ntok[size_t(pred_ - kMinTokens) * 128], 128 * sizeof(int32_t));
      }
      int32_t* pad = runtimes_[2]->port("pad");
      for (int t = 0; t != 16; t++) {
        pad[t] = t < pred_ ? 0 : 1;
      }
      start(2);
      return;
    }
    if (stage_ == 2) {
      const std::vector<double>& codebook = model.constant("codebook");
      const int32_t* logits = runtimes_[2]->port("logits");
      double embedding[16 * 160];
      for (int t = 0; t != 16; t++) {
        for (int h = 0; h != 5; h++) {
          int best = 0;
          for (int k = 1; k != 16; k++) {
            best = logits[t * 80 + h * 16 + k] > logits[t * 80 + h * 16 + best] ? k : best;
          }
          memcpy(&embedding[t * 160 + h * 32], &codebook[size_t(h * 16 + best) * 32], 32 * sizeof(double));
        }
      }
      double ext[64 * 2];
      for (int f = 0; f != 64; f++) {
        ext[f * 2] = localN_[f][1];
        ext[f * 2 + 1] = localN_[f][2];
      }
      write(3, "codes", embedding, 16, 160);
      write(3, "ext", ext, 64, 2);
      write(3, "target", cond_.data(), 64, 268);
      memcpy(runtimes_[3]->port("has_target"), hasCond_, sizeof(hasCond_));
      writeMasks(3);
      start(3);
      return;
    }
    const std::vector<double>& lrootMean = model.constant("lroot_mean");
    const std::vector<double>& lrootScale = model.constant("lroot_scale");
    const std::vector<double>& bodyMean = model.constant("body_mean");
    const std::vector<double>& bodyScale = model.constant("body_scale");
    const std::vector<double>& capture = model.constant("capture");
    const std::vector<double>& standard = model.constant("standard");
    const MotionPort& out = findPort(model.programs[3].outputs, "motion");
    const int32_t* values = runtimes_[3]->port("motion");
    const int n = 4 * pred_;
    std::vector<double> body(64 * 361);
    double groot[64][5];
    double angle = 0.0;
    double px = 0.0;
    double pz = 0.0;
    for (int f = 0; f != 64; f++) {
      double lroot[4];
      for (int c = 0; c != 4; c++) {
        lroot[c] = values[f * 365 + c] * out.scale[c] * lrootScale[c] + lrootMean[c];
      }
      for (int c = 0; c != 361; c++) {
        body[f * 361 + c] = values[f * 365 + 4 + c] * out.scale[4 + c] * bodyScale[c] + bodyMean[c];
      }
      const double row[5] = {px, lroot[3], pz, cos(angle), sin(angle)};
      memcpy(groot[f], row, sizeof(row));
      angle += lroot[0] / 30.0;
      px += lroot[1] / 30.0;
      pz += lroot[2] / 30.0;
    }
    double weight = 0.0;
    double errorPose = 0.0;
    double errorRoot = 0.0;
    for (int i = 0; i != 4; i++) {
      const int f = (pred_ - 1) * 4 + i;
      weight += has_[4 + i];
      errorPose += fabs(groot[f][1] - g_[4 + i][1]) * has_[4 + i];
      errorRoot += fabs(root_[f][1] - g_[4 + i][1]) * has_[4 + i];
    }
    if (weight > 0.0 && errorRoot / weight < errorPose / weight && errorPose / weight > 0.05) {
      memcpy(groot, root_, sizeof(groot));
    }
    const MotionMatrix qt = motionTranspose(q_);
    frames_.resize(n);
    contacts_.resize(size_t(n) * 4);
    for (int f = 0; f != n; f++) {
      MotionPose& pose = frames_[f];
      const double rootPosition[3] = {groot[f][0] + offset_[0], groot[f][1], groot[f][2] + offset_[1]};
      for (int j = 0; j != 30; j++) {
        const double* b = j ? &body[f * 361 + (j - 1) * 3] : nullptr;
        const double v[3] = {
            b ? b[0] + rootPosition[0] : rootPosition[0], b ? b[1] : rootPosition[1], b ? b[2] + rootPosition[2] : rootPosition[2]};
        for (int i = 0; i != 3; i++) {
          pose.position[j][i] = qt.m[i][0] * v[0] + qt.m[i][1] * v[1] + qt.m[i][2] * v[2] + origin_[i];
        }
        const MotionMatrix r = motionMul(motionMul(motionFrom6D(&body[f * 361 + 87 + j * 6]), motionMatrix(&standard[j * 9])),
                                         motionTranspose(motionMatrix(&capture[j * 9])));
        const double six[6] = {r.m[0][0], r.m[1][0], r.m[2][0], r.m[0][1], r.m[1][1], r.m[2][1]};
        pose.rotation[j] = motionMul(qt, motionFrom6D(six));
      }
      memcpy(&contacts_[size_t(f) * 4], &body[f * 361 + 357], 4 * sizeof(double));
    }
    stage_ = kNumStages;
  }

  const MotionModel* model_ = nullptr;
  IMotionRuntime* runtimes_[kNumStages] = {};
  uint32_t stage_ = kNumStages;
  uint32_t step_ = 0;
  lvk::SubmitHandle submit_;
  int right_ = 0;
  int left_ = 0;
  MotionMatrix q_;
  double origin_[3] = {};
  double offset_[2] = {};
  double refHeading_ = 0.0;
  int32_t has_[8] = {};
  int allowed_[11] = {};
  int pred_ = 0;
  double g_[8][5] = {};
  double gn_[8][5] = {};
  double ln_[8][4] = {};
  double rootN_[64][5] = {};
  double root_[64][5] = {};
  double localN_[64][4] = {};
  int32_t hasCond_[64] = {};
  std::vector<double> pn_;
  std::vector<double> cond_;
  std::vector<MotionPose> frames_;
  std::vector<double> contacts_;
};

// SPIR-V of a TOSA integer graph (SPV_ARM_graph, TOSA.001000.1) over tensors of any rank, with several inputs and outputs; tensor
// constants are graph constants, whose data has to outlive the pipeline creation
class MotionTosa final {
 public:
  struct Value {
    uint32_t id = 0;
    uint32_t element = 0;
    std::vector<uint32_t> dims;
  };

  MotionTosa() {
    tosa_ = nextId_++;
    bool_ = declare(SpvOpTypeBool, 0, {});
    i8 = declare(SpvOpTypeInt, 0, {8, 0});
    i16 = declare(SpvOpTypeInt, 0, {16, 0});
    i32 = declare(SpvOpTypeInt, 0, {32, 0});
  }

  uint32_t i8 = 0;
  uint32_t i16 = 0;
  uint32_t i32 = 0;
  std::vector<lvk::DataGraphConstant> constants;

  lvk::Format format(uint32_t element) const {
    return element == i8 ? lvk::Format_R_I8 : element == i16 ? lvk::Format_R_I16 : lvk::Format_R_I32;
  }
  Value input(uint32_t element, const std::vector<uint32_t>& dims) {
    const Value v = {.id = nextId_++, .element = element, .dims = dims};
    inputs_.push_back(v);
    return v;
  }
  void output(const Value& v) {
    outputs_.push_back(v);
  }
  Value constant(uint32_t element, const std::vector<uint32_t>& dims, const void* data) {
    lvk::DataGraphConstant c = {.id = uint32_t(constants.size()), .format = format(element), .rank = uint32_t(dims.size()), .data = data};
    for (size_t i = 0; i != dims.size(); i++) {
      c.dimensions[i] = dims[i];
    }
    constants.push_back(c);
    return {.id = declare(SpvOpGraphConstantARM, typeTensor(element, dims), {c.id}), .element = element, .dims = dims};
  }
  Value splat(uint32_t rank, int32_t value) {
    for (const Splat& s : splats_) {
      if (s.rank == rank && s.value == value) {
        return s.v;
      }
    }
    storage_.push_back(std::vector<int32_t>(1, value));
    const Value v = constant(i32, std::vector<uint32_t>(rank, 1), storage_.back().data());
    splats_.push_back({.rank = rank, .value = value, .v = v});
    return v;
  }
  const int32_t* keep(std::vector<int32_t>&& data) {
    storage_.push_back(std::move(data));
    return storage_.back().data();
  }

  Value rescale(const Value& x,
                uint32_t element,
                const int32_t* multipliers,
                const int32_t* shifts,
                uint32_t count,
                int32_t outputZeroPoint = 0) {
    std::vector<uint32_t> multiplierIds(count);
    std::vector<uint32_t> shiftIds(count);
    for (uint32_t i = 0; i != count; i++) {
      multiplierIds[i] = constUint(uint32_t(multipliers[i]));
      shiftIds[i] = constInt8(shifts[i]);
    }
    return op(element,
              x.dims,
              TOSA_RESCALE,
              {constBool(true),
               constUint(1),
               constBool(count > 1),
               constBool(false),
               constBool(false),
               x.id,
               constTensor(i32, multiplierIds),
               constTensor(i8, shiftIds),
               zeroPoint(x.element, 0),
               zeroPoint(element, outputZeroPoint)});
  }
  // x * 2^power, rounded and saturated to the element type
  Value scale(const Value& x, uint32_t element, int32_t power, int32_t outputZeroPoint = 0) {
    const int32_t multiplier = 1 << 30;
    const int32_t shift = 30 - power;
    return rescale(x, element, &multiplier, &shift, 1, outputZeroPoint);
  }
  Value cast(const Value& x, uint32_t element) {
    return x.element == element ? x : op(element, x.dims, TOSA_CAST, {x.id});
  }
  Value toBool(const Value& x) {
    return op(bool_, x.dims, TOSA_CAST, {x.id});
  }
  Value binary(uint32_t instruction, const Value& a, const Value& b) {
    return op(i32, broadcast(a, b), instruction, {a.id, b.id});
  }
  Value add(const Value& a, const Value& b) {
    return binary(TOSA_ADD, a, b);
  }
  Value sub(const Value& a, const Value& b) {
    return binary(TOSA_SUB, a, b);
  }
  Value divide(const Value& a, const Value& b) {
    return binary(TOSA_INTDIV, a, b);
  }
  Value shiftLeft(const Value& a, int32_t bits) {
    return binary(TOSA_LOGICAL_LEFT_SHIFT, a, splat(uint32_t(a.dims.size()), bits));
  }
  Value shiftRight(const Value& a, int32_t bits, bool isRounding) {
    const Value b = splat(uint32_t(a.dims.size()), bits);
    return op(i32, a.dims, TOSA_ARITHMETIC_RIGHT_SHIFT, {constBool(isRounding), a.id, b.id});
  }
  Value maximum(const Value& a, const Value& b) {
    return op(i32, broadcast(a, b), TOSA_MAXIMUM, {constUint(1), a.id, b.id});
  }
  Value minimum(const Value& a, const Value& b) {
    return op(i32, broadcast(a, b), TOSA_MINIMUM, {constUint(1), a.id, b.id});
  }
  Value clamp32(const Value& x, int32_t limit) {
    const uint32_t rank = uint32_t(x.dims.size());
    return minimum(maximum(x, splat(rank, -limit)), splat(rank, limit));
  }
  Value mul(const Value& a, const Value& b, int32_t shift) {
    return op(i32, broadcast(a, b), TOSA_MUL, {a.id, b.id, constTensor(i8, {constInt8(shift)})});
  }
  Value clz(const Value& x) {
    return op(i32, x.dims, TOSA_CLZ, {x.id});
  }
  Value reduceSum(const Value& x, uint32_t axis) {
    std::vector<uint32_t> dims = x.dims;
    dims[axis] = 1;
    return op(i32, dims, TOSA_REDUCE_SUM, {constUint(axis), x.id});
  }
  Value reduceMax(const Value& x, uint32_t axis) {
    std::vector<uint32_t> dims = x.dims;
    dims[axis] = 1;
    return op(i32, dims, TOSA_REDUCE_MAX, {constUint(axis), constUint(1), x.id});
  }
  int32_t minimumOf(uint32_t element) const {
    return element == i8 ? -128 : element == i16 ? -32768 : INT32_MIN;
  }
  int32_t maximumOf(uint32_t element) const {
    return element == i8 ? 127 : element == i16 ? 32767 : INT32_MAX;
  }
  Value clamp(const Value& x, int32_t lo, int32_t hi) {
    const uint32_t mask = x.element == i8 ? 0xffu : x.element == i16 ? 0xffffu : ~0u;
    return op(x.element,
              x.dims,
              TOSA_CLAMP,
              {declare(SpvOpConstant, x.element, {uint32_t(lo) & mask}),
               declare(SpvOpConstant, x.element, {uint32_t(hi) & mask}),
               constUint(1),
               x.id});
  }
  Value select(const Value& condition, const Value& a, const Value& b) {
    return op(a.element, a.dims, TOSA_SELECT, {condition.id, a.id, b.id});
  }
  Value reshape(const Value& x, const std::vector<uint32_t>& dims) {
    return op(x.element, dims, TOSA_RESHAPE, {x.id, constVector(dims)});
  }
  Value transpose(const Value& x, const std::vector<uint32_t>& perms) {
    std::vector<uint32_t> dims(perms.size());
    for (size_t i = 0; i != perms.size(); i++) {
      dims[i] = x.dims[perms[i]];
    }
    return op(x.element, dims, TOSA_TRANSPOSE, {constVector(perms), x.id});
  }
  Value slice(const Value& x, const std::vector<uint32_t>& start, const std::vector<uint32_t>& size) {
    return op(x.element, size, TOSA_SLICE, {x.id, constVector(start), constVector(size)});
  }
  Value tile(const Value& x, const std::vector<uint32_t>& multiples) {
    std::vector<uint32_t> dims = x.dims;
    for (size_t i = 0; i != dims.size(); i++) {
      dims[i] *= multiples[i];
    }
    return op(x.element, dims, TOSA_TILE, {x.id, constVector(multiples)});
  }
  Value concat(uint32_t axis, const std::vector<Value>& values) {
    std::vector<uint32_t> dims = values[0].dims;
    std::vector<uint32_t> operands = {constUint(axis)};
    dims[axis] = 0;
    for (const Value& v : values) {
      dims[axis] += v.dims[axis];
      operands.push_back(v.id);
    }
    return op(values[0].element, dims, TOSA_CONCAT, operands);
  }
  Value table(const Value& x, const std::vector<int32_t>& entries) {
    std::vector<uint32_t> ids;
    for (const int32_t e : entries) {
      ids.push_back(declare(SpvOpConstant, i16, {uint32_t(uint16_t(e))}));
    }
    return op(i32, x.dims, TOSA_TABLE, {x.id, constTensor(i16, ids)});
  }
  Value matmul(const Value& a, const Value& b, int32_t zeroPointA, int32_t zeroPointB) {
    return op(i32, {a.dims[0], a.dims[1], b.dims[2]}, TOSA_MATMUL, {a.id, b.id, zeroPoint(i8, zeroPointA), zeroPoint(i8, zeroPointB)});
  }
  // 1 x taps kernels [outputs, 1, taps, inputs] over [1, 1, rows, inputs]
  Value conv(const Value& x, const Value& weights, const Value& bias, uint32_t taps, uint32_t dilation, int32_t zeroPointInput) {
    const uint32_t zero = constUint(0);
    const uint32_t one = constUint(1);
    const uint32_t pad = constUint((taps / 2) * dilation);
    return op(i32,
              {1, 1, x.dims[2], weights.dims[0]},
              TOSA_CONV2D,
              {constTensor(i32, {zero, zero, pad, pad}),
               constTensor(i32, {one, one}),
               constTensor(i32, {one, constUint(dilation)}),
               one,
               constBool(false),
               x.id,
               weights.id,
               bias.id,
               zeroPoint(i8, zeroPointInput),
               zeroPoint(i8, 0)});
  }

  uint32_t numOps() const {
    return numOps_;
  }
  const std::vector<Value>& inputs() const {
    return inputs_;
  }
  const std::vector<Value>& outputs() const {
    return outputs_;
  }

  std::vector<uint32_t> build() {
    const uint32_t numInputs = uint32_t(inputs_.size());
    const uint32_t numOutputs = uint32_t(outputs_.size());
    std::vector<uint32_t> variables;
    std::vector<uint32_t> types;
    std::vector<uint32_t> pointers;
    for (uint32_t i = 0; i != numInputs + numOutputs; i++) {
      const Value& v = i < numInputs ? inputs_[i] : outputs_[i - numInputs];
      variables.push_back(nextId_++);
      types.push_back(typeTensor(v.element, v.dims));
      pointers.push_back(declare(SpvOpTypePointer, 0, {SpvStorageClassUniformConstant, types.back()}));
    }
    std::vector<uint32_t> graphType = {numInputs};
    graphType.insert(graphType.end(), types.begin(), types.end());
    const uint32_t typeGraph = declare(SpvOpTypeGraphARM, 0, graphType);
    std::vector<uint32_t> indices;
    for (uint32_t i = 0; i != std::max(numInputs, numOutputs); i++) {
      indices.push_back(constUint(i));
    }
    const uint32_t graph = nextId_++;

    std::vector<uint32_t> spirv = {SpvMagicNumber, SpvVersion1_6, 0, 0, 0};
    for (const uint32_t capability : {SpvCapabilityShader,
                                      SpvCapabilityInt8,
                                      SpvCapabilityInt16,
                                      SpvCapabilityTensorsARM,
                                      SpvCapabilityGraphARM,
                                      SpvCapabilityVulkanMemoryModel}) {
      emit(spirv, SpvOpCapability, {capability});
    }
    emit(spirv, SpvOpExtension, literalString("SPV_ARM_tensors"));
    emit(spirv, SpvOpExtension, literalString("SPV_ARM_graph"));
    std::vector<uint32_t> import = {tosa_};
    for (const uint32_t w : literalString("TOSA.001000.1")) {
      import.push_back(w);
    }
    emit(spirv, SpvOpExtInstImport, import);
    emit(spirv, SpvOpMemoryModel, {SpvAddressingModelLogical, SpvMemoryModelVulkan});
    for (uint32_t i = 0; i != numInputs + numOutputs; i++) {
      emit(spirv, SpvOpDecorate, {variables[i], SpvDecorationDescriptorSet, 0});
      emit(spirv, SpvOpDecorate, {variables[i], SpvDecorationBinding, i});
    }
    spirv.insert(spirv.end(), declarations_.begin(), declarations_.end());
    for (uint32_t i = 0; i != numInputs + numOutputs; i++) {
      emit(spirv, SpvOpVariable, {pointers[i], variables[i], SpvStorageClassUniformConstant});
    }
    std::vector<uint32_t> entryPoint = {graph};
    for (const uint32_t w : literalString("main")) {
      entryPoint.push_back(w);
    }
    entryPoint.insert(entryPoint.end(), variables.begin(), variables.end());
    emit(spirv, SpvOpGraphEntryPointARM, entryPoint);
    emit(spirv, SpvOpGraphARM, {typeGraph, graph});
    for (uint32_t i = 0; i != numInputs; i++) {
      emit(spirv, SpvOpGraphInputARM, {types[i], inputs_[i].id, indices[i]});
    }
    spirv.insert(spirv.end(), body_.begin(), body_.end());
    for (uint32_t i = 0; i != numOutputs; i++) {
      emit(spirv, SpvOpGraphSetOutputARM, {outputs_[i].id, indices[i]});
    }
    emit(spirv, SpvOpGraphEndARM, {});
    spirv[3] = nextId_;
    return spirv;
  }

 private:
  enum : uint32_t {
    SpvMagicNumber = 0x07230203,
    SpvVersion1_6 = 0x00010600,
    SpvOpExtension = 10,
    SpvOpExtInstImport = 11,
    SpvOpExtInst = 12,
    SpvOpMemoryModel = 14,
    SpvOpCapability = 17,
    SpvOpTypeBool = 20,
    SpvOpTypeInt = 21,
    SpvOpTypeArray = 28,
    SpvOpTypePointer = 32,
    SpvOpConstantTrue = 41,
    SpvOpConstantFalse = 42,
    SpvOpConstant = 43,
    SpvOpConstantComposite = 44,
    SpvOpVariable = 59,
    SpvOpDecorate = 71,
    SpvOpTypeTensorARM = 4163,
    SpvOpGraphConstantARM = 4181,
    SpvOpGraphEntryPointARM = 4182,
    SpvOpGraphARM = 4183,
    SpvOpGraphInputARM = 4184,
    SpvOpGraphSetOutputARM = 4185,
    SpvOpGraphEndARM = 4186,
    SpvOpTypeGraphARM = 4190,
    SpvCapabilityShader = 1,
    SpvCapabilityInt16 = 22,
    SpvCapabilityInt8 = 39,
    SpvCapabilityTensorsARM = 4174,
    SpvCapabilityGraphARM = 4191,
    SpvCapabilityVulkanMemoryModel = 5345,
    SpvAddressingModelLogical = 0,
    SpvMemoryModelVulkan = 3,
    SpvStorageClassUniformConstant = 0,
    SpvDecorationBinding = 33,
    SpvDecorationDescriptorSet = 34,
    TOSA_CONV2D = 2,
    TOSA_MATMUL = 6,
    TOSA_CLAMP = 10,
    TOSA_ADD = 14,
    TOSA_ARITHMETIC_RIGHT_SHIFT = 15,
    TOSA_INTDIV = 19,
    TOSA_LOGICAL_LEFT_SHIFT = 21,
    TOSA_MAXIMUM = 25,
    TOSA_MINIMUM = 26,
    TOSA_MUL = 27,
    TOSA_SUB = 29,
    TOSA_TABLE = 30,
    TOSA_CLZ = 34,
    TOSA_SELECT = 44,
    TOSA_REDUCE_MAX = 50,
    TOSA_REDUCE_SUM = 53,
    TOSA_CONCAT = 54,
    TOSA_RESHAPE = 56,
    TOSA_SLICE = 58,
    TOSA_TILE = 59,
    TOSA_TRANSPOSE = 60,
    TOSA_CAST = 64,
    TOSA_RESCALE = 65,
  };
  struct Splat {
    uint32_t rank = 0;
    int32_t value = 0;
    Value v;
  };

  static void emit(std::vector<uint32_t>& out, uint32_t opcode, const std::vector<uint32_t>& operands) {
    out.push_back(uint32_t(operands.size() + 1) << 16 | opcode);
    out.insert(out.end(), operands.begin(), operands.end());
  }
  static std::vector<uint32_t> literalString(const char* str) {
    std::vector<uint32_t> words(strlen(str) / 4 + 1, 0u);
    memcpy(words.data(), str, strlen(str));
    return words;
  }
  static std::vector<uint32_t> broadcast(const Value& a, const Value& b) {
    std::vector<uint32_t> dims = a.dims;
    for (size_t i = 0; i != dims.size(); i++) {
      dims[i] = std::max(a.dims[i], b.dims[i]);
    }
    return dims;
  }
  uint32_t declare(uint32_t opcode, uint32_t resultType, const std::vector<uint32_t>& operands) {
    std::vector<uint32_t> key = {opcode, resultType};
    key.insert(key.end(), operands.begin(), operands.end());
    const std::string keyBytes((const char*)key.data(), key.size() * sizeof(uint32_t));
    const std::unordered_map<std::string, uint32_t>::const_iterator it = declared_.find(keyBytes);
    if (it != declared_.end()) {
      return it->second;
    }
    const uint32_t id = nextId_++;
    std::vector<uint32_t> words;
    if (resultType) {
      words.push_back(resultType);
    }
    words.push_back(id);
    words.insert(words.end(), operands.begin(), operands.end());
    emit(declarations_, opcode, words);
    declared_[keyBytes] = id;
    return id;
  }
  uint32_t constUint(uint32_t v) {
    return declare(SpvOpConstant, i32, {v});
  }
  uint32_t constInt8(int32_t v) {
    return declare(SpvOpConstant, i8, {uint32_t(uint8_t(v))});
  }
  uint32_t constBool(bool v) {
    return declare(v ? SpvOpConstantTrue : SpvOpConstantFalse, bool_, {});
  }
  uint32_t typeTensor(uint32_t element, const std::vector<uint32_t>& dims) {
    const uint32_t rank = constUint(uint32_t(dims.size()));
    std::vector<uint32_t> values;
    for (const uint32_t d : dims) {
      values.push_back(constUint(d));
    }
    const uint32_t shape = declare(SpvOpConstantComposite, declare(SpvOpTypeArray, 0, {i32, rank}), values);
    return declare(SpvOpTypeTensorARM, 0, {element, rank, shape});
  }
  uint32_t constTensor(uint32_t element, const std::vector<uint32_t>& values) {
    return declare(SpvOpConstantComposite, typeTensor(element, {uint32_t(values.size())}), values);
  }
  uint32_t constVector(const std::vector<uint32_t>& values) {
    std::vector<uint32_t> ids;
    for (const uint32_t v : values) {
      ids.push_back(constUint(v));
    }
    return constTensor(i32, ids);
  }
  uint32_t zeroPoint(uint32_t element, int32_t v) {
    return constTensor(element,
                       {element == i32   ? constUint(uint32_t(v))
                        : element == i16 ? declare(SpvOpConstant, i16, {uint32_t(uint16_t(v))})
                                         : constInt8(v)});
  }
  Value op(uint32_t element, const std::vector<uint32_t>& dims, uint32_t instruction, const std::vector<uint32_t>& operands) {
    const uint32_t type = typeTensor(element, dims);
    const uint32_t id = nextId_++;
    std::vector<uint32_t> words = {type, id, tosa_, instruction};
    words.insert(words.end(), operands.begin(), operands.end());
    emit(body_, SpvOpExtInst, words);
    numOps_++;
    return {.id = id, .element = element, .dims = dims};
  }

  uint32_t nextId_ = 1;
  uint32_t tosa_ = 0;
  uint32_t bool_ = 0;
  uint32_t numOps_ = 0;
  std::vector<Value> inputs_;
  std::vector<Value> outputs_;
  std::vector<Splat> splats_;
  std::deque<std::vector<int32_t>> storage_;
  std::vector<uint32_t> declarations_;
  std::vector<uint32_t> body_;
  std::unordered_map<std::string, uint32_t> declared_;
};

// a program as one VK_ARM_data_graph pipeline: its inputs and outputs are tensors aliasing host-visible buffers
class MotionGraph final : public IMotionRuntime {
 public:
  bool create(lvk::IContext* ctx, const MotionProgram& program, const std::vector<int32_t>& exponents) {
    return prepare(ctx, program, exponents) && finish();
  }
  bool prepare(lvk::IContext* ctx, const MotionProgram& program, const std::vector<int32_t>& exponents) {
    using Value = MotionTosa::Value;
    ctx_ = ctx;
    name_ = program.name;
    MotionTosa& g = graph_;
    const uint32_t numTensors = uint32_t(program.tensors.size());
    std::vector<Value> values(numTensors);
    std::vector<Value> conditions(numTensors);
    std::vector<Value> pads(numTensors);
    std::deque<std::vector<int16_t>>& constants16 = constants16_;
    std::deque<std::vector<int32_t>>& zeros = zeros_;
    const auto element = [&](const MotionTensor& t) { return t.kind == MotionKind_I32 ? g.i32 : t.kind == MotionKind_I16 ? g.i16 : g.i8; };
    const auto shape = [](const MotionTensor& t) { return std::vector<uint32_t>{1, 1, t.rows, t.channels}; };
    for (const MotionPort& port : program.inputs) {
      const MotionTensor& t = program.tensors[port.tensor];
      values[port.tensor] = g.input(element(t), shape(t));
    }
    // constants as int16 tensors, or int32 ones for ADD
    const auto constant = [&](uint32_t tensor, bool isInt32) -> Value {
      const MotionTensor& t = program.tensors[tensor];
      if (isInt32) {
        return g.constant(g.i32, shape(t), t.constant.data());
      }
      constants16.push_back(std::vector<int16_t>(t.constant.begin(), t.constant.end()));
      return g.constant(g.i16, shape(t), constants16.back().data());
    };
    const auto value = [&](uint32_t tensor) -> Value {
      if (!values[tensor].id) {
        LVK_ASSERT(!program.tensors[tensor].constant.empty());
        values[tensor] = constant(tensor, false);
      }
      return values[tensor];
    };
    const auto condition = [&](uint32_t tensor) -> Value {
      if (!conditions[tensor].id) {
        conditions[tensor] = g.toBool(value(tensor));
      }
      return conditions[tensor];
    };
    const auto masked = [&](const Value& y, uint32_t mask, int32_t zero) -> Value {
      const std::vector<uint32_t> ones(4, 1);
      if (y.element == g.i16) {
        constants16.push_back(std::vector<int16_t>(1, int16_t(zero)));
        return g.select(condition(mask), y, g.constant(g.i16, ones, constants16.back().data()));
      }
      if (y.element == g.i8) {
        constants8_.push_back(std::vector<int8_t>(1, int8_t(zero)));
        return g.select(condition(mask), y, g.constant(g.i8, ones, constants8_.back().data()));
      }
      return g.select(condition(mask), y, g.splat(4, zero));
    };
    const auto vector32 = [&](const MotionArray& a) -> Value { return g.constant(g.i32, {1, 1, 1, a.count}, a.data); };
    const auto ints = [](const MotionArray& a) -> const int32_t* { return (const int32_t*)a.data; };

    for (const MotionOperation& o : program.ops) {
      const MotionTensor& out = program.tensors[o.out];
      const MotionTensor& in = program.tensors[o.inputs[0]];
      const uint32_t rows = out.rows;
      const uint32_t channels = out.channels;
      Value y;
      if (o.type == MotionOp_Conv) {
        const uint32_t taps = uint32_t(o.params[0]);
        const uint32_t dilation = uint32_t(o.params[1]);
        const bool hasLow = o.params[2] != 0;
        const Value x = value(o.inputs[0]);
        const Value high = in.kind == MotionKind_I16 ? g.scale(x, g.i8, -8) : x;
        const int32_t zeroPoint = in.kind == MotionKind_U8 ? -128 : 0;
        const Value weights = g.constant(g.i8, {channels, 1, taps, in.channels}, o.arrays[0].data);
        const Value bias = g.constant(g.i32, {channels}, o.arrays[hasLow ? 2 : 1].data);
        y = g.conv(high, weights, bias, taps, dilation, zeroPoint);
        if (hasLow) {
          const Value low = g.scale(g.sub(g.cast(x, g.i32), g.scale(high, g.i32, 8)), g.i8, 0);
          zeros.push_back(std::vector<int32_t>(channels, 0));
          const Value zeroBias = g.constant(g.i32, {channels}, zeros.back().data());
          const Value lowWeights = g.constant(g.i8, {channels, 1, taps, in.channels}, o.arrays[1].data);
          const Value minor =
              g.add(g.conv(low, weights, zeroBias, taps, dilation, 0), g.conv(high, lowWeights, zeroBias, taps, dilation, 0));
          y = g.add(y, g.shiftRight(minor, 8, true));
        }
      } else if (o.type == MotionOp_Quant) {
        const Value a = value(o.inputs[0]);
        const bool isLeaky = o.params[2] != 0;
        const uint32_t type = element(out);
        const int32_t zeroPoint = out.kind == MotionKind_U8 ? -128 : 0;
        if (isLeaky) {
          const Value r = g.maximum(g.rescale(a, g.i32, ints(o.arrays[0]), ints(o.arrays[1]), channels),
                                    g.rescale(a, g.i32, ints(o.arrays[2]), ints(o.arrays[3]), channels));
          y = g.scale(r, type, 0, zeroPoint);
        } else {
          y = g.rescale(a, type, ints(o.arrays[0]), ints(o.arrays[1]), channels, zeroPoint);
        }
        const int32_t lo = o.params[0] + zeroPoint;
        const int32_t hi = o.params[1] + zeroPoint;
        if (lo > g.minimumOf(type) || hi < g.maximumOf(type)) {
          y = g.clamp(y, std::max(lo, g.minimumOf(type)), std::min(hi, g.maximumOf(type)));
        }
        if (o.numInputs > 1) {
          y = masked(y, o.inputs[1], zeroPoint);
        }
      } else if (o.type == MotionOp_Resid) {
        const Value r = g.clamp32(g.rescale(value(o.inputs[1]), g.i32, ints(o.arrays[0]), ints(o.arrays[1]), channels), 1 << 30);
        y = g.scale(g.add(g.cast(value(o.inputs[0]), g.i32), r), g.i16, 0);
        if (o.numInputs > 2) {
          y = masked(y, o.inputs[2], 0);
        }
      } else if (o.type == MotionOp_Norm) {
        const Value x = g.clamp32(g.rescale(value(o.inputs[0]), g.i32, ints(o.arrays[0]), ints(o.arrays[1]), channels), 1 << 19);
        const Value a = g.clamp32(g.rescale(value(o.inputs[1]), g.i32, ints(o.arrays[2]), ints(o.arrays[3]), channels), 1 << 19);
        const Value sum = g.add(x, a);
        int32_t log2 = 0;
        while ((2u << log2) <= channels) {
          log2++;
        }
        const Value mean = g.shiftRight(g.add(g.reduceSum(sum, 3), g.splat(4, int32_t(channels / 2))), log2, false);
        const Value d = g.clamp32(g.sub(sum, mean), 32767);
        const Value variance = g.minimum(g.reduceSum(g.mul(d, d, 12), 3), g.splat(4, (1 << 25) - 1));
        const Value v = g.add(g.shiftLeft(variance, 6), g.splat(4, o.params[0]));
        const Value bits = g.shiftRight(g.sub(g.splat(4, 33), g.clz(v)), 1, false);
        Value r = g.binary(21, g.splat(4, 1), bits);
        for (int i = 0; i != 4; i++) {
          r = g.shiftRight(g.add(r, g.divide(v, r)), 1, false);
        }
        const Value n = g.divide(g.shiftLeft(d, 15), r);
        const Value gain = g.mul(g.rescale(n, g.i32, ints(o.arrays[4]), ints(o.arrays[5]), channels), vector32(o.arrays[6]), 0);
        y = g.scale(g.add(gain, vector32(o.arrays[7])), g.i16, 0);
      } else if (o.type == MotionOp_Attn) {
        const uint32_t heads = uint32_t(o.params[0]);
        const uint32_t e = channels;
        const uint32_t d = e / heads;
        const Value qkv = value(o.inputs[0]);
        const auto part = [&](uint32_t index, const std::vector<uint32_t>& perms) {
          return g.transpose(g.reshape(g.slice(qkv, {0, 0, 0, index * e}, {1, 1, rows, e}), {rows, heads, d}), perms);
        };
        Value logits = g.matmul(part(0, {1, 0, 2}), part(1, {1, 2, 0}), 0, 0);
        if (o.numInputs > 1) {
          if (!pads[o.inputs[1]].id) {
            pads[o.inputs[1]] = g.shiftLeft(g.reshape(value(o.inputs[1]), {1, 1, rows}), 30);
          }
          logits = g.sub(logits, pads[o.inputs[1]]);
        }
        std::vector<int32_t> limits(heads);
        for (uint32_t h = 0; h != heads; h++) {
          const double ratio = ldexp(double(ints(o.arrays[0])[h]), -ints(o.arrays[1])[h]);
          limits[h] = int32_t(std::min(double(1 << 30), ceil(65537.0 / ratio)));
        }
        const Value limit = g.constant(g.i32, {1, 1, heads}, g.keep(std::move(limits)));
        const Value difference = g.minimum(g.transpose(g.sub(g.reduceMax(logits, 2), logits), {1, 2, 0}), limit);
        const Value z = g.rescale(difference, g.i32, ints(o.arrays[0]), ints(o.arrays[1]), heads);
        const Value exponent = g.table(g.scale(g.sub(g.splat(3, 32767), z), g.i16, 0), exponents);
        const Value total = g.reduceSum(exponent, 1);
        const Value p = g.divide(g.add(g.mul(exponent, g.splat(3, 255), 0), g.shiftRight(total, 1, false)), total);
        const Value weighted = g.matmul(g.transpose(g.scale(p, g.i8, 0, -128), {2, 0, 1}), part(2, {1, 0, 2}), -128, 0);
        y = g.rescale(g.reshape(g.transpose(weighted, {1, 0, 2}), {1, 1, rows, e}), g.i8, ints(o.arrays[2]), ints(o.arrays[3]), e);
      } else if (o.type == MotionOp_Add) {
        y = g.scale(g.add(g.cast(value(o.inputs[0]), g.i32), constant(o.inputs[1], true)), g.i16, 0);
      } else if (o.type == MotionOp_Clamp) {
        y = value(o.inputs[0]);
        if (o.params[0] > -32768 || o.params[1] < 32767) {
          y = g.clamp(y, o.params[0], o.params[1]);
        }
        if (o.numInputs > 1) {
          y = masked(y, o.inputs[1], 0);
        }
      } else if (o.type == MotionOp_Select) {
        const uint32_t groups = uint32_t(o.params[0]);
        Value c = condition(o.inputs[0]);
        if (groups > 1) {
          const Value m =
              g.reshape(g.tile(g.reshape(value(o.inputs[0]), {1, rows, groups, 1}), {1, 1, 1, channels / groups}), {1, 1, rows, channels});
          c = g.toBool(m);
        }
        y = g.select(c, value(o.inputs[1]), value(o.inputs[2]));
      } else if (o.type == MotionOp_Concat) {
        std::vector<Value> parts;
        for (uint32_t i = 0; i != o.numInputs; i++) {
          parts.push_back(value(o.inputs[i]));
        }
        y = g.concat(o.params[0] ? 3 : 2, parts);
      } else if (o.type == MotionOp_Slice) {
        y = g.slice(value(o.inputs[0]), {0, 0, uint32_t(o.params[0]), 0}, {1, 1, rows, channels});
      } else if (o.type == MotionOp_Upsample) {
        y = g.reshape(g.tile(g.reshape(value(o.inputs[0]), {1, in.rows, 1, channels}), {1, 1, 2, 1}), {1, 1, rows, channels});
      } else if (o.type == MotionOp_Reshape) {
        y = g.reshape(value(o.inputs[0]), {1, 1, rows, channels});
      }
      LVK_ASSERT(y.id);
      values[o.out] = y;
    }
    for (const MotionPort& port : program.outputs) {
      g.output(values[port.tensor]);
    }
    numOps_ = g.numOps();
    const std::vector<uint32_t> spirv = g.build();
    lvk::Result result;
    const auto addPort = [&](const MotionPort& port, const Value& v, bool isInput) -> bool {
      const lvk::TensorDesc desc = {.format = g.format(v.element), .rank = 4, .dimensions = {v.dims[0], v.dims[1], v.dims[2], v.dims[3]}};
      const bool isUnsigned = program.tensors[port.tensor].kind == MotionKind_U8;
      Port p = {.name = port.name,
                .count = v.dims[2] * v.dims[3],
                .elementSize = v.element == g.i8    ? 1u
                               : v.element == g.i16 ? 2u
                                                    : 4u,
                .zeroPoint = isUnsigned ? -128 : 0,
                .isInput = isInput};
      p.buffer = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                    .storage = lvk::StorageType_HostVisible,
                                    .size = ctx->getTensorBufferSize(desc),
                                    .debugName = "Buffer: motion graph tensor"});
      p.tensor = ctx->createTensorBufferAliasing(p.buffer, 0, desc, "Tensor: motion graph", &result);
      p.staging.assign(p.count, 0);
      const bool isOk = result.isOk() && p.buffer.valid();
      ports_.push_back(std::move(p));
      return isOk;
    };
    for (size_t i = 0; i != program.inputs.size(); i++) {
      if (!addPort(program.inputs[i], g.inputs()[i], true)) {
        LLOGW("Cannot create a data graph tensor: %s\n", result.message);
        return false;
      }
    }
    for (size_t i = 0; i != program.outputs.size(); i++) {
      if (!addPort(program.outputs[i], g.outputs()[i], false)) {
        LLOGW("Cannot create a data graph tensor: %s\n", result.message);
        return false;
      }
    }
    for (const Port& p : ports_) {
      (p.isInput ? inputDescs_ : outputDescs_).push_back(ctx->getTensorDesc(p.tensor));
      (p.isInput ? inputTensors_ : outputTensors_).push_back(p.tensor);
    }
    smGraph_ =
        ctx->createShaderModule({spirv.data(), spirv.size() * sizeof(uint32_t), lvk::Stage_DataGraph, "Shader Module: motion graph"});
    return smGraph_.valid();
  }
  bool finish() {
    lvk::Result result;
    pipeline_ = ctx_->createDataGraphPipeline(
        {
            .smGraph = smGraph_,
            .inputs = {inputDescs_.data(), inputDescs_.size()},
            .outputs = {outputDescs_.data(), outputDescs_.size()},
            .constants = {graph_.constants.data(), graph_.constants.size()},
            .debugName = "Pipeline: motion graph",
        },
        &result);
    if (!result.isOk()) {
      LLOGW("Cannot create the data graph of %s: %s\n", name_.c_str(), result.message);
    }
    return result.isOk();
  }

  uint32_t numOps() const {
    return numOps_;
  }
  int32_t* port(const char* name, uint32_t* count = nullptr) const override {
    for (const Port& p : ports_) {
      if (p.name == name) {
        if (count) {
          *count = p.count;
        }
        return const_cast<int32_t*>(p.staging.data());
      }
    }
    LVK_ASSERT(false);
    return nullptr;
  }
  void flushInputs() const override {
    for (const Port& p : ports_) {
      if (!p.isInput) {
        continue;
      }
      uint8_t* dst = ctx_->getMappedPtr(p.buffer);
      for (uint32_t i = 0; i != p.count; i++) {
        const int32_t v = p.staging[i] + p.zeroPoint;
        if (p.elementSize == 1) {
          ((int8_t*)dst)[i] = int8_t(v);
        } else if (p.elementSize == 2) {
          ((int16_t*)dst)[i] = int16_t(v);
        } else {
          ((int32_t*)dst)[i] = v;
        }
      }
      ctx_->flushMappedMemory(p.buffer, 0, size_t(p.count) * p.elementSize);
    }
  }
  void fetchOutputs() const override {
    for (const Port& p : ports_) {
      if (p.isInput) {
        continue;
      }
      const uint8_t* src = ctx_->getMappedPtr(p.buffer);
      int32_t* dst = const_cast<int32_t*>(p.staging.data());
      for (uint32_t i = 0; i != p.count; i++) {
        const int32_t v = p.elementSize == 1   ? ((const int8_t*)src)[i]
                          : p.elementSize == 2 ? ((const int16_t*)src)[i]
                                               : ((const int32_t*)src)[i];
        dst[i] = v - p.zeroPoint;
      }
    }
  }
  uint32_t numSteps() const override {
    return 1;
  }
  bool isGraphicsQueueOnly() const override {
    return true;
  }
  void dispatch(lvk::ICommandBuffer& buf, uint32_t first, uint32_t count, bool isDumping = false) const override {
    if (!first && count) {
      buf.cmdDispatchDataGraph(pipeline_, {inputTensors_.data(), inputTensors_.size()}, {outputTensors_.data(), outputTensors_.size()});
    }
  }

 private:
  struct Port {
    std::string name;
    uint32_t count = 0;
    uint32_t elementSize = 4;
    int32_t zeroPoint = 0;
    bool isInput = false;
    lvk::Holder<lvk::BufferHandle> buffer;
    lvk::Holder<lvk::TensorHandle> tensor;
    std::vector<int32_t> staging;
  };

  lvk::IContext* ctx_ = nullptr;
  uint32_t numOps_ = 0;
  std::string name_;
  MotionTosa graph_;
  std::deque<std::vector<int8_t>> constants8_;
  std::deque<std::vector<int16_t>> constants16_;
  std::deque<std::vector<int32_t>> zeros_;
  std::vector<lvk::TensorDesc> inputDescs_;
  std::vector<lvk::TensorDesc> outputDescs_;
  lvk::Holder<lvk::ShaderModuleHandle> smGraph_;
  std::vector<Port> ports_;
  std::vector<lvk::TensorHandle> inputTensors_;
  std::vector<lvk::TensorHandle> outputTensors_;
  lvk::Holder<lvk::DataGraphPipelineHandle> pipeline_;
};
