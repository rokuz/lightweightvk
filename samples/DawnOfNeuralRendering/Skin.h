/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cfloat>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "../Bistro.h"
#include "Deferred.h"
#include "Hero.h"
#include "SkinShaders.h"

namespace dawn::skin {

enum RealtimeFlag {
  RealtimeFlag_Transmission = 1 << 0,
  RealtimeFlag_ExitRay = 1 << 1,
  RealtimeFlag_ExitBounce = 1 << 2,
  RealtimeFlag_Denoise = 1 << 3,
  RealtimeFlag_HairVoxels = 1 << 6,
};

enum Flag {
  Flag_Specular = 1 << 0,
  Flag_Bump = 1 << 1,
  Flag_AlbedoMap = 1 << 2,
  Flag_EnvironmentSampling = 1 << 3,
  Flag_HairAlbedo = 1 << 4,
};

enum Material {
  Material_Skin = 0,
  Material_Eye,
  Material_Cornea,
  Material_Hair,
  Material_Cloth,
  Material_Count,
};

struct SkinVertex {
  vec3 position;
  vec3 normal;
  vec2 uv;
};

struct GPUFrame {
  vec4 cameraPos;
  vec4 cameraRight;
  vec4 cameraUp;
  vec4 cameraForward;
  vec4 lightDir;
  vec4 lightRadiance;
  vec4 meanFreePath;
  vec4 specular;
  vec4 environment;
  vec4 bump;
  vec4 hairColors[2];
  vec4 cornea;
  vec4 skinTint;
  mat4 viewProj;
  mat4 invViewProj;
  mat4 prevViewProj;
  mat4 reproject;
  vec4 jitter;
  vec4 realtime;
  vec4 sh[9];
  vec4 sunDir;
  vec4 sunIrradiance;
  vec4 wind;
  vec4 windTime;
  vec4 hairGridMin;
  vec4 hairGridSize;
  uint64_t vertices;
  uint64_t indices;
  uint64_t environmentCdf;
  vec2 resolution;
  uint32_t environmentWidth;
  uint32_t environmentHeight;
  uint32_t tlas;
  uint32_t texAlbedo;
  uint32_t texHeight;
  uint32_t texEnvironment;
  uint32_t samplerLinear;
  uint32_t samplerEnvironment;
  uint32_t texPrevious;
  uint32_t sampleIndex;
  uint32_t samplesPerFrame;
  uint32_t frameSeed;
  uint32_t maxWalkSteps;
  uint32_t maxBounces;
  uint32_t mode;
  uint32_t flags;
  float rayOffset;
  uint32_t texEye;
  uint32_t texCloth;
  uint32_t texClothNormal;
  uint32_t firstTriangle[Material_Count];
  uint32_t texFiltered;
  uint32_t numFilteredMips;
  uint32_t texScatter;
  uint32_t texSurface;
  uint32_t texGAlbedo;
  uint32_t texDepth;
  uint32_t texColor;
  uint32_t texHistory;
  uint32_t samplerClamp;
  uint32_t realtimeFlags;
  uint32_t texPreviousDiffuse;
  uint32_t texStrands;
  uint32_t texHairGrid;
  uint32_t samplerHairGrid;
  uint32_t texFeatures1;
  uint32_t texWalk;
  uint32_t texFeatures0;
  uint32_t padding0;
  uint32_t padding1;
  vec4 anchor;
  mat4 rasterPreviousViewProj;
  uint64_t worldVertices;
  uint64_t worldIndices;
  uint64_t worldMaterials;
  uint64_t worldParams;
  uint64_t previousVertices;
  uint32_t worldTLAS;
  uint32_t worldSampler;
  float lightRange;
  uint32_t padding2;
};
static_assert(sizeof(GPUFrame) == 16 * 47 + 8 * 3 + 8 + 4 * (39 + Material_Count) + 16 + 64 + 8 * 5 + 16);

struct SurfacePushConstants {
  uint64_t frame;
  uint32_t material;
  uint32_t firstPrimitive = 0;
};

struct TracePushConstants {
  vec2 clipRotation;
  uint64_t frame;
};

struct DenoiseGatherPushConstants {
  uint64_t inputs;
  uint32_t texWalk;
  uint32_t texDiffuse;
  uint32_t texAlbedo;
  uint32_t texFeatures0;
  uint32_t texFeatures1;
  int32_t width;
  int32_t height;
  int32_t widthHalf;
  int32_t heightHalf;
  uint32_t walkOffset;
  uint64_t historyIn;
  uint64_t historyOut;
  uint32_t texMotion;
};

struct DenoiseMaskPushConstants {
  uint64_t history;
  uint64_t cells;
  uint64_t mask;
  int32_t width;
  int32_t height;
  int32_t maskWidth;
  int32_t maskHeight;
  int32_t radius;
};

struct CoopConvPushConstants {
  uint64_t inA;
  uint64_t inB;
  uint64_t weights;
  uint64_t biases;
  uint64_t outputs;
  uint64_t mask;
  int32_t widthA;
  int32_t heightA;
  int32_t width;
  int32_t height;
  int32_t maskWidth;
  int32_t maskHeight;
};

struct DenoiseConvPushConstants {
  uint64_t inA;
  uint64_t inB;
  uint64_t weights;
  uint64_t outputs;
  uint64_t residual;
  uint64_t mask;
  int32_t width;
  int32_t height;
  int32_t widthA;
  int32_t heightA;
  int32_t maskWidth;
  int32_t maskHeight;
};

struct ShadingPushConstants {
  uint64_t frame;
  uint32_t texVisibility;
  uint32_t texScatter;
  uint32_t texSurface;
  uint32_t texAlbedo;
  uint32_t texFeatures0;
  uint32_t texFeatures1;
  uint32_t texWalk;
  uint32_t texStrands;
};

struct HairWindPushConstants {
  uint64_t vertices;
  uint64_t rest;
  vec4 wind;
  float time;
  uint32_t first;
  uint32_t count;
};

struct HairVoxelizePushConstants {
  vec4 gridMin;
  uint64_t vertices;
  uint64_t segments;
  uint64_t density;
  uint32_t dimX;
  uint32_t dimY;
  uint32_t dimZ;
  uint32_t count;
};

struct HairGridPushConstants {
  uint64_t density;
  uint32_t dimX;
  uint32_t dimY;
  uint32_t dimZ;
  uint32_t image;
};

struct DenoiseComposePushConstants {
  vec2 clipRotation;
  uint64_t prediction;
  uint64_t inputs;
  uint32_t texColor;
  uint32_t texDiffuse;
  uint32_t texAlbedo;
  uint32_t texFeatures1;
  int32_t widthHalf;
  int32_t heightHalf;
  uint64_t aux = 0;
};

enum DenoiseBuffer {
  DenoiseBuffer_Inputs = 0,
  DenoiseBuffer_Temp,
  DenoiseBuffer_Prediction,
  DenoiseBuffer_Skip,
};

struct DenoiseLayer {
  uint32_t numInputsA = 0;
  uint32_t numInputsB = 0;
  uint32_t numOutputs = 0;
  uint32_t kernel = 3;
  uint32_t mode = 0;
  uint32_t level = 0;
  uint32_t levelA = 0;
  bool hasReLU = true;
  bool hasResidual = false;
  uint32_t weightOffset = 0;
  uint32_t biasOffset = 0;
  uint32_t bufferA = 0;
  uint32_t bufferB = 0;
  uint32_t bufferOut = 0;
  uint32_t outputGroup = 1;
  uint32_t rawWeightOffset = 0;
  uint32_t rawBiasOffset = 0;
  uint32_t maskDistance = 0;
};

const uint32_t kSkinMaskCell = 8;

struct CoopBuffer {
  uint32_t level = 0;
  uint32_t channels = 0;
  bool isFloat = false;
};

struct CoopLayer {
  uint32_t level = 0;
  uint32_t levelA = 0;
  uint32_t bufferA = 0;
  uint32_t bufferB = 0;
  uint32_t bufferOut = 0;
  uint32_t rows = 1;
};

const uint32_t kCoopBlockRows = 4;

struct CoopNet {
  std::vector<CoopBuffer> bufferDescs;
  std::vector<CoopLayer> layers;
  std::vector<lvk::Holder<lvk::ShaderModuleHandle>> modules;
  std::vector<lvk::Holder<lvk::ComputePipelineHandle>> pipelines;
  lvk::Holder<lvk::BufferHandle> weights;
  lvk::Holder<lvk::BufferHandle> biases;
  std::vector<lvk::Holder<lvk::BufferHandle>> buffers;
  uint32_t numLevels = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};

struct ConvNet {
  std::vector<DenoiseLayer> layers;
  std::vector<float> rawWeights;
  std::vector<lvk::Holder<lvk::ShaderModuleHandle>> modules;
  std::vector<lvk::Holder<lvk::ComputePipelineHandle>> pipelines;
  lvk::Holder<lvk::BufferHandle> weights;
  std::vector<lvk::Holder<lvk::BufferHandle>> buffers;
  uint32_t numInputs = 0;
  uint32_t numLevels = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t maskRadius = 0;
};

struct GraphConv {
  uint32_t numInputs = 0;
  uint32_t numOutputs = 0;
  uint32_t kernel = 3;
};

struct GraphNet {
  std::vector<uint8_t> file;
  std::vector<GraphConv> convs;
  std::vector<lvk::DataGraphConstant> constants;
  uint32_t numInputs = 0;
  uint32_t numOutputs = 0;
  uint32_t numLevels = 0;
  uint32_t baseWidth = 0;
  float outputScale = 1.0f;
  uint32_t width = 0;
  uint32_t height = 0;
  lvk::Holder<lvk::BufferHandle> bufInput;
  lvk::Holder<lvk::BufferHandle> bufOutput;
  lvk::Holder<lvk::TensorHandle> tensorInput;
  lvk::Holder<lvk::TensorHandle> tensorOutput;
  lvk::Holder<lvk::DataGraphPipelineHandle> pipeline;
};

class UNetGraphBuilder final {
 public:
  UNetGraphBuilder() {
    tosa_ = nextId_++;
    int8_ = declare(OpTypeInt, 0, {8, 0});
    int16_ = declare(OpTypeInt, 0, {16, 0});
    int32_ = declare(OpTypeInt, 0, {32, 0});
  }

  uint32_t input(uint32_t height, uint32_t width, uint32_t channels) {
    input_ = newValue(height, width, channels, int8_);
    return input_;
  }
  uint32_t conv(uint32_t value, uint32_t numOutputs, uint32_t kernel) {
    const Value v = values_.at(value);
    const uint32_t one = constUint(1);
    const uint32_t pad = constUint(kernel / 2);
    const uint32_t weights = declare(OpGraphConstantARM, typeTensor(int8_, {numOutputs, kernel, kernel, v.c}), {constantId_++});
    const uint32_t biases = declare(OpGraphConstantARM, typeTensor(int32_, {numOutputs}), {constantId_++});
    return op(v.h,
              v.w,
              numOutputs,
              int32_,
              TOSA_CONV2D,
              {constTensor(int32_, {pad, pad, pad, pad}),
               constTensor(int32_, {one, one}),
               constTensor(int32_, {one, one}),
               constUint(kAccInt32),
               constBool(false),
               value,
               weights,
               biases,
               constTensor(int8_, {declare(OpConstant, int8_, {128})}),
               constTensor(int8_, {declare(OpConstant, int8_, {0})})});
  }
  uint32_t rescale(uint32_t value, bool isInt16Output) {
    const Value v = values_.at(value);
    const uint32_t multipliers = declare(OpGraphConstantARM, typeTensor(int32_, {v.c}), {constantId_++});
    const uint32_t shifts = declare(OpGraphConstantARM, typeTensor(int8_, {v.c}), {constantId_++});
    const uint32_t out = isInt16Output ? int16_ : int8_;
    return op(v.h,
              v.w,
              v.c,
              out,
              TOSA_RESCALE,
              {constBool(true),
               constUint(kRoundingSingle),
               constBool(true),
               constBool(false),
               constBool(false),
               value,
               multipliers,
               shifts,
               constTensor(int32_, {constUint(0)}),
               constTensor(out, {declare(OpConstant, out, {isInt16Output ? 0u : 128u})})});
  }
  uint32_t maxPool(uint32_t value) {
    const Value v = values_.at(value);
    const uint32_t two = constUint(2);
    const uint32_t zero = constUint(0);
    return op(v.h / 2,
              v.w / 2,
              v.c,
              v.element,
              TOSA_MAX_POOL2D,
              {constTensor(int32_, {two, two}),
               constTensor(int32_, {two, two}),
               constTensor(int32_, {zero, zero, zero, zero}),
               constUint(kNanPropagate),
               value});
  }
  uint32_t upsample(uint32_t value) {
    const Value v = values_.at(value);
    const uint32_t minusOne = constUint(0xFFFFFFFFu);
    const uint32_t one = constUint(1);
    return op(v.h * 2,
              v.w * 2,
              v.c,
              v.element,
              TOSA_RESIZE,
              {constUint(kResizeNearest),
               value,
               constTensor(int32_, {constUint(4), constUint(2), constUint(4), constUint(2)}),
               constTensor(int32_, {minusOne, minusOne}),
               constTensor(int32_, {one, one})});
  }
  uint32_t concat(uint32_t a, uint32_t b) {
    const Value va = values_.at(a);
    const Value vb = values_.at(b);
    return op(va.h, va.w, va.c + vb.c, va.element, TOSA_CONCAT, {constUint(3), a, b});
  }

  std::vector<uint32_t> build(uint32_t output) {
    const uint32_t varInput = nextId_++;
    const uint32_t varOutput = nextId_++;
    const uint32_t zero = constUint(0);
    const uint32_t typeInput = typeValue(input_);
    const uint32_t typeOutput = typeValue(output);
    const uint32_t pointerInput = declare(OpTypePointer, 0, {StorageClassUniformConstant, typeInput});
    const uint32_t pointerOutput = declare(OpTypePointer, 0, {StorageClassUniformConstant, typeOutput});
    const uint32_t typeGraph = declare(OpTypeGraphARM, 0, {1, typeInput, typeOutput});
    const uint32_t graph = nextId_++;

    std::vector<uint32_t> spirv = {MagicNumber, Version1_6, 0, 0, 0};
    const uint32_t capabilities[] = {
        CapabilityShader, CapabilityInt8, CapabilityInt16, CapabilityTensorsARM, CapabilityGraphARM, CapabilityVulkanMemoryModel};
    for (const uint32_t capability : capabilities) {
      emit(spirv, OpCapability, {capability});
    }
    emit(spirv, OpExtension, literalString("SPV_ARM_tensors"));
    emit(spirv, OpExtension, literalString("SPV_ARM_graph"));
    std::vector<uint32_t> import = {tosa_};
    for (const uint32_t w : literalString("TOSA.001000.1")) {
      import.push_back(w);
    }
    emit(spirv, OpExtInstImport, import);
    emit(spirv, OpMemoryModel, {AddressingModelLogical, MemoryModelVulkan});
    emit(spirv, OpDecorate, {varInput, DecorationDescriptorSet, 0});
    emit(spirv, OpDecorate, {varInput, DecorationBinding, 0});
    emit(spirv, OpDecorate, {varOutput, DecorationDescriptorSet, 0});
    emit(spirv, OpDecorate, {varOutput, DecorationBinding, 1});
    spirv.insert(spirv.end(), declarations_.begin(), declarations_.end());
    emit(spirv, OpVariable, {pointerInput, varInput, StorageClassUniformConstant});
    emit(spirv, OpVariable, {pointerOutput, varOutput, StorageClassUniformConstant});
    std::vector<uint32_t> entryPoint = {graph};
    for (const uint32_t w : literalString("main")) {
      entryPoint.push_back(w);
    }
    entryPoint.push_back(varInput);
    entryPoint.push_back(varOutput);
    emit(spirv, OpGraphEntryPointARM, entryPoint);
    emit(spirv, OpGraphARM, {typeGraph, graph});
    emit(spirv, OpGraphInputARM, {typeInput, input_, zero});
    spirv.insert(spirv.end(), body_.begin(), body_.end());
    emit(spirv, OpGraphSetOutputARM, {output, zero});
    emit(spirv, OpGraphEndARM, {});
    spirv[3] = nextId_;
    return spirv;
  }

 private:
  struct Value {
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t c = 0;
    uint32_t element = 0;
  };

  enum : uint32_t {
    MagicNumber = 0x07230203,
    Version1_6 = 0x00010600,
    OpExtension = 10,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpMemoryModel = 14,
    OpCapability = 17,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeArray = 28,
    OpTypePointer = 32,
    OpConstantTrue = 41,
    OpConstantFalse = 42,
    OpConstant = 43,
    OpConstantComposite = 44,
    OpVariable = 59,
    OpDecorate = 71,
    OpTypeTensorARM = 4163,
    OpGraphConstantARM = 4181,
    OpGraphEntryPointARM = 4182,
    OpGraphARM = 4183,
    OpGraphInputARM = 4184,
    OpGraphSetOutputARM = 4185,
    OpGraphEndARM = 4186,
    OpTypeGraphARM = 4190,
    CapabilityShader = 1,
    CapabilityInt16 = 22,
    CapabilityInt8 = 39,
    CapabilityTensorsARM = 4174,
    CapabilityGraphARM = 4191,
    CapabilityVulkanMemoryModel = 5345,
    AddressingModelLogical = 0,
    MemoryModelVulkan = 3,
    StorageClassUniformConstant = 0,
    DecorationBinding = 33,
    DecorationDescriptorSet = 34,
    TOSA_CONV2D = 2,
    TOSA_MAX_POOL2D = 7,
    TOSA_CONCAT = 54,
    TOSA_RESIZE = 63,
    TOSA_RESCALE = 65,
    kAccInt32 = 1,
    kNanPropagate = 1,
    kResizeNearest = 1,
    kRoundingSingle = 1,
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
  uint32_t declare(uint32_t opcode, uint32_t resultType, const std::vector<uint32_t>& operands) {
    std::vector<uint32_t> key = {opcode, resultType};
    key.insert(key.end(), operands.begin(), operands.end());
    const std::string keyBytes(reinterpret_cast<const char*>(key.data()), key.size() * sizeof(uint32_t));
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
    return declare(OpConstant, int32_, {v});
  }
  uint32_t constBool(bool v) {
    return declare(v ? OpConstantTrue : OpConstantFalse, declare(OpTypeBool, 0, {}), {});
  }
  uint32_t typeTensor(uint32_t element, const std::vector<uint32_t>& dims) {
    const uint32_t rank = constUint(uint32_t(dims.size()));
    std::vector<uint32_t> values;
    for (const uint32_t d : dims) {
      values.push_back(constUint(d));
    }
    const uint32_t shape = declare(OpConstantComposite, declare(OpTypeArray, 0, {int32_, rank}), values);
    return declare(OpTypeTensorARM, 0, {element, rank, shape});
  }
  uint32_t typeValue(uint32_t value) {
    const Value v = values_.at(value);
    return typeTensor(v.element, {1, v.h, v.w, v.c});
  }
  uint32_t constTensor(uint32_t element, const std::vector<uint32_t>& values) {
    return declare(OpConstantComposite, typeTensor(element, {uint32_t(values.size())}), values);
  }
  uint32_t newValue(uint32_t h, uint32_t w, uint32_t c, uint32_t element) {
    const uint32_t id = nextId_++;
    values_[id] = {h, w, c, element};
    return id;
  }
  uint32_t op(uint32_t h, uint32_t w, uint32_t c, uint32_t element, uint32_t instruction, const std::vector<uint32_t>& operands) {
    const uint32_t type = typeTensor(element, {1, h, w, c});
    const uint32_t id = newValue(h, w, c, element);
    std::vector<uint32_t> words = {type, id, tosa_, instruction};
    words.insert(words.end(), operands.begin(), operands.end());
    emit(body_, OpExtInst, words);
    return id;
  }

  uint32_t nextId_ = 1;
  uint32_t tosa_ = 0;
  uint32_t int8_ = 0;
  uint32_t int16_ = 0;
  uint32_t int32_ = 0;
  uint32_t input_ = 0;
  uint32_t constantId_ = 0;
  std::unordered_map<uint32_t, Value> values_;
  std::vector<uint32_t> declarations_;
  std::vector<uint32_t> body_;
  std::unordered_map<std::string, uint32_t> declared_;
};

struct HeightMap {
  uint16_t* texels = nullptr;
  int width = 0;
  int height = 0;

  float sample(vec2 uv) const {
    const float x = glm::clamp(uv.x * float(width) - 0.5f, 0.0f, float(width - 1));
    const float y = glm::clamp(uv.y * float(height) - 0.5f, 0.0f, float(height - 1));
    const int x0 = (int)x;
    const int y0 = (int)y;
    const int x1 = std::min(x0 + 1, width - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float fx = x - float(x0);
    const float fy = y - float(y0);
    const float top = glm::mix(float(texels[y0 * width + x0]), float(texels[y0 * width + x1]), fx);
    const float bottom = glm::mix(float(texels[y1 * width + x0]), float(texels[y1 * width + x1]), fx);
    return glm::mix(top, bottom, fy) / 65535.0f;
  }
};

struct SkinMesh {
  std::vector<SkinVertex> vertices;
  std::vector<uint32_t> indices;
  uint32_t firstTriangle[Material_Count] = {};
  uint32_t numTriangles[Material_Count] = {};
  vec3 boundsMin = vec3(0.0f);
  vec3 boundsMax = vec3(0.0f);
  vec3 hairColors[2] = {};
  bool hasHairColors = false;
  bool hasHairAlbedo = false;
  uint32_t hairFirstVertex = 0;
  uint32_t hairNumVertices = 0;
  uint32_t numCoatTriangles = 0;
  std::vector<uint32_t> hairSegments;
  std::vector<uint32_t> hairStrands;
  uint32_t hairGridDim[3] = {};
  vec3 hairGridMin = vec3(0.0f);
  float hairGridVoxel = 1.0f;
};

const float kMaxWindOffset = 0.02f;

struct QuadMesh {
  std::vector<vec3> positions;
  std::vector<uint32_t> quads;
  std::vector<vec2> uvs;
};

void subdivideCatmullClark(QuadMesh& mesh) {
  struct EdgeRef {
    uint64_t key;
    uint32_t corner;
  };
  const uint32_t numVertices = (uint32_t)mesh.positions.size();
  const uint32_t numCorners = (uint32_t)mesh.quads.size();
  const uint32_t numFaces = numCorners / 4;
  std::vector<vec3> facePoints(numFaces);
  for (uint32_t f = 0; f != numFaces; f++) {
    const uint32_t* q = &mesh.quads[4 * f];
    facePoints[f] = 0.25f * (mesh.positions[q[0]] + mesh.positions[q[1]] + mesh.positions[q[2]] + mesh.positions[q[3]]);
  }
  std::vector<EdgeRef> refs(numCorners);
  for (uint32_t c = 0; c != numCorners; c++) {
    const uint32_t a = mesh.quads[c];
    const uint32_t b = mesh.quads[(c & ~3u) + ((c + 1) & 3u)];
    refs[c] = {(uint64_t(std::min(a, b)) << 32) | std::max(a, b), c};
  }
  std::sort(refs.begin(), refs.end(), [](const EdgeRef& a, const EdgeRef& b) { return a.key < b.key; });
  std::vector<uint32_t> edgeOfCorner(numCorners);
  std::vector<vec3> edgePoints;
  std::vector<vec3> faceSum(numVertices, vec3(0.0f));
  std::vector<vec3> edgeSum(numVertices, vec3(0.0f));
  std::vector<vec3> boundarySum(numVertices, vec3(0.0f));
  std::vector<uint32_t> numFacesOfVertex(numVertices, 0);
  std::vector<uint32_t> numEdgesOfVertex(numVertices, 0);
  std::vector<uint8_t> isBoundary(numVertices, 0);
  for (uint32_t c = 0; c != numCorners; c++) {
    faceSum[mesh.quads[c]] += facePoints[c / 4];
    numFacesOfVertex[mesh.quads[c]]++;
  }
  for (size_t first = 0; first != refs.size();) {
    size_t last = first;
    vec3 adjacent = vec3(0.0f);
    while (last != refs.size() && refs[last].key == refs[first].key) {
      edgeOfCorner[refs[last].corner] = (uint32_t)edgePoints.size();
      adjacent += facePoints[refs[last].corner / 4];
      last++;
    }
    const uint32_t a = uint32_t(refs[first].key >> 32);
    const uint32_t b = uint32_t(refs[first].key);
    const vec3 middle = 0.5f * (mesh.positions[a] + mesh.positions[b]);
    const bool isInterior = last - first == 2;
    edgePoints.push_back(isInterior ? 0.5f * middle + 0.25f * adjacent : middle);
    edgeSum[a] += middle;
    edgeSum[b] += middle;
    numEdgesOfVertex[a]++;
    numEdgesOfVertex[b]++;
    if (!isInterior) {
      isBoundary[a] = 1;
      isBoundary[b] = 1;
      boundarySum[a] += mesh.positions[b];
      boundarySum[b] += mesh.positions[a];
    }
    first = last;
  }
  const uint32_t numEdges = (uint32_t)edgePoints.size();
  std::vector<vec3> positions(numVertices + numEdges + numFaces);
  for (uint32_t v = 0; v != numVertices; v++) {
    const vec3 p = mesh.positions[v];
    const float n = float(numFacesOfVertex[v]);
    positions[v] = isBoundary[v]         ? 0.75f * p + 0.125f * boundarySum[v]
                   : numFacesOfVertex[v] ? (faceSum[v] / n + 2.0f * edgeSum[v] / float(numEdgesOfVertex[v]) + (n - 3.0f) * p) / n
                                         : p;
  }
  std::copy(edgePoints.begin(), edgePoints.end(), positions.begin() + numVertices);
  std::copy(facePoints.begin(), facePoints.end(), positions.begin() + numVertices + numEdges);
  std::vector<uint32_t> quads(4 * size_t(numCorners));
  std::vector<vec2> uvs(4 * size_t(numCorners));
  for (uint32_t f = 0; f != numFaces; f++) {
    const vec2* uv = &mesh.uvs[4 * f];
    const vec2 uvFace = 0.25f * (uv[0] + uv[1] + uv[2] + uv[3]);
    for (uint32_t i = 0; i != 4; i++) {
      const uint32_t next = (i + 1) & 3u;
      const uint32_t previous = (i + 3) & 3u;
      const size_t out = 4 * size_t(4 * f + i);
      quads[out + 0] = mesh.quads[4 * f + i];
      quads[out + 1] = numVertices + edgeOfCorner[4 * f + i];
      quads[out + 2] = numVertices + numEdges + f;
      quads[out + 3] = numVertices + edgeOfCorner[4 * f + previous];
      uvs[out + 0] = uv[i];
      uvs[out + 1] = 0.5f * (uv[i] + uv[next]);
      uvs[out + 2] = uvFace;
      uvs[out + 3] = 0.5f * (uv[i] + uv[previous]);
    }
  }
  mesh.positions = std::move(positions);
  mesh.quads = std::move(quads);
  mesh.uvs = std::move(uvs);
}

bool loadSkinMesh(VulkanApp& app,
                  const std::string& fileName,
                  int numSubdivisions,
                  const HeightMap& heightMap,
                  vec2 displacement,
                  SkinMesh& out) {
  const fastObjCallbacks callbacks = {
      .file_open = bistroMemFileOpen,
      .file_close = bistroMemFileClose,
      .file_read = bistroMemFileRead,
      .file_size = bistroMemFileSize,
  };
  fastObjMesh* obj = fast_obj_read_with_callbacks(fileName.c_str(), &callbacks, &app);
  SCOPE_EXIT {
    if (obj) {
      fast_obj_destroy(obj);
    }
  };
  if (!obj || !obj->face_count) {
    return false;
  }
  QuadMesh mesh;
  mesh.positions.resize(obj->position_count);
  for (uint32_t i = 0; i != obj->position_count; i++) {
    mesh.positions[i] = vec3(obj->positions[3 * i + 0], obj->positions[3 * i + 1], obj->positions[3 * i + 2]);
  }
  uint32_t first = 0;
  for (uint32_t face = 0; face != obj->face_count; face++) {
    if (obj->face_vertices[face] != 4) {
      LLOGW("The head is expected to be a quad mesh\n");
      return false;
    }
    for (uint32_t i = 0; i != 4; i++) {
      const fastObjIndex index = obj->indices[first + i];
      mesh.quads.push_back(index.p);
      mesh.uvs.push_back(vec2(obj->texcoords[index.t * 2 + 0], 1.0f - obj->texcoords[index.t * 2 + 1]));
    }
    first += 4;
  }
  for (int i = 0; i < numSubdivisions; i++) {
    subdivideCatmullClark(mesh);
  }

  const size_t numPositions = mesh.positions.size();
  const size_t numCorners = mesh.quads.size();
  auto computeNormals = [&mesh, numPositions, numCorners]() -> std::vector<vec3> {
    std::vector<vec3> normals(numPositions, vec3(0.0f));
    for (size_t c = 0; c != numCorners; c += 4) {
      const uint32_t* q = &mesh.quads[c];
      const vec3 n = glm::cross(mesh.positions[q[2]] - mesh.positions[q[0]], mesh.positions[q[3]] - mesh.positions[q[1]]);
      for (uint32_t i = 0; i != 4; i++) {
        normals[q[i]] += n;
      }
    }
    for (vec3& n : normals) {
      n = glm::dot(n, n) > 0.0f ? glm::normalize(n) : vec3(0.0f, 1.0f, 0.0f);
    }
    return normals;
  };
  const std::vector<vec3> normals = computeNormals();
  if (heightMap.texels && displacement.x != 0.0f) {
    std::vector<float> heights(numPositions, 0.0f);
    std::vector<uint32_t> counts(numPositions, 0);
    for (size_t c = 0; c != numCorners; c++) {
      heights[mesh.quads[c]] += heightMap.sample(mesh.uvs[c]);
      counts[mesh.quads[c]]++;
    }
    for (size_t i = 0; i != numPositions; i++) {
      const float h = counts[i] ? heights[i] / float(counts[i]) : displacement.y;
      mesh.positions[i] += normals[i] * ((h - displacement.y) * displacement.x);
    }
  }

  struct Corner {
    uint32_t position;
    uint16_t u;
    uint16_t v;
  };
  std::vector<Corner> corners;
  corners.reserve(numCorners / 4 * 6);
  for (size_t c = 0; c != numCorners; c += 4) {
    for (const uint32_t i : {0u, 1u, 2u, 0u, 2u, 3u}) {
      const vec2 uv = glm::clamp(mesh.uvs[c + i], vec2(0.0f), vec2(1.0f));
      corners.push_back({mesh.quads[c + i], uint16_t(uv.x * 65535.0f + 0.5f), uint16_t(uv.y * 65535.0f + 0.5f)});
    }
  }
  const size_t numIndices = corners.size();
  std::vector<uint32_t> remap(numIndices);
  const size_t numVertices = meshopt_generateVertexRemap(remap.data(), nullptr, numIndices, corners.data(), numIndices, sizeof(Corner));
  out.indices.resize(numIndices);
  out.vertices.resize(numVertices);
  out.boundsMin = vec3(FLT_MAX);
  out.boundsMax = vec3(-FLT_MAX);
  for (size_t i = 0; i != numIndices; i++) {
    const Corner& corner = corners[i];
    out.indices[i] = remap[i];
    out.vertices[remap[i]] = {
        .position = mesh.positions[corner.position],
        .normal = normals[corner.position],
        .uv = vec2(corner.u, corner.v) / 65535.0f,
    };
    out.boundsMin = glm::min(out.boundsMin, mesh.positions[corner.position]);
    out.boundsMax = glm::max(out.boundsMax, mesh.positions[corner.position]);
  }
  out.numTriangles[Material_Skin] = (uint32_t)numIndices / 3;
  return true;
}

void loadParts(VulkanApp& app, const std::string& fileName, SkinMesh& out) {
  const fastObjCallbacks callbacks = {
      .file_open = bistroMemFileOpen,
      .file_close = bistroMemFileClose,
      .file_read = bistroMemFileRead,
      .file_size = bistroMemFileSize,
  };
  fastObjMesh* obj = fast_obj_read_with_callbacks(fileName.c_str(), &callbacks, &app);
  SCOPE_EXIT {
    if (obj) {
      fast_obj_destroy(obj);
    }
  };
  if (!obj || !obj->face_count) {
    return;
  }
  for (const Material material : {Material_Eye, Material_Cornea, Material_Cloth}) {
    const char* name = material == Material_Eye ? "eye" : material == Material_Cornea ? "cornea" : "hat";
    if (out.numTriangles[material]) {
      continue;
    }
    out.firstTriangle[material] = (uint32_t)out.indices.size() / 3;
    for (uint32_t i = 0; i != obj->object_count; i++) {
      const fastObjGroup& object = obj->objects[i];
      const bool isMeniscus = material == Material_Cornea && object.name && !strcmp(object.name, "meniscus");
      if (!isMeniscus && (!object.name || strcmp(object.name, name))) {
        continue;
      }
      uint32_t first = object.index_offset;
      for (uint32_t face = 0; face != object.face_count; face++) {
        const uint32_t numFaceVertices = obj->face_vertices[object.face_offset + face];
        const uint32_t base = (uint32_t)out.vertices.size();
        for (uint32_t k = 0; k != numFaceVertices; k++) {
          const fastObjIndex index = obj->indices[first + k];
          out.vertices.push_back({
              .position = vec3(obj->positions[3 * index.p + 0], obj->positions[3 * index.p + 1], obj->positions[3 * index.p + 2]),
              .normal = vec3(obj->normals[3 * index.n + 0], obj->normals[3 * index.n + 1], obj->normals[3 * index.n + 2]),
              .uv = vec2(obj->texcoords[2 * index.t + 0], isMeniscus ? -1.0f : 1.0f - obj->texcoords[2 * index.t + 1]),
          });
        }
        for (uint32_t k = 2; k < numFaceVertices; k++) {
          out.indices.push_back(base);
          out.indices.push_back(base + k - 1);
          out.indices.push_back(base + k);
        }
        first += numFaceVertices;
      }
      if (material == Material_Cornea && !isMeniscus) {
        out.numCoatTriangles = (uint32_t)out.indices.size() / 3 - out.firstTriangle[material];
      }
    }
    out.numTriangles[material] = (uint32_t)out.indices.size() / 3 - out.firstTriangle[material];
  }
}

void loadHair(VulkanApp& app, const std::string& fileName, float radiusScale, SkinMesh& out) {
  const std::vector<uint8_t> data = app.loadFile(fileName.c_str());
  if (data.size() < 2 * sizeof(uint32_t)) {
    return;
  }
  uint32_t header[2] = {};
  memcpy(header, data.data(), sizeof(header));
  const uint32_t numStrands = header[0];
  const uint32_t numPoints = header[1];
  if (data.size() < sizeof(header) + sizeof(uint32_t) * size_t(numStrands) + sizeof(vec4) * size_t(numPoints)) {
    return;
  }
  const uint32_t* counts = (const uint32_t*)(data.data() + sizeof(header));
  const vec4* points = (const vec4*)(data.data() + sizeof(header) + sizeof(uint32_t) * size_t(numStrands));
  const size_t colorsOffset = sizeof(header) + sizeof(uint32_t) * size_t(numStrands) + sizeof(vec4) * size_t(numPoints);
  const bool hasAlbedo = data.size() >= colorsOffset + 2 * sizeof(vec4) + sizeof(uint32_t) * size_t(numPoints);
  const uint32_t* albedo = hasAlbedo ? (const uint32_t*)(data.data() + colorsOffset + 2 * sizeof(vec4)) : nullptr;
  const uint32_t numSides = 3;
  const float minRadius = 5e-6f;
  out.firstTriangle[Material_Hair] = (uint32_t)out.indices.size() / 3;
  out.vertices.reserve(out.vertices.size() + size_t(numPoints) * numSides);
  out.hairFirstVertex = (uint32_t)out.vertices.size();
  out.indices.reserve(out.indices.size() + size_t(numPoints) * numSides * 6);
  uint32_t first = 0;
  for (uint32_t strand = 0; strand != numStrands; strand++) {
    const uint32_t count = counts[strand];
    if (first + count > numPoints) {
      break;
    }
    out.hairStrands.push_back((uint32_t)out.vertices.size());
    uint32_t hash = strand * 747796405u + 2891336453u;
    hash = ((hash >> ((hash >> 28u) + 4u)) ^ hash) * 277803737u;
    const float shade = float((hash >> 22u) ^ hash) * (1.0f / 4294967296.0f);
    vec3 side = vec3(0.0f);
    for (uint32_t i = 0; i < count && count > 1; i++) {
      const vec3 p = vec3(points[first + i]);
      const vec3 prev = vec3(points[first + (i ? i - 1 : 0)]);
      const vec3 next = vec3(points[first + (i + 1 < count ? i + 1 : i)]);
      const vec3 d = next - prev;
      const vec3 tangent = glm::dot(d, d) > 0.0f ? glm::normalize(d) : vec3(0.0f, 1.0f, 0.0f);
      if (!i) {
        side = fabsf(tangent.y) < 0.9f ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
      }
      const vec3 projected = side - tangent * glm::dot(side, tangent);
      side = glm::dot(projected, projected) > 1e-12f ? glm::normalize(projected) : side;
      const vec3 other = glm::cross(tangent, side);
      const float radius = std::max(points[first + i].w * radiusScale, minRadius);
      const uint32_t base = (uint32_t)out.vertices.size();
      for (uint32_t k = 0; k != numSides; k++) {
        const float angle = 2.0f * glm::pi<float>() * float(k) / float(numSides);
        const vec3 normal = side * cosf(angle) + other * sinf(angle);
        out.vertices.push_back({
            .position = p + normal * radius,
            .normal = normal,
            .uv = vec2(albedo ? glm::uintBitsToFloat(albedo[first + i]) : shade, float(i) / float(count - 1)),
        });
      }
      if (!i) {
        continue;
      }
      out.hairSegments.push_back(base - numSides);
      for (uint32_t k = 0; k != numSides; k++) {
        const uint32_t a = base - numSides + k;
        const uint32_t b = base - numSides + (k + 1) % numSides;
        const uint32_t c = base + k;
        const uint32_t e = base + (k + 1) % numSides;
        for (const uint32_t index : {a, b, c, b, e, c}) {
          out.indices.push_back(index);
        }
      }
    }
    first += count;
  }
  out.hairStrands.push_back((uint32_t)out.vertices.size());
  out.numTriangles[Material_Hair] = (uint32_t)out.indices.size() / 3 - out.firstTriangle[Material_Hair];
  out.hairNumVertices = (uint32_t)out.vertices.size() - out.hairFirstVertex;
  if (first) {
    vec3 lo = vec3(1e30f);
    vec3 hi = vec3(-1e30f);
    for (uint32_t i = 0; i != first; i++) {
      lo = glm::min(lo, vec3(points[i]));
      hi = glm::max(hi, vec3(points[i]));
    }
    const vec3 extent = hi - lo;
    const float voxel = std::max(extent.x, std::max(extent.y, extent.z)) / 240.0f;
    if (voxel <= 0.0f) {
      return;
    }
    const vec3 windLo = lo - vec3(kMaxWindOffset);
    const vec3 windHi = hi + vec3(kMaxWindOffset);
    for (uint32_t k = 0; k != 3; k++) {
      out.hairGridDim[k] = (((uint32_t)ceilf((windHi[k] - windLo[k]) / voxel) + 8 + 15) / 16) * 16;
    }
    out.hairGridMin = windLo - vec3(4.0f * voxel);
    out.hairGridVoxel = voxel;
  }
  if (data.size() >= colorsOffset + 2 * sizeof(vec4)) {
    vec4 colors[2] = {};
    memcpy(colors, data.data() + colorsOffset, sizeof(colors));
    out.hairColors[0] = vec3(colors[0]);
    out.hairColors[1] = vec3(colors[1]);
    out.hasHairColors = true;
  }
  out.hasHairAlbedo = hasAlbedo;
}

lvk::Holder<lvk::TextureHandle> loadSkinTexture(VulkanApp& app, const std::string& fileName, lvk::Format format) {
  const std::vector<uint8_t> data = app.loadFile(fileName.c_str());
  int width = 0;
  int height = 0;
  int channels = 0;
  uint8_t* pixels = data.empty() ? nullptr : stbi_load_from_memory(data.data(), (int)data.size(), &width, &height, &channels, 4);
  SCOPE_EXIT {
    stbi_image_free(pixels);
  };
  if (!pixels) {
    return {};
  }
  return app.ctx_->createTexture({
      .type = lvk::TextureType_2D,
      .format = format,
      .dimensions = {(uint32_t)width, (uint32_t)height},
      .usage = lvk::TextureUsageBits_Sampled,
      .data = pixels,
      .debugName = fileName.c_str(),
  });
}

struct SkinLights {
  vec3 sunDirection = vec3(0.0f, 1.0f, 0.0f);
  vec3 sunIlluminance = vec3(0.0f);
  float sunCos = 1.0f;
  float sunRange = 1e4f;
  vec3 lampDirection = vec3(0.0f, 1.0f, 0.0f);
  vec3 lampIrradiance = vec3(0.0f);
  float lampCos = 1.0f;
  float lampRange = 0.0f;
};

struct SkinFrameInput {
  mat4 view = mat4(1.0f);
  mat4 proj = mat4(1.0f);
  mat4 previousViewProj = mat4(1.0f);
  vec2 jitter = vec2(0.0f);
  vec3 anchor = vec3(0.0f);
  lvk::BufferHandle joints;
  uint32_t frameIndex = 0;
  float scale = 1.0f;
  SkinLights lights;
  uint64_t sceneFrame = 0;
  uint64_t nlg = 0;
  lvk::BufferHandle nlgLighting;
  uint64_t worldVertices = 0;
  uint64_t worldIndices = 0;
  uint64_t worldMaterials = 0;
  uint64_t worldParams = 0;
  uint32_t worldTLAS = 0;
  uint32_t worldSampler = 0;
  bool isHistoryValid = false;
};

constexpr uint32_t kHeadJoint = 5;
constexpr float kHairGridMargin = 0.03f;
constexpr uint32_t kHairGridVoxels = 240;
constexpr float kAORadius = 0.5f;
constexpr uint32_t kAORays = 2;
constexpr uint32_t kSSSSamples = 32;
constexpr float kCorneaIOR = 1.376f;
constexpr float kMeanFreePath[3] = {3.67f, 1.37f, 0.68f};
constexpr float kSkinRoughness[2] = {0.45f, 0.3f};
constexpr float kSkinLobeMix = 0.15f;
constexpr float kSkinF0 = 0.028f;
constexpr float kDisplacementScale = 0.02f;
constexpr float kDisplacementMiddle = 0.5f;
constexpr int kSubdivisions = 3;
constexpr float kHeadRadius = 0.12f;
constexpr float kHairBlend = 0.1f;
constexpr float kHairDepthTolerance = 0.04f;
constexpr float kLampHysteresis = 1.3f;
constexpr uint32_t kNumTargets = 7;

constexpr uint32_t kHiddenModel = 2;

enum Inference {
  Inference_CooperativeMatrix = 0,
  Inference_Compute,
  Inference_DataGraph,
};
constexpr float kSolarHalfAngle = 0.51f * 3.14159265f / 180.0f / 2.0f;

inline SkinLights getSkinLights(const std::vector<Lamp>& lamps,
                                vec3 head,
                                vec3 sunDirection,
                                vec3 sunIlluminance,
                                const SkinLights& previous) {
  struct Candidate {
    vec3 direction;
    vec3 irradiance;
    float cosine;
    float range;
    float weight;
  };
  const vec3 sun = sunIlluminance.g > 0.0f ? sunIlluminance : vec3(0.0f);
  const vec3 kLuminance = vec3(0.2126f, 0.7152f, 0.0722f);
  Candidate best[2] = {
      {sunDirection, sun, cosf(kSolarHalfAngle), 1e4f, glm::dot(sun, kLuminance)},
      {vec3(0.0f, 1.0f, 0.0f), vec3(0.0f), 1.0f, 0.0f, 0.0f},
  };
  for (const Lamp& lamp : lamps) {
    const vec3 toLamp = lamp.position - head;
    const float d2 = std::max(glm::dot(toLamp, toLamp), lamp.radius * lamp.radius);
    if (d2 > lamp.range * lamp.range) {
      continue;
    }
    const float sin2 = std::min(lamp.radius * lamp.radius / d2, 1.0f);
    const float d = sqrtf(d2);
    const Candidate c = {
        .direction = toLamp / d,
        .irradiance = lamp.radiance * (glm::pi<float>() * sin2),
        .cosine = sqrtf(1.0f - sin2),
        .range = std::max(d - lamp.radius * 1.5f, 0.0f),
        .weight = glm::dot(lamp.radiance * (glm::pi<float>() * sin2), kLuminance) *
                  (glm::dot(toLamp / d, previous.sunDirection) > 0.9999f || glm::dot(toLamp / d, previous.lampDirection) > 0.9999f
                       ? kLampHysteresis
                       : 1.0f),
    };
    if (c.weight > best[0].weight) {
      best[1] = best[0];
      best[0] = c;
    } else if (c.weight > best[1].weight) {
      best[1] = c;
    }
  }
  return {
      .sunDirection = best[0].direction,
      .sunIlluminance = best[0].irradiance,
      .sunCos = std::min(best[0].cosine, cosf(kSolarHalfAngle)),
      .sunRange = best[0].range,
      .lampDirection = best[1].direction,
      .lampIrradiance = best[1].irradiance,
      .lampCos = best[1].cosine,
      .lampRange = best[1].range,
  };
}

struct SkinningPushConstants {
  uint64_t rest;
  uint64_t outVertices;
  uint64_t weights;
  uint64_t joints;
  vec4 anchor;
  uint32_t count;
};
static_assert(offsetof(SkinningPushConstants, count) == 48);

struct LightProbePushConstants {
  vec4 center;
  uint64_t frame;
  uint64_t nlg;
  uint64_t outSH;
  float scale;
};
static_assert(offsetof(LightProbePushConstants, scale) == 40);

struct HairTemporalPushConstants {
  uint32_t texColor;
  uint32_t texVisibility;
  uint32_t texMotion;
  uint32_t texFeatures1;
  uint32_t texHistory;
  uint32_t texOut;
  uint32_t samplerClamp;
  uint32_t width;
  uint32_t height;
  uint32_t isHistoryValid;
  float blend;
  float depthTolerance;
};
static_assert(offsetof(HairTemporalPushConstants, depthTolerance) == 44);

struct SkinOutputPushConstants {
  uint32_t texVisibility;
  uint32_t texColor;
  uint32_t texOut;
  uint32_t width;
  uint32_t height;
  float scale;
};
static_assert(offsetof(SkinOutputPushConstants, scale) == 20);

class SkinRenderer {
 public:
  bool init(lvk::IContext* ctx,
            VulkanApp& app,
            const std::vector<Vertex>& body,
            const vec4* pivots,
            const std::string& sourceGrid,
            const std::string& sourceGridProbes,
            Inference inference,
            bool hasRayTracingPipelines) {
    ctx_ = ctx;
    isRayTracing_ = hasRayTracingPipelines && ctx->supportsRayTracingPipeline();
    const std::string folder = app.folderContentRoot_ + "src/einar/";
    {
      const std::vector<uint8_t> data = app.loadFile((folder + "bump.png").c_str());
      int channels = 0;
      heightMap_.texels =
          data.empty() ? nullptr
                       : stbi_load_16_from_memory(data.data(), (int)data.size(), &heightMap_.width, &heightMap_.height, &channels, 1);
    }
    if (!loadSkinMesh(app, folder + "head.obj", kSubdivisions, heightMap_, vec2(kDisplacementScale, kDisplacementMiddle), mesh_)) {
      LLOGW("Skin: cannot load src/einar/head.obj\n");
      return false;
    }
    loadParts(app, folder + "eyes.obj", mesh_);
    loadParts(app, folder + "hat.obj", mesh_);
    loadHair(app, folder + "hair.bin", 1.0f, mesh_);
    LLOGL("Skin: skin %u, eyes %u, corneas %u, hair %u, hat %u triangles, %zu vertices\n",
          mesh_.numTriangles[Material_Skin],
          mesh_.numTriangles[Material_Eye],
          mesh_.numTriangles[Material_Cornea],
          mesh_.numTriangles[Material_Hair],
          mesh_.numTriangles[Material_Cloth],
          mesh_.vertices.size());
    texAlbedo_ = loadSkinTexture(app, folder + "albedo.png", lvk::Format_RGBA_SRGB8);
    texEye_ = loadSkinTexture(app, folder + "eyes.png", lvk::Format_RGBA_SRGB8);
    texCloth_ = loadSkinTexture(app, folder + "hat_albedo.png", lvk::Format_RGBA_SRGB8);
    texClothNormal_ = loadSkinTexture(app, folder + "hat_normal.png", lvk::Format_RGBA_UN8);
    if (heightMap_.texels) {
      texHeight_ = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_R_UN16,
          .dimensions = {(uint32_t)heightMap_.width, (uint32_t)heightMap_.height},
          .usage = lvk::TextureUsageBits_Sampled,
          .data = heightMap_.texels,
          .debugName = "Skin: height",
      });
    }
    if (!texAlbedo_.valid() || !texEye_.valid() || !texCloth_.valid() || !texClothNormal_.valid() || !texHeight_.valid()) {
      LLOGW("Skin: cannot load the textures of src/einar\n");
      return false;
    }
    if (!transferWeights(body)) {
      return false;
    }

    const vec3 restAnchor = vec3(pivots[kHeadJoint]);
    std::vector<SkinVertex> local = mesh_.vertices;
    for (SkinVertex& v : local) {
      v.position -= restAnchor;
    }
    const vec3 extent = mesh_.boundsMax - mesh_.boundsMin;
    rayOffset_ = 2e-6f * std::max(extent.x, std::max(extent.y, extent.z));

    const size_t numVertices = mesh_.vertices.size();
    bufRest_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(SkinVertex) * numVertices,
        .data = mesh_.vertices.data(),
        .debugName = "Skin: rest vertices",
    });
    bufWeights_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(glm::uvec4) * numVertices,
        .data = weights_.data(),
        .debugName = "Skin: joint weights",
    });
    for (uint32_t slot = 0; slot != 2; slot++) {
      bufVertices_[slot] = ctx->createBuffer({
          .usage = uint8_t(lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly),
          .storage = lvk::StorageType_Device,
          .size = sizeof(SkinVertex) * numVertices,
          .data = local.data(),
          .debugName = slot ? "Skin: vertices 1" : "Skin: vertices 0",
      });
    }
    bufIndices_ = ctx->createBuffer({
        .usage = uint8_t(lvk::BufferUsageBits_Index | lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly),
        .storage = lvk::StorageType_Device,
        .size = sizeof(uint32_t) * mesh_.indices.size(),
        .data = mesh_.indices.data(),
        .debugName = "Skin: indices",
    });
    const glm::mat3x4 identity(1.0f);
    for (uint32_t slot = 0; slot != 2; slot++) {
      lvk::AccelStructInstance instances[Material_Count] = {};
      uint32_t numInstances = 0;
      for (uint32_t material = 0; material != Material_Count; material++) {
        if (!mesh_.numTriangles[material] || material == Material_Hair) {
          continue;
        }
        blas_[slot][material] = ctx->createAccelerationStructure({
            .type = lvk::AccelStructType_BLAS,
            .geometryType = lvk::AccelStructGeomType_Triangles,
            .geometryFlags = uint8_t(lvk::AccelStructGeometryFlagBits_Opaque | lvk::AccelStructGeometryFlagBits_NoDuplicateAnyHit),
            .vertexFormat = lvk::VertexFormat_Float3,
            .vertexBuffer = bufVertices_[slot],
            .vertexStride = sizeof(SkinVertex),
            .numVertices = (uint32_t)numVertices,
            .indexFormat = lvk::IndexFormat_UI32,
            .indexBuffer = bufIndices_,
            .buildRange =
                {
                    .primitiveCount = mesh_.numTriangles[material],
                    .primitiveOffset = mesh_.firstTriangle[material] * 3 * (uint32_t)sizeof(uint32_t),
                },
            .buildFlags = uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace | lvk::AccelStructBuildFlagBits_AllowUpdate),
            .debugName = "Skin: BLAS",
        });
        instances[numInstances++] = lvk::AccelStructInstance{
            .transform = (const lvk::mat3x4&)identity,
            .instanceCustomIndex = material,
            .mask = 1u << material,
            .instanceShaderBindingTableRecordOffset = 0,
            .flags = (uint32_t)lvk::AccelStructInstanceFlagBits_TriangleFacingCullDisable,
            .accelerationStructureReference = ctx->gpuAddress(blas_[slot][material]),
        };
      }
      bufInstances_[slot] = ctx->createBuffer({
          .usage = lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
          .storage = lvk::StorageType_HostVisible,
          .size = sizeof(lvk::AccelStructInstance) * numInstances,
          .data = instances,
          .debugName = "Skin: TLAS instances",
      });
      tlas_[slot] = ctx->createAccelerationStructure({
          .type = lvk::AccelStructType_TLAS,
          .geometryType = lvk::AccelStructGeomType_Instances,
          .instancesBuffer = bufInstances_[slot],
          .buildRange = {.primitiveCount = numInstances},
          .buildFlags = uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace | lvk::AccelStructBuildFlagBits_AllowUpdate),
          .debugName = "Skin: TLAS",
      });
    }

    float hairRadius = 0.0f;
    for (uint32_t i = 0; i != mesh_.hairNumVertices; i++) {
      hairRadius = std::max(hairRadius, glm::length(mesh_.vertices[mesh_.hairFirstVertex + i].position - restAnchor));
    }
    hairRadius += kHairGridMargin;
    hairGridVoxel_ = 2.0f * hairRadius / float(kHairGridVoxels);
    hairGridDim_ = ((kHairGridVoxels + 8 + 15) / 16) * 16;
    hairGridMin_ = vec3(-0.5f * float(hairGridDim_) * hairGridVoxel_);
    numHairSegments_ = (uint32_t)mesh_.hairSegments.size();
    const uint32_t numHairVoxels = hairGridDim_ * hairGridDim_ * hairGridDim_;
    bufHairSegments_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(uint32_t) * numHairSegments_,
        .data = mesh_.hairSegments.data(),
        .debugName = "Skin: hair segments",
    });
    bufHairDensity_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(uint32_t) * numHairVoxels,
        .debugName = "Skin: hair density",
    });
    texHairGrid_ = ctx->createTexture({
        .type = lvk::TextureType_3D,
        .format = lvk::Format_R_F16,
        .dimensions = {hairGridDim_, hairGridDim_, hairGridDim_},
        .usage = uint8_t(lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage),
        .numMipLevels = 5,
        .debugName = "Skin: hair grid",
    });
    LLOGL("Skin: hair grid %u^3, voxel %.2f mm\n", hairGridDim_, hairGridVoxel_ * 1000.0f);

    bufFrame_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(GPUFrame),
        .debugName = "Skin: frame",
    });
    samplerLinear_ = ctx->createSampler({.debugName = "Skin: linear"});
    samplerClamp_ = ctx->createSampler({
        .wrapU = lvk::SamplerWrap_Clamp,
        .wrapV = lvk::SamplerWrap_Clamp,
        .wrapW = lvk::SamplerWrap_Clamp,
        .debugName = "Skin: clamp",
    });
    samplerHairGrid_ = ctx->createSampler({
        .mipMap = lvk::SamplerMip_Linear,
        .wrapU = lvk::SamplerWrap_Clamp,
        .wrapV = lvk::SamplerWrap_Clamp,
        .wrapW = lvk::SamplerWrap_Clamp,
        .debugName = "Skin: hair grid",
    });
    initNetworks(app, inference);
    return createPipelines(sourceGrid, sourceGridProbes);
  }

  SkinLights pickLights(const std::vector<Lamp>& lamps, vec3 head, vec3 sunDirection, vec3 sunIlluminance) {
    lights_ = getSkinLights(lamps, head, sunDirection, sunIlluminance, lights_);
    return lights_;
  }

  bool isDenoised() const {
    return isDenoised_;
  }
  const char* getInferenceName() const {
    return !isDenoised_ ? "off" : hasSkinGraph_ ? "int8 data graph" : hasSkinCoop_ ? "f16 cooperative matrices" : "compute shaders";
  }

  bool createTargets(uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    texVisibility_ = ctx_->createTexture({
        .format = lvk::Format_RG_UI32,
        .dimensions = {width, height},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
        .debugName = "Skin: visibility",
    });
    const char* names[kNumTargets] = {
        "Skin: scatter", "Skin: surface", "Skin: albedo", "Skin: features 0", "Skin: features 1", "Skin: random walks", "Skin: strands"};
    for (uint32_t i = 0; i != kNumTargets; i++) {
      targets_[i] = ctx_->createTexture({
          .format = lvk::Format_RGBA_F16,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Storage,
          .debugName = names[i],
      });
    }
    texColor_ = ctx_->createTexture({
        .format = lvk::Format_RGBA_F16,
        .dimensions = {width, height},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
        .debugName = "Skin: color",
    });
    texDiffuse_ = ctx_->createTexture({
        .format = lvk::Format_RGBA_F16,
        .dimensions = {width, height},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
        .debugName = "Skin: diffuse",
    });
    texComposed_ = ctx_->createTexture({
        .format = lvk::Format_RGBA_F16,
        .dimensions = {width, height},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
        .debugName = "Skin: denoised color",
    });
    texComposedDiffuse_ = ctx_->createTexture({
        .format = lvk::Format_RGBA_F16,
        .dimensions = {width, height},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
        .debugName = "Skin: denoised diffuse",
    });
    for (lvk::Holder<lvk::TextureHandle>& texture : texHairHistory_) {
      texture = ctx_->createTexture({
          .format = lvk::Format_RGBA_F16,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
          .debugName = "Skin: hair history",
      });
    }
    if (isDenoised_) {
      const lvk::Dimensions dim = {width, height, 1};
      if (hasSkinGraph_) {
        createGraphNet(skinGraph_, dim, "Skin denoiser");
      } else if (hasSkinCoop_) {
        createCoopBuffers(skinCoop_, dim);
      } else {
        createConvNetBuffers(skinNet_, dim);
      }
      const uint32_t netWidth = getNetWidth();
      const uint32_t netHeight = getNetHeight();
      for (uint32_t i = 0; i != 2; i++) {
        bufWalkHistory_[i] = ctx_->createBuffer({
            .usage = lvk::BufferUsageBits_Storage,
            .storage = lvk::StorageType_Device,
            .size = size_t(netWidth) * netHeight * 32,
            .debugName = "Skin: walk history",
        });
        bufSkinMask_[i] = hasSkinGraph_ ? lvk::Holder<lvk::BufferHandle>{}
                                        : ctx_->createBuffer({
                                              .usage = lvk::BufferUsageBits_Storage,
                                              .storage = lvk::StorageType_Device,
                                              .size = size_t(netWidth / kSkinMaskCell) * (netHeight / kSkinMaskCell) * sizeof(uint32_t),
                                              .debugName = "Skin: mask",
                                          });
      }
    }
    return texVisibility_.valid() && texColor_.valid() && texDiffuse_.valid() && texComposed_.valid() && texComposedDiffuse_.valid();
  }

  void prepare(lvk::ICommandBuffer& buffer, const SkinFrameInput& in, lvk::TextureHandle texDepth) {
    slot_ ^= 1u;
    frameIndex_ = in.frameIndex;
    isWalkHistoryValid_ = isWalkHistoryValid_ && in.isHistoryValid;
    isHairHistoryValid_ = isHairHistoryValid_ && in.isHistoryValid;
    const uint32_t slot = slot_;
    const bool isFirst = !hasPrevious_;
    hasPrevious_ = true;
    const vec3 previousAnchor = isFirst ? in.anchor : previousAnchor_;
    previousAnchor_ = in.anchor;
    const mat4 toWorld = glm::translate(mat4(1.0f), in.anchor);
    const mat4 viewProj = in.proj * in.view * toWorld;
    const mat4 invView = glm::inverse(in.view);
    const float tanHalfFov = 1.0f / in.proj[1][1];
    const float aspect = in.proj[1][1] / in.proj[0][0];
    const float solidAngle = 2.0f * float(M_PI) * (1.0f - in.lights.sunCos);
    const mat4 previousViewProj = in.previousViewProj * toWorld;
    const GPUFrame frame = {
        .cameraPos = vec4(vec3(invView[3]) - in.anchor, 1.0f),
        .cameraRight = invView[0] * (tanHalfFov * aspect),
        .cameraUp = invView[1] * tanHalfFov,
        .cameraForward = -invView[2],
        .lightDir = vec4(in.lights.sunDirection, in.lights.sunCos),
        .lightRadiance = vec4(in.lights.sunIlluminance * (in.scale / solidAngle), solidAngle),
        .meanFreePath = vec4(kMeanFreePath[0] * 0.001f, kMeanFreePath[1] * 0.001f, kMeanFreePath[2] * 0.001f, 0.0f),
        .specular = vec4(kSkinRoughness[0], kSkinRoughness[1], kSkinLobeMix, kSkinF0),
        .environment = vec4(1.0f, 1.0f, 0.0f, 1.0f),
        .bump = vec4(kDisplacementScale, 1.0f / float(std::max(heightMap_.width, 1)), 1.0f / float(std::max(heightMap_.height, 1)), 0.0f),
        .hairColors = {vec4(mesh_.hairColors[0], 0.0f), vec4(mesh_.hairColors[1], 0.0f)},
        .cornea = vec4(kCorneaIOR, mesh_.numCoatTriangles ? 1.0f : 0.0f, 0.0f, 0.0f),
        .skinTint = vec4(1.0f),
        .viewProj = viewProj,
        .invViewProj = glm::inverse(viewProj),
        .prevViewProj = previousViewProj,
        .reproject = mat4(glm::dmat4(previousViewProj) * glm::inverse(glm::dmat4(viewProj))),
        .jitter = vec4(2.0f * in.jitter.x / float(width_), 2.0f * in.jitter.y / float(height_), 0.0f, 0.0f),
        .realtime = vec4(float(kSSSSamples), 0.5f * float(height_) / tanHalfFov, 1.0f, float(kAORays)),
        .sunDir = vec4(in.lights.lampDirection, in.lights.lampCos),
        .sunIrradiance = vec4(in.lights.lampIrradiance * in.scale, kAORadius),
        .hairGridMin = vec4(hairGridMin_, hairGridVoxel_),
        .hairGridSize = vec4(vec3(float(hairGridDim_) * hairGridVoxel_), 0.25f * glm::pi<float>() / hairGridVoxel_),
        .vertices = ctx_->gpuAddress(bufVertices_[slot]),
        .indices = ctx_->gpuAddress(bufIndices_),
        .resolution = vec2(width_, height_),
        .environmentWidth = 1,
        .environmentHeight = 1,
        .tlas = tlas_[slot].index(),
        .texAlbedo = texAlbedo_.index(),
        .texHeight = texHeight_.index(),
        .samplerLinear = samplerLinear_.index(),
        .samplerEnvironment = samplerLinear_.index(),
        .samplesPerFrame = 1,
        .frameSeed = in.frameIndex,
        .maxWalkSteps = 512,
        .maxBounces = 8,
        .mode = 0,
        .flags = Flag_Specular | Flag_Bump | Flag_AlbedoMap | (mesh_.hasHairAlbedo ? Flag_HairAlbedo : 0u),
        .rayOffset = rayOffset_,
        .texEye = texEye_.index(),
        .texCloth = texCloth_.index(),
        .texClothNormal = texClothNormal_.index(),
        .firstTriangle =
            {mesh_.firstTriangle[0], mesh_.firstTriangle[1], mesh_.firstTriangle[2], mesh_.firstTriangle[3], mesh_.firstTriangle[4]},
        .numFilteredMips = 1,
        .texScatter = targets_[0].index(),
        .texSurface = targets_[1].index(),
        .texGAlbedo = targets_[2].index(),
        .texDepth = texDepth.index(),
        .samplerClamp = samplerClamp_.index(),
        .realtimeFlags = RealtimeFlag_Transmission | RealtimeFlag_HairVoxels |
                         (isDenoised_ ? uint32_t(RealtimeFlag_Denoise | RealtimeFlag_ExitRay | RealtimeFlag_ExitBounce | (1u << 8)) : 0u),
        .texStrands = targets_[6].index(),
        .texHairGrid = texHairGrid_.index(),
        .samplerHairGrid = samplerHairGrid_.index(),
        .texFeatures1 = targets_[4].index(),
        .texWalk = targets_[5].index(),
        .texFeatures0 = targets_[3].index(),
        .anchor = vec4(in.anchor, in.lights.lampRange),
        .rasterPreviousViewProj = in.previousViewProj * glm::translate(mat4(1.0f), previousAnchor),
        .worldVertices = in.worldVertices,
        .worldIndices = in.worldIndices,
        .worldMaterials = in.worldMaterials,
        .worldParams = in.worldParams,
        .previousVertices = ctx_->gpuAddress(bufVertices_[isFirst ? slot : slot ^ 1u]),
        .worldTLAS = in.worldTLAS,
        .worldSampler = in.worldSampler,
        .lightRange = in.lights.sunRange,
    };
    buffer.cmdUpdateBuffer(bufFrame_, 0, sizeof(frame), &frame);

    for (uint32_t pass = 0; pass != (isFirst ? 2u : 1u); pass++) {
      const uint32_t target = pass ? slot ^ 1u : slot;
      const SkinningPushConstants pcSkinning = {
          .rest = ctx_->gpuAddress(bufRest_),
          .outVertices = ctx_->gpuAddress(bufVertices_[target]),
          .weights = ctx_->gpuAddress(bufWeights_),
          .joints = ctx_->gpuAddress(in.joints),
          .anchor = vec4(in.anchor, 0.0f),
          .count = (uint32_t)mesh_.vertices.size(),
      };
      lvk::BufferHandle skinningBuffers[] = {bufRest_, bufVertices_[target], bufWeights_, in.joints};
      buffer.cmdBindComputePipeline(pipelineSkinning_);
      buffer.cmdPushConstants(pcSkinning);
      buffer.cmdDispatch({(pcSkinning.count + 63) / 64, 1, 1}, {.buffers = {skinningBuffers, 4}});
    }

    lvk::AccelStructHandle blas[Material_Count] = {};
    uint32_t numBLAS = 0;
    for (uint32_t material = 0; material != Material_Count; material++) {
      if (blas_[slot][material].valid()) {
        blas[numBLAS++] = blas_[slot][material];
      }
    }
    buffer.cmdUpdateBLAS({blas, numBLAS});
    buffer.cmdUpdateTLAS(tlas_[slot], bufInstances_[slot]);

    const uint32_t numHairVoxels = hairGridDim_ * hairGridDim_ * hairGridDim_;
    lvk::BufferHandle splatBuffers[] = {bufHairDensity_, bufVertices_[slot], bufHairSegments_};
    buffer.cmdFillBuffer(bufHairDensity_, 0, sizeof(uint32_t) * numHairVoxels, 0);
    buffer.cmdBindComputePipeline(pipelineHairVoxelize_);
    buffer.cmdPushConstants(HairVoxelizePushConstants{
        .gridMin = vec4(hairGridMin_, hairGridVoxel_),
        .vertices = ctx_->gpuAddress(bufVertices_[slot]),
        .segments = ctx_->gpuAddress(bufHairSegments_),
        .density = ctx_->gpuAddress(bufHairDensity_),
        .dimX = hairGridDim_,
        .dimY = hairGridDim_,
        .dimZ = hairGridDim_,
        .count = numHairSegments_,
    });
    buffer.cmdDispatch({(numHairSegments_ + 63) / 64, 1, 1}, {.buffers = {splatBuffers, 3}});
    lvk::TextureHandle gridImages[] = {texHairGrid_};
    lvk::BufferHandle gridBuffers[] = {bufHairDensity_};
    buffer.cmdBindComputePipeline(pipelineHairGrid_);
    buffer.cmdPushConstants(HairGridPushConstants{
        .density = ctx_->gpuAddress(bufHairDensity_),
        .dimX = hairGridDim_,
        .dimY = hairGridDim_,
        .dimZ = hairGridDim_,
        .image = texHairGrid_.index(),
    });
    buffer.cmdDispatch({hairGridDim_ / 4, hairGridDim_ / 4, hairGridDim_ / 4},
                       {.storageImages = {gridImages, 1}, .buffers = {gridBuffers, 1}});
    buffer.cmdGenerateMipmap(texHairGrid_);
  }

  void updateProbeLighting(lvk::ICommandBuffer& buffer, const SkinFrameInput& in) {
    const LightProbePushConstants pcSH = {
        .center = vec4(in.anchor, kHeadRadius),
        .frame = in.sceneFrame,
        .nlg = in.nlg,
        .outSH = ctx_->gpuAddress(bufFrame_, offsetof(GPUFrame, sh)),
        .scale = in.scale,
    };
    lvk::BufferHandle shBuffers[] = {bufFrame_, in.nlgLighting};
    buffer.cmdBindComputePipeline(pipelineLightingSH_);
    buffer.cmdPushConstants(pcSH);
    buffer.cmdDispatch({1, 1, 1}, {.buffers = {shBuffers, in.nlgLighting.valid() ? 2u : 1u}});
  }

  void rasterize(lvk::ICommandBuffer& buffer, const GBuffer& gbuffer) {
    lvk::BufferHandle rasterBuffers[] = {bufFrame_, bufVertices_[0], bufVertices_[1], bufIndices_};
    buffer.cmdBeginRendering(
        lvk::RenderPass{
            .color = {{.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Clear,
                       .storeOp = lvk::StoreOp_Store,
                       .clearColor = {.uint32 = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}}},
            .depth = {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
        },
        lvk::Framebuffer{
            .color = {{.texture = gbuffer.diffuse},
                      {.texture = gbuffer.normal},
                      {.texture = gbuffer.emission},
                      {.texture = gbuffer.specular},
                      {.texture = gbuffer.motion},
                      {.texture = texVisibility_}},
            .depthStencil = {.texture = gbuffer.depth},
        },
        {.buffers = {rasterBuffers, 4}});
    buffer.cmdBindViewport({.width = float(width_), .height = float(height_)});
    buffer.cmdBindScissorRect({.width = width_, .height = height_});
    buffer.cmdBindRenderPipeline(pipelineRaster_);
    buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
    buffer.cmdBindIndexBuffer(bufIndices_, lvk::IndexFormat_UI32);
    for (const Material material : {Material_Skin, Material_Eye, Material_Hair, Material_Cloth}) {
      if (mesh_.numTriangles[material]) {
        buffer.cmdPushConstants(SurfacePushConstants{.frame = ctx_->gpuAddress(bufFrame_), .material = (uint32_t)material});
        buffer.cmdDrawIndexed(mesh_.numTriangles[material] * 3, 1, mesh_.firstTriangle[material] * 3);
      }
    }
    buffer.cmdEndRendering();
  }

  void shade(lvk::ICommandBuffer& buffer, const GBuffer& gbuffer, lvk::TextureHandle texOut, float scale) {
    lvk::TextureHandle surfaceTextures[] = {texAlbedo_, texHeight_, texEye_, texCloth_, texClothNormal_, texHairGrid_};
    lvk::TextureHandle shadingTextures[] = {texVisibility_, texAlbedo_, texHeight_, texEye_, texCloth_, texClothNormal_, texHairGrid_};
    lvk::TextureHandle outputs[kNumTargets] = {};
    for (uint32_t i = 0; i != kNumTargets; i++) {
      outputs[i] = targets_[i];
    }
    lvk::BufferHandle shadingBuffers[] = {bufFrame_, bufVertices_[slot_], bufIndices_};
    const ShadingPushConstants pcShading = {
        .frame = ctx_->gpuAddress(bufFrame_),
        .texVisibility = texVisibility_.index(),
        .texScatter = outputs[0].index(),
        .texSurface = outputs[1].index(),
        .texAlbedo = outputs[2].index(),
        .texFeatures0 = outputs[3].index(),
        .texFeatures1 = outputs[4].index(),
        .texWalk = outputs[5].index(),
        .texStrands = outputs[6].index(),
    };
    const lvk::Dependencies shadingDeps = {
        .sampledImages = {shadingTextures, 7}, .storageImages = {outputs, kNumTargets}, .buffers = {shadingBuffers, 3}};
    if (isRayTracing_) {
      buffer.cmdBindRayTracingPipeline(pipelineShadingRayTracing_);
      buffer.cmdPushConstants(pcShading);
      buffer.cmdTraceRays(width_, height_, 1, shadingDeps);
    } else {
      buffer.cmdBindComputePipeline(pipelineShading_);
      buffer.cmdPushConstants(pcShading);
      buffer.cmdDispatch({(width_ + 7) / 8, (height_ + 7) / 8, 1}, shadingDeps);
    }

    buffer.cmdTransitionToShaderReadOnly({outputs, kNumTargets}, lvk::Stage_Frag);
    buffer.cmdBeginRendering(
        lvk::RenderPass{
            .color = {{.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
                      {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}},
            .depth = {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store},
        },
        lvk::Framebuffer{
            .color = {{.texture = outputs[0]},
                      {.texture = outputs[1]},
                      {.texture = outputs[2]},
                      {.texture = outputs[3]},
                      {.texture = outputs[4]},
                      {.texture = outputs[5]},
                      {.texture = outputs[6]}},
            .depthStencil = {.texture = gbuffer.depth},
        },
        {.sampledImages = {surfaceTextures, 6}, .buffers = {shadingBuffers, 3}});
    buffer.cmdBindViewport({.width = float(width_), .height = float(height_)});
    buffer.cmdBindScissorRect({.width = width_, .height = height_});
    buffer.cmdBindIndexBuffer(bufIndices_, lvk::IndexFormat_UI32);
    buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = false});
    const uint32_t numMeniscusTriangles = mesh_.numTriangles[Material_Cornea] - mesh_.numCoatTriangles;
    if (mesh_.numCoatTriangles) {
      buffer.cmdBindRenderPipeline(pipelineCoat_);
      buffer.cmdPushConstants(
          SurfacePushConstants{.frame = ctx_->gpuAddress(bufFrame_), .material = (uint32_t)Material_Cornea, .firstPrimitive = 0x80000000u});
      buffer.cmdDrawIndexed(mesh_.numCoatTriangles * 3, 1, mesh_.firstTriangle[Material_Cornea] * 3);
    }
    if (numMeniscusTriangles) {
      buffer.cmdBindRenderPipeline(pipelineMeniscus_);
      buffer.cmdPushConstants(SurfacePushConstants{
          .frame = ctx_->gpuAddress(bufFrame_), .material = (uint32_t)Material_Cornea, .firstPrimitive = mesh_.numCoatTriangles});
      buffer.cmdDrawIndexed(numMeniscusTriangles * 3, 1, (mesh_.firstTriangle[Material_Cornea] + mesh_.numCoatTriangles) * 3);
    }
    buffer.cmdEndRendering();

    lvk::TextureHandle resolveTextures[] = {
        outputs[0], outputs[1], outputs[2], gbuffer.depth, outputs[6], outputs[4], outputs[5], texHairGrid_};
    lvk::BufferHandle frameBuffers[] = {bufFrame_};
    buffer.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store},
                                                       {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                             lvk::Framebuffer{.color = {{.texture = texColor_}, {.texture = texDiffuse_}}},
                             {.sampledImages = {resolveTextures, 8}, .buffers = {frameBuffers, 1}});
    buffer.cmdBindViewport({.width = float(width_), .height = float(height_)});
    buffer.cmdBindScissorRect({.width = width_, .height = height_});
    buffer.cmdBindRenderPipeline(pipelineResolve_);
    buffer.cmdPushConstants(TracePushConstants{.clipRotation = vec2(1.0f, 0.0f), .frame = ctx_->gpuAddress(bufFrame_)});
    buffer.cmdDraw(3);
    buffer.cmdEndRendering();
    if (isDenoised_) {
      denoise(buffer, gbuffer.motion);
    }

    const lvk::TextureHandle texSource = isDenoised_ ? lvk::TextureHandle(texComposed_) : lvk::TextureHandle(texColor_);
    const lvk::TextureHandle texHistoryIn = texHairHistory_[(frameIndex_ + 1) % 2];
    const lvk::TextureHandle texHistoryOut = texHairHistory_[frameIndex_ % 2];
    const HairTemporalPushConstants pcHair = {
        .texColor = texSource.index(),
        .texVisibility = texVisibility_.index(),
        .texMotion = gbuffer.motion.index(),
        .texFeatures1 = targets_[4].index(),
        .texHistory = texHistoryIn.index(),
        .texOut = texHistoryOut.index(),
        .samplerClamp = samplerClamp_.index(),
        .width = width_,
        .height = height_,
        .isHistoryValid = isHairHistoryValid_ ? 1u : 0u,
        .blend = kHairBlend,
        .depthTolerance = kHairDepthTolerance,
    };
    isHairHistoryValid_ = true;
    lvk::TextureHandle hairSources[] = {texSource, texVisibility_, gbuffer.motion, targets_[4], texHistoryIn};
    lvk::TextureHandle hairTargets[] = {texHistoryOut};
    buffer.cmdBindComputePipeline(pipelineHairTemporal_);
    buffer.cmdPushConstants(pcHair);
    buffer.cmdDispatch({(width_ + 7) / 8, (height_ + 7) / 8, 1}, {.sampledImages = {hairSources, 5}, .storageImages = {hairTargets, 1}});

    const SkinOutputPushConstants pcOutput = {
        .texVisibility = texVisibility_.index(),
        .texColor = texHistoryOut.index(),
        .texOut = texOut.index(),
        .width = width_,
        .height = height_,
        .scale = scale,
    };
    lvk::TextureHandle outputSources[] = {texVisibility_, texHistoryOut};
    lvk::TextureHandle outputTargets[] = {texOut};
    buffer.cmdBindComputePipeline(pipelineOutput_);
    buffer.cmdPushConstants(pcOutput);
    buffer.cmdDispatch({(width_ + 7) / 8, (height_ + 7) / 8, 1},
                       {.sampledImages = {outputSources, 2}, .storageImages = {outputTargets, 1}});
  }

 private:
  uint32_t getNetWidth() const {
    return hasSkinGraph_ ? skinGraph_.width : hasSkinCoop_ ? skinCoop_.width : skinNet_.width;
  }
  uint32_t getNetHeight() const {
    return hasSkinGraph_ ? skinGraph_.height : hasSkinCoop_ ? skinCoop_.height : skinNet_.height;
  }
  lvk::BufferHandle getNetInputs() const {
    return hasSkinGraph_  ? lvk::BufferHandle(skinGraph_.bufInput)
           : hasSkinCoop_ ? lvk::BufferHandle(skinCoop_.buffers[0])
                          : lvk::BufferHandle(skinNet_.buffers[DenoiseBuffer_Inputs]);
  }
  lvk::BufferHandle getNetPrediction() const {
    return hasSkinGraph_  ? lvk::BufferHandle(skinGraph_.bufOutput)
           : hasSkinCoop_ ? lvk::BufferHandle(skinCoop_.buffers[skinCoop_.layers.back().bufferOut])
                          : lvk::BufferHandle(skinNet_.buffers[DenoiseBuffer_Prediction]);
  }

  void initNetworks(VulkanApp& app, Inference inference) {
    skinNet_ = loadConvNet(app, "skin_denoise.bin", 0x4E444B53u, 3, true);
    const bool hasDenoiser = !skinNet_.layers.empty();
    coopTile_ = hasDenoiser ? lvk::getCooperativeMatrixShape(*ctx_, lvk::Format_R_F16, lvk::Format_R_F16, lvk::Format_R_F32)
                            : lvk::CooperativeMatrixShape{};
    coopChannels_ = std::max(coopTile_.k, coopTile_.n);
    hasCoopTile_ = coopTile_.m && coopChannels_ % coopTile_.k == 0 && coopChannels_ % coopTile_.n == 0;
    const bool hasDataGraph = ctx_->supportsTensorsARM() && ctx_->supportsDataGraphARM();
    const Inference chosen = inference == Inference_DataGraph && hasDataGraph  ? Inference_DataGraph
                             : inference == Inference_Compute || !hasCoopTile_ ? Inference_Compute
                                                                               : Inference_CooperativeMatrix;
    if (chosen == Inference_DataGraph && skinNet_.numInputs == 20) {
      skinGraph_ = loadGraphNet(app, "skin_denoise_q8.bin", 0x384E4B53u, 24, 3);
    }
    if (chosen != Inference_Compute) {
      skinCoop_ = buildCoopNet(skinNet_, "Skin denoiser");
    }
    hasSkinGraph_ = chosen == Inference_DataGraph && !skinGraph_.convs.empty();
    hasSkinCoop_ = chosen != Inference_Compute && !hasSkinGraph_ && !skinCoop_.layers.empty();
    isDenoised_ = hasDenoiser;
    if (!isDenoised_) {
      return;
    }
    for (uint32_t i = 0; i != 2; i++) {
      const std::string code = "#define PASS " + std::to_string(i) + "\n" + kCodeDenoiseMaskCS;
      smDenoiseMask_[i] = ctx_->createShaderModule({code.c_str(), lvk::Stage_Comp, "Skin: denoiser mask (comp)"});
      pipelineDenoiseMask_[i] = ctx_->createComputePipeline({.smComp = smDenoiseMask_[i]});
    }
    const std::string skinDefines =
        (hasSkinGraph_  ? graphDefines(skinGraph_)
         : hasSkinCoop_ ? "#define GRAPH 0\n#define HWC " + std::to_string(skinCoop_.bufferDescs[0].channels) + "\n#define PREDICTION " +
                              std::to_string(skinCoop_.bufferDescs[skinCoop_.layers.back().bufferOut].channels) + "\n"
                        : std::string("#define GRAPH 0\n#define HWC 0\n")) +
        "#define INPUTS " + std::to_string(std::max(skinNet_.numInputs, 16u)) + "\n";
    const std::string codeGather = skinDefines + kCodeDenoiseGatherCS;
    const std::string codeCompose = skinDefines + kCodeDenoiseComposeFS;
    smDenoiseGather_ = ctx_->createShaderModule({codeGather.c_str(), lvk::Stage_Comp, "Skin: denoiser gather (comp)"});
    smDenoiseCompose_ = ctx_->createShaderModule({codeCompose.c_str(), lvk::Stage_Frag, "Skin: denoiser compose (frag)"});
    pipelineDenoiseGather_ = ctx_->createComputePipeline({.smComp = smDenoiseGather_});
    LLOGL("Skin: denoiser on %s\n", getInferenceName());
  }

  void denoise(lvk::ICommandBuffer& buffer, lvk::TextureHandle texMotion) {
    const uint32_t netWidth = getNetWidth();
    const uint32_t netHeight = getNetHeight();
    const lvk::BufferHandle bufInputs = getNetInputs();
    const lvk::BufferHandle bufPrediction = getNetPrediction();
    const lvk::BufferHandle historyIn = bufWalkHistory_[(frameIndex_ + 1) % 2];
    const lvk::BufferHandle historyOut = bufWalkHistory_[frameIndex_ % 2];
    lvk::TextureHandle gatherTextures[] = {targets_[5], texDiffuse_, targets_[2], targets_[3], targets_[4], texMotion};
    lvk::BufferHandle gatherBuffers[] = {bufInputs, historyIn, historyOut};
    buffer.cmdBindComputePipeline(pipelineDenoiseGather_);
    buffer.cmdPushConstants(DenoiseGatherPushConstants{
        .inputs = ctx_->gpuAddress(bufInputs),
        .texWalk = targets_[5].index(),
        .texDiffuse = texDiffuse_.index(),
        .texAlbedo = targets_[2].index(),
        .texFeatures0 = targets_[3].index(),
        .texFeatures1 = targets_[4].index(),
        .width = (int32_t)width_,
        .height = (int32_t)height_,
        .widthHalf = (int32_t)netWidth,
        .heightHalf = (int32_t)netHeight,
        .walkOffset = (frameIndex_ & 3u) | (isWalkHistoryValid_ ? 0u : 4u),
        .historyIn = ctx_->gpuAddress(historyIn),
        .historyOut = ctx_->gpuAddress(historyOut),
        .texMotion = texMotion.index(),
    });
    isWalkHistoryValid_ = true;
    buffer.cmdDispatch({(netWidth + 7) / 8, (netHeight + 7) / 8, 1}, {.sampledImages = {gatherTextures, 6}, .buffers = {gatherBuffers, 3}});
    const bool isMasked = !hasSkinGraph_;
    if (isMasked) {
      const uint32_t maskWidth = netWidth / kSkinMaskCell;
      const uint32_t maskHeight = netHeight / kSkinMaskCell;
      lvk::BufferHandle maskBuffers[] = {historyOut, bufSkinMask_[0], bufSkinMask_[1]};
      for (uint32_t i = 0; i != 2; i++) {
        buffer.cmdBindComputePipeline(pipelineDenoiseMask_[i]);
        buffer.cmdPushConstants(DenoiseMaskPushConstants{
            .history = ctx_->gpuAddress(historyOut),
            .cells = ctx_->gpuAddress(bufSkinMask_[0]),
            .mask = ctx_->gpuAddress(bufSkinMask_[1]),
            .width = (int32_t)netWidth,
            .height = (int32_t)netHeight,
            .maskWidth = (int32_t)maskWidth,
            .maskHeight = (int32_t)maskHeight,
            .radius = (int32_t)skinNet_.maskRadius,
        });
        buffer.cmdDispatch({(maskWidth + 7) / 8, (maskHeight + 7) / 8, 1}, {.buffers = {maskBuffers, 3}});
      }
    }
    if (hasSkinGraph_) {
      const lvk::TensorHandle graphInputs[] = {skinGraph_.tensorInput};
      const lvk::TensorHandle graphOutputs[] = {skinGraph_.tensorOutput};
      buffer.cmdDispatchDataGraph(skinGraph_.pipeline, graphInputs, graphOutputs);
    } else if (hasSkinCoop_) {
      dispatchCoopNet(buffer, skinCoop_, bufSkinMask_[1]);
    } else {
      dispatchConvNet(buffer, skinNet_, bufSkinMask_[1]);
    }
    lvk::TextureHandle composeTextures[] = {texColor_, texDiffuse_, targets_[2], targets_[4]};
    lvk::BufferHandle composeBuffers[] = {bufPrediction, bufInputs, historyOut};
    buffer.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store},
                                                       {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                             lvk::Framebuffer{.color = {{.texture = texComposed_}, {.texture = texComposedDiffuse_}}},
                             {.sampledImages = {composeTextures, 4}, .buffers = {composeBuffers, 3}});
    buffer.cmdBindViewport({.width = float(width_), .height = float(height_)});
    buffer.cmdBindScissorRect({.width = width_, .height = height_});
    buffer.cmdBindRenderPipeline(pipelineDenoiseCompose_);
    buffer.cmdPushConstants(DenoiseComposePushConstants{
        .clipRotation = vec2(1.0f, 0.0f),
        .prediction = ctx_->gpuAddress(bufPrediction),
        .inputs = ctx_->gpuAddress(bufInputs),
        .texColor = texColor_.index(),
        .texDiffuse = texDiffuse_.index(),
        .texAlbedo = targets_[2].index(),
        .texFeatures1 = targets_[4].index(),
        .widthHalf = (int32_t)netWidth,
        .heightHalf = (int32_t)netHeight,
        .aux = ctx_->gpuAddress(historyOut),
    });
    buffer.cmdDraw(3);
    buffer.cmdEndRendering();
  }

  ConvNet loadConvNet(VulkanApp& app, const char* fileName, uint32_t magic, uint32_t numOutputs, bool hasResidual) {
    ConvNet net;
    const std::vector<uint8_t> data = app.loadFile((app.folderContentRoot_ + "src/neural/skin/" + fileName).c_str());
    uint32_t header[5] = {};
    if (data.size() >= sizeof(header)) {
      memcpy(header, data.data(), sizeof(header));
    }
    const bool isValidHeader = header[0] == magic && header[3] >= 1 && header[3] <= 6 && header[4] == 2;
    if (isValidHeader) {
      net.numInputs = header[1];
      net.numLevels = header[3];
      uint32_t widths[6] = {};
      for (uint32_t i = 0; i != net.numLevels; i++) {
        widths[i] = header[2] * (i + 2) / 2;
      }
      uint32_t offset = 0;
      const auto addLayer = [&net, &offset](DenoiseLayer layer) {
        layer.weightOffset = offset;
        layer.rawWeightOffset = offset;
        offset += layer.numOutputs * (layer.numInputsA + layer.numInputsB) * layer.kernel * layer.kernel;
        layer.biasOffset = offset;
        layer.rawBiasOffset = offset;
        offset += layer.numOutputs;
        net.layers.push_back(layer);
      };
      const uint32_t numLevels = net.numLevels;
      for (uint32_t i = 0; i != numLevels; i++) {
        addLayer({.numInputsA = i ? widths[i - 1] : net.numInputs,
                  .numOutputs = widths[i],
                  .mode = i ? 1u : 0u,
                  .level = i,
                  .levelA = i ? i - 1 : 0u,
                  .bufferA = i ? DenoiseBuffer_Skip + i - 1 : (uint32_t)DenoiseBuffer_Inputs,
                  .bufferOut = DenoiseBuffer_Temp});
        addLayer({.numInputsA = widths[i],
                  .numOutputs = widths[i],
                  .level = i,
                  .levelA = i,
                  .bufferA = DenoiseBuffer_Temp,
                  .bufferOut = DenoiseBuffer_Skip + i});
      }
      for (uint32_t i = numLevels - 1; i-- > 0;) {
        addLayer({.numInputsA = widths[i + 1],
                  .numInputsB = widths[i],
                  .numOutputs = widths[i],
                  .mode = 2,
                  .level = i,
                  .levelA = i + 1,
                  .bufferA = i + 2 == numLevels ? DenoiseBuffer_Skip + i + 1 : DenoiseBuffer_Skip + numLevels + i + 1,
                  .bufferB = DenoiseBuffer_Skip + i,
                  .bufferOut = DenoiseBuffer_Temp});
        addLayer({.numInputsA = widths[i],
                  .numOutputs = widths[i],
                  .level = i,
                  .levelA = i,
                  .bufferA = DenoiseBuffer_Temp,
                  .bufferOut = DenoiseBuffer_Skip + numLevels + i});
      }
      addLayer({.numInputsA = widths[0],
                .numOutputs = numOutputs,
                .kernel = 1,
                .hasReLU = false,
                .hasResidual = hasResidual,
                .bufferA = DenoiseBuffer_Skip + numLevels,
                .bufferOut = DenoiseBuffer_Prediction});
      if (data.size() != sizeof(header) + sizeof(float) * offset) {
        LLOGW("%s: %zu bytes of weights, expected %zu\n", fileName, data.size() - sizeof(header), sizeof(float) * offset);
        net.layers.clear();
      }
    } else {
      LLOGW("No network: src/neural/skin/%s is missing or invalid\n", fileName);
    }
    std::vector<uint32_t> reach(net.layers.size(), 0);
    for (size_t l = net.layers.size(); l-- != 0;) {
      const DenoiseLayer& layer = net.layers[l];
      for (size_t j = l + 1; j != net.layers.size(); j++) {
        const DenoiseLayer& next = net.layers[j];
        const uint32_t taps = (next.kernel / 2) << next.level;
        const uint32_t resample = next.mode == 1 ? 1u << next.levelA : next.mode == 2 ? 1u << next.level : 0u;
        if (next.bufferA == layer.bufferOut) {
          reach[l] = std::max(reach[l], reach[j] + taps + resample);
        }
        if (next.numInputsB && next.bufferB == layer.bufferOut) {
          reach[l] = std::max(reach[l], reach[j] + taps);
        }
        if (next.bufferOut == layer.bufferOut) {
          break;
        }
      }
      net.layers[l].maskDistance = (reach[l] + kSkinMaskCell - 1) / kSkinMaskCell;
      net.maskRadius = std::max(net.maskRadius, net.layers[l].maskDistance);
    }
    if (!net.layers.empty()) {
      std::vector<float> weights((data.size() - sizeof(header)) / sizeof(float));
      memcpy(weights.data(), data.data() + sizeof(header), weights.size() * sizeof(float));
      net.rawWeights = weights;
      std::vector<vec4> packed;
      for (DenoiseLayer& layer : net.layers) {
        const uint32_t numInputs = layer.numInputsA + layer.numInputsB;
        const uint32_t numTaps = layer.kernel * layer.kernel;
        const uint32_t numOutputs4 = (layer.numOutputs + 3) / 4;
        const uint32_t weightOffset = (uint32_t)packed.size();
        for (uint32_t i = 0; i != numInputs * numTaps; i++) {
          for (uint32_t o = 0; o != numOutputs4; o++) {
            vec4 w = vec4(0.0f);
            for (uint32_t j = 0; j != 4 && 4 * o + j < layer.numOutputs; j++) {
              w[j] = weights[layer.weightOffset + (4 * o + j) * numInputs * numTaps + i];
            }
            packed.push_back(w);
          }
        }
        const uint32_t biasOffset = (uint32_t)packed.size();
        for (uint32_t o = 0; o != numOutputs4; o++) {
          vec4 b = vec4(0.0f);
          for (uint32_t j = 0; j != 4 && 4 * o + j < layer.numOutputs; j++) {
            b[j] = weights[layer.biasOffset + 4 * o + j];
          }
          packed.push_back(b);
        }
        layer.weightOffset = weightOffset;
        layer.biasOffset = biasOffset;
        layer.outputGroup = std::min(numOutputs4, 3u);
      }
      net.weights = ctx_->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = packed.size() * sizeof(vec4),
          .data = packed.data(),
          .debugName = "Buffer: network weights",
      });
      for (const DenoiseLayer& layer : net.layers) {
        char defines[512] = {};
        snprintf(defines,
                 sizeof(defines),
                 "#define CA %u\n#define CB %u\n#define COUT %u\n#define COUT4 %u\n#define GROUP %u\n#define K %u\n#define MODE "
                 "%u\n#define RELU %u\n#define "
                 "RESIDUAL %u\n"
                 "#define WOFF %u\n#define BOFF %u\n#define LEVEL %u\n#define MASK_T %u\n",
                 layer.numInputsA,
                 layer.numInputsB,
                 layer.numOutputs,
                 (layer.numOutputs + 3) / 4,
                 layer.outputGroup,
                 layer.kernel,
                 layer.mode,
                 layer.hasReLU ? 1u : 0u,
                 layer.hasResidual ? 1u : 0u,
                 layer.weightOffset,
                 layer.biasOffset,
                 layer.level,
                 layer.maskDistance);
        const std::string code = std::string(defines) + kCodeDenoiseConvCS;
        net.modules.push_back(ctx_->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: network layer (comp)"}));
        net.pipelines.push_back(ctx_->createComputePipeline({.smComp = net.modules.back()}));
      }
      LLOGL("%s: %u inputs, %u levels, %zu layers, %zu weights\n",
            fileName,
            net.numInputs,
            net.numLevels,
            net.layers.size(),
            (data.size() - sizeof(header)) / sizeof(float));
    }
    return net;
  }

  GraphNet loadGraphNet(VulkanApp& app, const char* fileName, uint32_t magic, uint32_t numInputs, uint32_t numOutputs) {
    GraphNet net;
    net.file = app.loadFile((app.folderContentRoot_ + "src/neural/skin/" + fileName).c_str());
    uint32_t header[7] = {};
    if (net.file.size() >= sizeof(header)) {
      memcpy(header, net.file.data(), sizeof(header));
    }
    const bool isValidHeader = header[0] == magic && header[1] == numInputs && header[3] >= 1 && header[3] <= 6 && header[4] == 2 &&
                               header[5] == numOutputs;
    if (!isValidHeader) {
      return net;
    }
    net.numInputs = header[1];
    net.baseWidth = header[2];
    net.numLevels = header[3];
    net.numOutputs = header[5];
    memcpy(&net.outputScale, &header[6], sizeof(float));
    const auto width = [&net](uint32_t level) { return net.baseWidth * (level + 2) / 2; };
    for (uint32_t i = 0; i != net.numLevels; i++) {
      net.convs.push_back({.numInputs = i ? width(i - 1) : net.numInputs, .numOutputs = width(i)});
      net.convs.push_back({.numInputs = width(i), .numOutputs = width(i)});
    }
    for (uint32_t i = net.numLevels - 1; i-- != 0;) {
      net.convs.push_back({.numInputs = width(i + 1) + width(i), .numOutputs = width(i)});
      net.convs.push_back({.numInputs = width(i), .numOutputs = width(i)});
    }
    net.convs.push_back({.numInputs = width(0), .numOutputs = net.numOutputs, .kernel = 1});
    size_t offset = sizeof(header);
    uint32_t id = 0;
    for (const GraphConv& conv : net.convs) {
      const size_t numWeights = size_t(conv.numOutputs) * conv.kernel * conv.kernel * conv.numInputs;
      const size_t size = numWeights + conv.numOutputs * 9;
      if (offset + size > net.file.size()) {
        LLOGW("%s is truncated\n", fileName);
        return GraphNet{};
      }
      const uint8_t* data = net.file.data() + offset;
      net.constants.push_back({.id = id++,
                               .format = lvk::Format_R_I8,
                               .rank = 4,
                               .dimensions = {conv.numOutputs, conv.kernel, conv.kernel, conv.numInputs},
                               .data = data});
      net.constants.push_back(
          {.id = id++, .format = lvk::Format_R_I32, .rank = 1, .dimensions = {conv.numOutputs}, .data = data + numWeights});
      net.constants.push_back({.id = id++,
                               .format = lvk::Format_R_I32,
                               .rank = 1,
                               .dimensions = {conv.numOutputs},
                               .data = data + numWeights + conv.numOutputs * 4});
      net.constants.push_back({.id = id++,
                               .format = lvk::Format_R_I8,
                               .rank = 1,
                               .dimensions = {conv.numOutputs},
                               .data = data + numWeights + conv.numOutputs * 8});
      offset += size;
    }
    LLOGL("%s: int8, %u inputs, %u levels, %zu layers\n", fileName, net.numInputs, net.numLevels, net.convs.size());
    return net;
  }

  void createGraphNet(GraphNet& net, lvk::Dimensions dim, const char* debugName) {
    const uint32_t alignment = 1u << (net.numLevels - 1);
    net.width = ((dim.width + 1) / 2 + alignment - 1) / alignment * alignment;
    net.height = ((dim.height + 1) / 2 + alignment - 1) / alignment * alignment;
    UNetGraphBuilder builder;
    std::vector<uint32_t> skips;
    uint32_t value = builder.input(net.height, net.width, net.numInputs);
    uint32_t conv = 0;
    for (uint32_t i = 0; i != net.numLevels; i++) {
      value = i ? builder.maxPool(value) : value;
      value = builder.rescale(builder.conv(value, net.convs[conv++].numOutputs, 3), false);
      value = builder.rescale(builder.conv(value, net.convs[conv++].numOutputs, 3), false);
      skips.push_back(value);
    }
    for (uint32_t i = net.numLevels - 1; i-- != 0;) {
      value = builder.concat(builder.upsample(value), skips[i]);
      value = builder.rescale(builder.conv(value, net.convs[conv++].numOutputs, 3), false);
      value = builder.rescale(builder.conv(value, net.convs[conv++].numOutputs, 3), false);
    }
    value = builder.rescale(builder.conv(value, net.numOutputs, 1), true);
    const std::vector<uint32_t> spirv = builder.build(value);
    const lvk::TensorDesc descInput = {.format = lvk::Format_R_I8,
                                       .rank = 4,
                                       .dimensions = {1, net.height, net.width, net.numInputs},
                                       .usage = lvk::TensorUsageBits_DataGraph};
    const lvk::TensorDesc descOutput = {.format = lvk::Format_R_I16,
                                        .rank = 4,
                                        .dimensions = {1, net.height, net.width, net.numOutputs},
                                        .usage = lvk::TensorUsageBits_DataGraph};
    lvk::Result result;
    net.pipeline = {};
    net.tensorInput = lvk::createTensorWithBuffer(*ctx_, descInput, net.bufInput, debugName, &result);
    LVK_ASSERT_MSG(result.isOk(), "%s", result.message);
    net.tensorOutput = lvk::createTensorWithBuffer(*ctx_, descOutput, net.bufOutput, debugName, &result);
    LVK_ASSERT_MSG(result.isOk(), "%s", result.message);
    const lvk::TensorDesc boundInputs[] = {ctx_->getTensorDesc(net.tensorInput)};
    const lvk::TensorDesc boundOutputs[] = {ctx_->getTensorDesc(net.tensorOutput)};
    const lvk::Holder<lvk::ShaderModuleHandle> smGraph =
        ctx_->createShaderModule({spirv.data(), spirv.size() * sizeof(uint32_t), lvk::Stage_DataGraph, debugName});
    net.pipeline = ctx_->createDataGraphPipeline(
        {
            .smGraph = smGraph,
            .inputs = {boundInputs, 1},
            .outputs = {boundOutputs, 1},
            .constants = {net.constants.data(), net.constants.size()},
            .debugName = debugName,
        },
        &result);
    LVK_ASSERT_MSG(result.isOk(), "%s", result.message);
    LLOGL("%s: int8 data graph %ux%u\n", debugName, net.width, net.height);
  }

  static std::string graphDefines(const GraphNet& net) {
    char text[128] = {};
    snprintf(text, sizeof(text), "#define GRAPH 1\n#define HWC 0\n#define OUTPUT_SCALE %.9g\n", net.outputScale);
    return std::string(text);
  }

  void createConvNetBuffers(ConvNet& net, lvk::Dimensions dim) {
    net.buffers.clear();
    if (net.layers.empty()) {
      return;
    }
    const uint32_t alignment = 1u << (net.numLevels - 1);
    net.width = ((dim.width + 1) / 2 + alignment - 1) / alignment * alignment;
    net.height = ((dim.height + 1) / 2 + alignment - 1) / alignment * alignment;
    const size_t numPixels = size_t(net.width) * net.height;
    std::vector<size_t> sizes(DenoiseBuffer_Skip + 2 * net.numLevels, 0);
    sizes[DenoiseBuffer_Inputs] = net.numInputs * numPixels;
    for (const DenoiseLayer& layer : net.layers) {
      sizes[layer.bufferOut] = std::max(sizes[layer.bufferOut], layer.numOutputs * (numPixels >> (2 * layer.level)));
    }
    for (const size_t size : sizes) {
      net.buffers.push_back(ctx_->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = std::max<size_t>(size, 1) * sizeof(float),
          .debugName = "Buffer: network activations",
      }));
    }
  }

  void dispatchConvNet(lvk::ICommandBuffer& buf, const ConvNet& net, lvk::BufferHandle mask) {
    const lvk::BufferHandle bufInputs = net.buffers[DenoiseBuffer_Inputs];
    for (size_t i = 0; i != net.layers.size(); i++) {
      const DenoiseLayer& layer = net.layers[i];
      const lvk::BufferHandle bufA = net.buffers[layer.bufferA];
      const lvk::BufferHandle bufB = net.buffers[layer.numInputsB ? layer.bufferB : layer.bufferA];
      const lvk::BufferHandle bufOut = net.buffers[layer.bufferOut];
      lvk::BufferHandle layerBuffers[] = {bufA, bufB, bufOut, bufInputs, mask};
      const uint32_t width = net.width >> layer.level;
      const uint32_t height = net.height >> layer.level;
      buf.cmdBindComputePipeline(net.pipelines[i]);
      buf.cmdPushConstants(DenoiseConvPushConstants{
          .inA = ctx_->gpuAddress(bufA),
          .inB = ctx_->gpuAddress(bufB),
          .weights = ctx_->gpuAddress(net.weights),
          .outputs = ctx_->gpuAddress(bufOut),
          .residual = ctx_->gpuAddress(bufInputs),
          .mask = mask.valid() ? ctx_->gpuAddress(mask) : 0u,
          .width = (int32_t)width,
          .height = (int32_t)height,
          .widthA = (int32_t)(net.width >> layer.levelA),
          .heightA = (int32_t)(net.height >> layer.levelA),
          .maskWidth = mask.valid() ? (int32_t)(net.width / kSkinMaskCell) : 0,
          .maskHeight = mask.valid() ? (int32_t)(net.height / kSkinMaskCell) : 0,
      });
      buf.cmdDispatch({(width + 15) / 16, (height + 15) / 16, ((layer.numOutputs + 3) / 4 + layer.outputGroup - 1) / layer.outputGroup},
                      {.buffers = {layerBuffers, mask.valid() ? 5u : 4u}});
    }
  }

  uint32_t padChannels(uint32_t channels) const {
    return (channels + coopChannels_ - 1) / coopChannels_ * coopChannels_;
  }

  CoopNet buildCoopNet(const ConvNet& net, const char* name) {
    CoopNet coop;
    if (!hasCoopTile_ || net.layers.empty()) {
      return coop;
    }
    std::vector<uint16_t> halves;
    std::vector<float> biases;
    coop.numLevels = net.numLevels;
    coop.bufferDescs.push_back({.level = 0, .channels = padChannels(net.numInputs)});
    std::vector<uint32_t> keys = {DenoiseBuffer_Inputs};
    const auto findBuffer = [&coop, &keys](uint32_t key, uint32_t level, uint32_t channels, bool isFloat) -> uint32_t {
      const uint32_t fullKey = key * 16 + level;
      for (size_t i = 0; i != keys.size(); i++) {
        if (keys[i] == fullKey) {
          return (uint32_t)i;
        }
      }
      keys.push_back(fullKey);
      coop.bufferDescs.push_back({.level = level, .channels = channels, .isFloat = isFloat});
      return (uint32_t)keys.size() - 1;
    };
    keys[0] = DenoiseBuffer_Inputs * 16;
    for (size_t l = 0; l != net.layers.size(); l++) {
      const DenoiseLayer& layer = net.layers[l];
      const uint32_t bufferA = findBuffer(layer.bufferA, layer.levelA, padChannels(layer.numInputsA), false);
      const uint32_t bufferB = layer.mode == 2 ? findBuffer(layer.bufferB, layer.level, padChannels(layer.numInputsB), false) : 0u;
      const bool isLast = l + 1 == net.layers.size();
      const uint32_t numOutputsPadded = padChannels(layer.numOutputs);
      const uint32_t rows = std::clamp(8u / (numOutputsPadded / coopTile_.n), 1u, 4u);
      const uint32_t bufferOut = findBuffer(layer.bufferOut, layer.level, numOutputsPadded, isLast);
      const uint32_t channelsA = coop.bufferDescs[bufferA].channels;
      const uint32_t channelsB = layer.numInputsB ? coop.bufferDescs[bufferB].channels : 0u;
      const uint32_t numInputs = layer.numInputsA + layer.numInputsB;
      const uint32_t numTaps = layer.kernel * layer.kernel;
      const uint32_t weightOffset = (uint32_t)halves.size();
      for (uint32_t tap = 0; tap != numTaps; tap++) {
        for (uint32_t row = 0; row != channelsA + channelsB; row++) {
          const bool isB = row >= channelsA;
          const uint32_t channel = isB ? row - channelsA : row;
          const bool isReal = isB ? channel < layer.numInputsB : channel < layer.numInputsA;
          const uint32_t input = isB ? layer.numInputsA + channel : channel;
          for (uint32_t o = 0; o != numOutputsPadded; o++) {
            const bool isWeight = isReal && o < layer.numOutputs;
            const float w = isWeight ? net.rawWeights[layer.rawWeightOffset + (o * numInputs + input) * numTaps + tap] : 0.0f;
            halves.push_back(glm::packHalf1x16(w));
          }
        }
      }
      const uint32_t biasOffset = (uint32_t)biases.size();
      for (uint32_t m = 0; m != coopTile_.m; m++) {
        for (uint32_t o = 0; o != numOutputsPadded; o++) {
          biases.push_back(o < layer.numOutputs ? net.rawWeights[layer.rawBiasOffset + o] : 0.0f);
        }
      }
      coop.layers.push_back(
          {.level = layer.level, .levelA = layer.levelA, .bufferA = bufferA, .bufferB = bufferB, .bufferOut = bufferOut, .rows = rows});
      char defines[512] = {};
      snprintf(defines,
               sizeof(defines),
               "#define TM %u\n#define TN %u\n#define TK %u\n#define BH %u\n#define SG %u\n#define ROWS %u\n#define CPA %u\n#define CPB "
               "%u\n#define NP %u\n#define MODE %u\n#define K "
               "%u\n#define RELU %u\n#define OUTF32 %u\n#define WOFF %u\n#define BOFF %u\n#define LEVEL %u\n#define MASK_T %u\n",
               coopTile_.m,
               coopTile_.n,
               coopTile_.k,
               kCoopBlockRows,
               coopTile_.minSubgroupSize,
               rows,
               channelsA,
               channelsB,
               numOutputsPadded,
               layer.mode,
               layer.kernel,
               layer.hasReLU ? 1u : 0u,
               isLast ? 1u : 0u,
               weightOffset,
               biasOffset,
               layer.level,
               layer.maskDistance);
      const std::string code = std::string(kCodeCoopExtensions) + defines + kCodeCoopConvCS;
      coop.modules.push_back(ctx_->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: network layer (comp)"}));
      coop.pipelines.push_back(ctx_->createComputePipeline({.smComp = coop.modules.back()}));
    }
    coop.weights = ctx_->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = halves.size() * sizeof(uint16_t),
        .data = halves.data(),
        .debugName = "Buffer: network f16 weights",
    });
    coop.biases = ctx_->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = biases.size() * sizeof(float),
        .data = biases.data(),
        .debugName = "Buffer: network biases",
    });
    LLOGL("%s: f16 cooperative matrices %ux%ux%u, %zu passes, %zu buffers\n",
          name,
          coopTile_.m,
          coopTile_.n,
          coopTile_.k,
          coop.layers.size(),
          coop.bufferDescs.size());
    return coop;
  }

  void createCoopBuffers(CoopNet& net, lvk::Dimensions dim) {
    net.buffers.clear();
    if (net.layers.empty()) {
      return;
    }
    const uint32_t alignmentX = coopTile_.m << (net.numLevels - 1);
    const uint32_t alignmentY = 1u << (net.numLevels - 1);
    net.width = ((dim.width + 1) / 2 + alignmentX - 1) / alignmentX * alignmentX;
    net.height = ((dim.height + 1) / 2 + alignmentY - 1) / alignmentY * alignmentY;
    for (const CoopBuffer& desc : net.bufferDescs) {
      const size_t numValues = size_t((net.width >> desc.level) + 2) * ((net.height >> desc.level) + 2) * desc.channels;
      const std::vector<uint8_t> zeros(numValues * (desc.isFloat ? 4 : 2), 0);
      net.buffers.push_back(ctx_->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = zeros.size(),
          .data = zeros.data(),
          .debugName = "Buffer: network activations",
      }));
    }
  }

  void dispatchCoopNet(lvk::ICommandBuffer& buf, const CoopNet& net, lvk::BufferHandle mask) {
    for (size_t i = 0; i != net.layers.size(); i++) {
      const CoopLayer& layer = net.layers[i];
      const uint32_t width = net.width >> layer.level;
      const uint32_t height = net.height >> layer.level;
      const lvk::BufferHandle bufA = net.buffers[layer.bufferA];
      const lvk::BufferHandle bufB = net.buffers[layer.bufferB];
      const lvk::BufferHandle bufOut = net.buffers[layer.bufferOut];
      lvk::BufferHandle layerBuffers[] = {bufA, bufB, bufOut, mask};
      buf.cmdBindComputePipeline(net.pipelines[i]);
      buf.cmdPushConstants(CoopConvPushConstants{
          .inA = ctx_->gpuAddress(bufA),
          .inB = ctx_->gpuAddress(bufB),
          .weights = ctx_->gpuAddress(net.weights),
          .biases = ctx_->gpuAddress(net.biases),
          .outputs = ctx_->gpuAddress(bufOut),
          .mask = mask.valid() ? ctx_->gpuAddress(mask) : 0u,
          .widthA = (int32_t)(net.width >> layer.levelA),
          .heightA = (int32_t)(net.height >> layer.levelA),
          .width = (int32_t)width,
          .height = (int32_t)height,
          .maskWidth = mask.valid() ? (int32_t)(net.width / kSkinMaskCell) : 0,
          .maskHeight = mask.valid() ? (int32_t)(net.height / kSkinMaskCell) : 0,
      });
      const uint32_t numGroups = (height + kCoopBlockRows - 1) / kCoopBlockRows * ((width / coopTile_.m + layer.rows - 1) / layer.rows);
      buf.cmdDispatch({numGroups, 1, 1}, {.buffers = {layerBuffers, mask.valid() ? 4u : 3u}});
    }
  }

  bool transferWeights(const std::vector<Vertex>& body) {
    constexpr float kCell = 0.01f;
    std::vector<uint32_t> hidden;
    for (uint32_t i = 0; i != body.size(); i++) {
      if (body[i].model == 2) {
        hidden.push_back(i);
      }
    }
    if (hidden.empty()) {
      LLOGW("Skin: einar_body.bin has no head vertices (model 2)\n");
      return false;
    }
    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    const auto cellOf = [](vec3 p) { return glm::ivec3(glm::floor(p / kCell)); };
    const auto keyOf = [](glm::ivec3 c) {
      return (uint64_t(uint32_t(c.x + 1048576)) << 42) | (uint64_t(uint32_t(c.y + 1048576)) << 21) | uint64_t(uint32_t(c.z + 1048576));
    };
    for (const uint32_t i : hidden) {
      grid[keyOf(cellOf(body[i].position))].push_back(i);
    }
    const auto nearest = [&](vec3 p) -> uint32_t {
      const glm::ivec3 c = cellOf(p);
      uint32_t best = hidden[0];
      float bestDistance = FLT_MAX;
      for (int radius = 1; radius <= 64 && bestDistance == FLT_MAX; radius *= 2) {
        for (int z = -radius; z <= radius; z++) {
          for (int y = -radius; y <= radius; y++) {
            for (int x = -radius; x <= radius; x++) {
              const auto it = grid.find(keyOf(c + glm::ivec3(x, y, z)));
              if (it == grid.end()) {
                continue;
              }
              for (const uint32_t i : it->second) {
                const float d = glm::distance(body[i].position, p);
                if (d < bestDistance) {
                  bestDistance = d;
                  best = i;
                }
              }
            }
          }
        }
      }
      return best;
    };
    const auto pack = [&body](uint32_t i) {
      const Vertex& v = body[i];
      return glm::uvec4(uint32_t(v.joints[0]) | (uint32_t(v.joints[1]) << 8) | (uint32_t(v.joints[2]) << 16) |
                            (uint32_t(v.joints[3]) << 24),
                        glm::floatBitsToUint(v.weights.x),
                        glm::floatBitsToUint(v.weights.y),
                        glm::floatBitsToUint(v.weights.z));
    };
    weights_.assign(mesh_.vertices.size(), glm::uvec4(kHeadJoint, glm::floatBitsToUint(1.0f), 0u, 0u));
    const uint32_t numSurface = mesh_.hairNumVertices ? mesh_.hairFirstVertex : (uint32_t)mesh_.vertices.size();
    for (uint32_t i = 0; i != numSurface; i++) {
      weights_[i] = pack(nearest(mesh_.vertices[i].position));
    }
    for (size_t s = 0; s + 1 < mesh_.hairStrands.size(); s++) {
      const glm::uvec4 w = pack(nearest(mesh_.vertices[mesh_.hairStrands[s]].position));
      for (uint32_t i = mesh_.hairStrands[s]; i != mesh_.hairStrands[s + 1]; i++) {
        weights_[i] = w;
      }
    }
    return true;
  }

  bool createPipelines(const std::string& sourceGrid, const std::string& sourceGridProbes) {
    const std::string codeSkinning = std::string(kCodeDeclarations) + kCodeSkinningCS;
    const std::string codeVoxelize = std::string(kCodeDeclarations) + kCodeHairVoxelizeCS;
    const std::string codeRasterVert = std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeRasterVS;
    const std::string codeRasterFrag =
        std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeWorldOpacity + kCodeFunctions + kCodeRasterFS;
    const std::string codeSurfaceVert = std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeSurfaceVS;
    const std::string codeSurfaceFrag = std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeWorldOpacity + kCodeFunctions +
                                        kCodeSurfaceIO + kCodeSurfaceFS + kCodeSurfaceMainFS;
    const std::string codeShading = std::string(kCodeComputeHeader) + kCodeDeclarations + kCodeShadingPushConstants + kCodeWorldOpacity +
                                    kCodeFunctions + kCodeSurfaceFS + kCodeShadingMainCS;
    const std::string codeResolve =
        std::string(kCodeDeclarations) + kCodeFullscreenPushConstants + kCodeWorldOpacity + kCodeFunctions + kCodeResolveFS;
    const std::string codeOutput = std::string(kCodeComputeHeader) + kCodeOutputCS;
    const std::string codeSH = sourceGrid + kCodeLightingSHPush + sourceGridProbes + kCodeLightingSHBody;

    const auto compute = [this](const std::string& code, lvk::Holder<lvk::ShaderModuleHandle>& sm, const char* name) {
      sm = ctx_->createShaderModule({code.c_str(), lvk::Stage_Comp, name});
      return ctx_->createComputePipeline({.smComp = sm, .debugName = name});
    };
    pipelineSkinning_ = compute(codeSkinning, smSkinning_, "Skin: skinning");
    pipelineHairVoxelize_ = compute(codeVoxelize, smHairVoxelize_, "Skin: hair voxelize");
    pipelineHairGrid_ = compute(kCodeHairGridCS, smHairGrid_, "Skin: hair grid");
    if (isRayTracing_) {
      const std::string prefix = std::string(kCodeRayTracingHeader) + kCodeDeclarations + kCodeShadingPushConstants + kCodeWorldOpacity;
      const std::string hit = prefix + kCodeSkinHitPayload;
      const auto module = [this](
                              const std::string& code, lvk::ShaderStage stage, lvk::Holder<lvk::ShaderModuleHandle>& sm, const char* name) {
        sm = ctx_->createShaderModule({code.c_str(), stage, name});
      };
      module(prefix + kCodeFunctions + kCodeSurfaceFS + kCodeShadingMainCS, lvk::Stage_RayGen, smShadingRayGen_, "Skin: shading (raygen)");
      module(hit + kCodeSkinClosestHit, lvk::Stage_ClosestHit, smSkinClosestHit_, "Skin: shading (closest hit)");
      module(hit + kCodeSkinCountHit, lvk::Stage_AnyHit, smSkinCountHit_, "Skin: shading (strand count)");
      module(hit + kCodeSkinWorldHit, lvk::Stage_AnyHit, smSkinWorldHit_, "Skin: shading (world any hit)");
      module(hit + kCodeSkinMiss, lvk::Stage_Miss, smSkinMiss_, "Skin: shading (miss)");
      lvk::ShaderModuleHandle rayGens[] = {smShadingRayGen_};
      lvk::ShaderModuleHandle misses[] = {smSkinMiss_};
      lvk::RayTracingHitGroupDesc hitGroups[] = {{.smClosestHit = smSkinClosestHit_, .smAnyHit = smSkinCountHit_},
                                                 {.smAnyHit = smSkinWorldHit_}};
      pipelineShadingRayTracing_ = ctx_->createRayTracingPipeline({
          .smRayGen = {rayGens, 1},
          .smMiss = {misses, 1},
          .hitGroups = {hitGroups, 2},
          .maxRecursionDepth = 1,
          .debugName = "Skin: shading (ray tracing)",
      });
    } else {
      pipelineShading_ = compute(codeShading, smShading_, "Skin: shading");
    }
    pipelineOutput_ = compute(codeOutput, smOutput_, "Skin: output");
    pipelineHairTemporal_ = compute(std::string(kCodeComputeHeader) + kCodeHairTemporalCS, smHairTemporal_, "Skin: hair temporal");
    pipelineLightingSH_ = compute(codeSH, smLightingSH_, "Skin: lighting SH");

    smRasterVert_ = ctx_->createShaderModule({codeRasterVert.c_str(), lvk::Stage_Vert, "Skin: raster (vert)"});
    smRasterFrag_ = ctx_->createShaderModule({codeRasterFrag.c_str(), lvk::Stage_Frag, "Skin: raster (frag)"});
    smSurfaceVert_ = ctx_->createShaderModule({codeSurfaceVert.c_str(), lvk::Stage_Vert, "Skin: surface (vert)"});
    smSurfaceFrag_ = ctx_->createShaderModule({codeSurfaceFrag.c_str(), lvk::Stage_Frag, "Skin: surface (frag)"});
    smFullscreenVert_ = ctx_->createShaderModule({kCodeFullscreenVS, lvk::Stage_Vert, "Skin: fullscreen (vert)"});
    smResolveFrag_ = ctx_->createShaderModule({codeResolve.c_str(), lvk::Stage_Frag, "Skin: resolve (frag)"});

    pipelineRaster_ = ctx_->createRenderPipeline({
        .smVert = smRasterVert_,
        .smFrag = smRasterFrag_,
        .color = {{.format = GBuffer::kDiffuse},
                  {.format = GBuffer::kNormal},
                  {.format = GBuffer::kEmission},
                  {.format = GBuffer::kSpecular},
                  {.format = GBuffer::kMotion},
                  {.format = lvk::Format_RG_UI32}},
        .depthFormat = GBuffer::kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = "Skin: raster",
    });
    const lvk::Format formatBuffer = lvk::Format_RGBA_F16;
    pipelineMeniscus_ = ctx_->createRenderPipeline({
        .smVert = smSurfaceVert_,
        .smFrag = smSurfaceFrag_,
        .color = {{.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer,
                   .blendEnabled = true,
                   .srcRGBBlendFactor = lvk::BlendFactor_One,
                   .srcAlphaBlendFactor = lvk::BlendFactor_Zero,
                   .dstRGBBlendFactor = lvk::BlendFactor_OneMinusSrcAlpha,
                   .dstAlphaBlendFactor = lvk::BlendFactor_One},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0}},
        .depthFormat = GBuffer::kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = "Skin: meniscus",
    });
    pipelineCoat_ = ctx_->createRenderPipeline({
        .smVert = smSurfaceVert_,
        .smFrag = smSurfaceFrag_,
        .color = {{.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer, .colorWriteMask = 0},
                  {.format = formatBuffer},
                  {.format = formatBuffer}},
        .depthFormat = GBuffer::kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = "Skin: clear coat",
    });
    if (isDenoised_) {
      pipelineDenoiseCompose_ = ctx_->createRenderPipeline({
          .smVert = smFullscreenVert_,
          .smFrag = smDenoiseCompose_,
          .color = {{.format = formatBuffer}, {.format = formatBuffer}},
          .cullMode = lvk::CullMode_None,
          .debugName = "Skin: denoiser compose",
      });
    }
    pipelineResolve_ = ctx_->createRenderPipeline({
        .smVert = smFullscreenVert_,
        .smFrag = smResolveFrag_,
        .color = {{.format = formatBuffer}, {.format = formatBuffer}},
        .cullMode = lvk::CullMode_None,
        .debugName = "Skin: resolve",
    });
    return pipelineSkinning_.valid() && pipelineHairVoxelize_.valid() && pipelineHairGrid_.valid() &&
           (isRayTracing_ ? pipelineShadingRayTracing_.valid() : pipelineShading_.valid()) && pipelineOutput_.valid() &&
           pipelineLightingSH_.valid() && pipelineRaster_.valid() && pipelineMeniscus_.valid() && pipelineCoat_.valid() &&
           pipelineResolve_.valid();
  }

  lvk::IContext* ctx_ = nullptr;
  HeightMap heightMap_;
  SkinMesh mesh_;
  std::vector<glm::uvec4> weights_;
  float rayOffset_ = 0.0f;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t slot_ = 0;
  bool hasPrevious_ = false;
  vec3 previousAnchor_ = vec3(0.0f);
  vec3 hairGridMin_ = vec3(0.0f);
  float hairGridVoxel_ = 0.0f;
  uint32_t hairGridDim_ = 0;
  uint32_t numHairSegments_ = 0;
  lvk::Holder<lvk::TextureHandle> texAlbedo_;
  lvk::Holder<lvk::TextureHandle> texEye_;
  lvk::Holder<lvk::TextureHandle> texCloth_;
  lvk::Holder<lvk::TextureHandle> texClothNormal_;
  lvk::Holder<lvk::TextureHandle> texHeight_;
  lvk::Holder<lvk::BufferHandle> bufRest_;
  lvk::Holder<lvk::BufferHandle> bufWeights_;
  lvk::Holder<lvk::BufferHandle> bufVertices_[2];
  lvk::Holder<lvk::BufferHandle> bufIndices_;
  lvk::Holder<lvk::AccelStructHandle> blas_[2][Material_Count];
  lvk::Holder<lvk::BufferHandle> bufInstances_[2];
  lvk::Holder<lvk::AccelStructHandle> tlas_[2];
  lvk::Holder<lvk::BufferHandle> bufHairSegments_;
  lvk::Holder<lvk::BufferHandle> bufHairDensity_;
  lvk::Holder<lvk::TextureHandle> texHairGrid_;
  lvk::Holder<lvk::BufferHandle> bufFrame_;
  lvk::Holder<lvk::SamplerHandle> samplerLinear_;
  lvk::Holder<lvk::SamplerHandle> samplerClamp_;
  lvk::Holder<lvk::SamplerHandle> samplerHairGrid_;
  lvk::Holder<lvk::TextureHandle> texVisibility_;
  lvk::Holder<lvk::TextureHandle> targets_[kNumTargets];
  lvk::Holder<lvk::TextureHandle> texColor_;
  lvk::Holder<lvk::TextureHandle> texDiffuse_;
  lvk::Holder<lvk::ShaderModuleHandle> smSkinning_;
  lvk::Holder<lvk::ShaderModuleHandle> smHairVoxelize_;
  lvk::Holder<lvk::ShaderModuleHandle> smHairGrid_;
  lvk::Holder<lvk::ShaderModuleHandle> smShading_;
  lvk::Holder<lvk::ShaderModuleHandle> smOutput_;
  lvk::Holder<lvk::ShaderModuleHandle> smLightingSH_;
  lvk::Holder<lvk::ShaderModuleHandle> smRasterVert_;
  lvk::Holder<lvk::ShaderModuleHandle> smRasterFrag_;
  lvk::Holder<lvk::ShaderModuleHandle> smSurfaceVert_;
  lvk::Holder<lvk::ShaderModuleHandle> smSurfaceFrag_;
  lvk::Holder<lvk::ShaderModuleHandle> smFullscreenVert_;
  lvk::Holder<lvk::ShaderModuleHandle> smResolveFrag_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineSkinning_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineHairVoxelize_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineHairGrid_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineShading_;
  bool isRayTracing_ = false;
  lvk::Holder<lvk::ShaderModuleHandle> smShadingRayGen_;
  lvk::Holder<lvk::ShaderModuleHandle> smSkinClosestHit_;
  lvk::Holder<lvk::ShaderModuleHandle> smSkinCountHit_;
  lvk::Holder<lvk::ShaderModuleHandle> smSkinWorldHit_;
  lvk::Holder<lvk::ShaderModuleHandle> smSkinMiss_;
  lvk::Holder<lvk::RayTracingPipelineHandle> pipelineShadingRayTracing_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineOutput_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineLightingSH_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineRaster_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineMeniscus_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineCoat_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineResolve_;
  lvk::Holder<lvk::TextureHandle> texComposed_;
  lvk::Holder<lvk::TextureHandle> texComposedDiffuse_;
  lvk::Holder<lvk::TextureHandle> texHairHistory_[2];
  lvk::Holder<lvk::ShaderModuleHandle> smHairTemporal_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineHairTemporal_;
  bool isHairHistoryValid_ = false;
  SkinLights lights_;
  ConvNet skinNet_;
  CoopNet skinCoop_;
  GraphNet skinGraph_;
  lvk::CooperativeMatrixShape coopTile_;
  uint32_t coopChannels_ = 0;
  bool hasCoopTile_ = false;
  bool hasSkinGraph_ = false;
  bool hasSkinCoop_ = false;
  bool isDenoised_ = false;
  bool isWalkHistoryValid_ = false;
  uint32_t frameIndex_ = 0;
  lvk::Holder<lvk::BufferHandle> bufWalkHistory_[2];
  lvk::Holder<lvk::BufferHandle> bufSkinMask_[2];
  lvk::Holder<lvk::ShaderModuleHandle> smDenoiseMask_[2];
  lvk::Holder<lvk::ComputePipelineHandle> pipelineDenoiseMask_[2];
  lvk::Holder<lvk::ShaderModuleHandle> smDenoiseGather_;
  lvk::Holder<lvk::ShaderModuleHandle> smDenoiseCompose_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineDenoiseGather_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDenoiseCompose_;
};

} // namespace dawn::skin
