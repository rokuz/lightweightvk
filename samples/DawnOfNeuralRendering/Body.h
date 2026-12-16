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
#include "Hero.h"
#include "Skin.h"

#include <filesystem>
#include <string>
#include <vector>

#include <stb/stb_image.h>

namespace dawn {

struct BodyPushConstants {
  uint64_t frame = 0;
  uint64_t vertices = 0;
  uint64_t dualQuats = 0;
  uint32_t previousJoints = 0;
};

struct BodySkinningPushConstants {
  uint64_t vertices = 0;
  uint64_t dualQuats = 0;
  uint64_t positions = 0;
  uint64_t sources = 0;
  vec4 anchor = vec4(0.0f);
  uint32_t count = 0;
};

const char* kCodeBodyTypes = R"(
struct BodyVertex {
  float x, y, z, u;
  float nx, ny, nz, v;
  uint joints;
  float w0, w1, w2;
  uint model;
};

layout(std430, buffer_reference) readonly buffer BodyVertices {
  BodyVertex v[];
};

layout(std430, buffer_reference) readonly buffer DualQuats {
  vec4 q[];
};

void skinDualQuat(BodyVertex v, DualQuats dq, uint offset, out vec4 real, out vec4 dual) {
  vec4 weights = vec4(v.w0, v.w1, v.w2, 1.0 - v.w0 - v.w1 - v.w2);
  vec4 pivot = dq.q[2u * ((v.joints & 0xffu) + offset)];
  real = vec4(0.0);
  dual = vec4(0.0);
  for (int i = 0; i != 4; i++) {
    uint j = ((v.joints >> (8 * i)) & 0xffu) + offset;
    vec4 r = dq.q[2u * j];
    float w = dot(r, pivot) < 0.0 ? -weights[i] : weights[i];
    real += w * r;
    dual += w * dq.q[2u * j + 1u];
  }
  float len = length(real);
  real /= len;
  dual /= len;
}

vec3 rotateDualQuat(vec4 real, vec3 p) {
  return p + 2.0 * cross(real.xyz, cross(real.xyz, p) + real.w * p);
}

vec3 transformDualQuat(vec4 real, vec4 dual, vec3 p) {
  return rotateDualQuat(real, p) + 2.0 * (real.w * dual.xyz - dual.w * real.xyz + cross(real.xyz, dual.xyz));
}

vec3 skinPosition(BodyVertex v, DualQuats dq, uint offset) {
  vec4 real;
  vec4 dual;
  skinDualQuat(v, dq, offset, real, dual);
  return transformDualQuat(real, dual, vec3(v.x, v.y, v.z));
}
)";

const char* kCodeBodySkinCS = R"(
layout (local_size_x = 64) in;

layout(std430, buffer_reference) writeonly buffer Positions {
  float p[];
};

layout(std430, buffer_reference) readonly buffer Sources {
  uint s[];
};

layout(push_constant) uniform PushConstants {
  BodyVertices vertices;
  DualQuats dualQuats;
  Positions positions;
  Sources sources;
  vec4 anchor;
  uint count;
} pc;

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) {
    return;
  }
  vec3 p = skinPosition(pc.vertices.v[pc.sources.s[i]], pc.dualQuats, 0u) - pc.anchor.xyz;
  pc.positions.p[3u * i + 0u] = p.x;
  pc.positions.p[3u * i + 1u] = p.y;
  pc.positions.p[3u * i + 2u] = p.z;
}
)";

const char* kCodeBodyPush = R"(
layout(push_constant) uniform PushConstants {
  Frame frame;
  BodyVertices vertices;
  DualQuats dualQuats;
  uint previousJoints;
} pc;
)";

const char* kCodeBodyVS = R"(
layout (location=0) out vec3 v_Normal;
layout (location=1) out vec2 v_UV;
layout (location=2) flat out uint v_Model;
layout (location=3) out vec3 v_World;
layout (location=4) out vec4 v_Clip;
layout (location=5) out vec4 v_PreviousClip;

void main() {
  BodyVertex v = pc.vertices.v[gl_VertexIndex];
  vec4 real;
  vec4 dual;
  skinDualQuat(v, pc.dualQuats, 0u, real, dual);
  vec3 world = transformDualQuat(real, dual, vec3(v.x, v.y, v.z));
  vec3 previous = skinPosition(v, pc.dualQuats, pc.previousJoints);
  vec3 n = rotateDualQuat(real, vec3(v.nx, v.ny, v.nz));
  gl_Position = pc.frame.viewProj * vec4(world, 1.0);
  v_Normal = n;
  v_UV = vec2(v.u, v.v);
  v_Model = min(v.model, 1u);
  v_World = world;
  v_Clip = pc.frame.viewProjUnjittered * vec4(world, 1.0);
  v_PreviousClip = pc.frame.previousViewProj * vec4(previous, 1.0);
}
)";

const char* kCodeBodyFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec2 v_UV;
layout (location=2) flat in uint v_Model;
layout (location=3) in vec3 v_World;
layout (location=4) in vec4 v_Clip;
layout (location=5) in vec4 v_PreviousClip;

const float kBodyOcclusionPower = 0.5;
const float kBodyTransmission = 0.4;
const float kBodyMaxAlbedo = 0.8;
const float kBodyAlbedoScale = 4.0;
const float kSkinSubsurface = 0.5;
const float kSkinMaxMetallic = 0.2;
const float kSkinRoughness = 0.4;
const float kSkinF0 = 0.028;

void main() {
  setMotion(v_Clip, v_PreviousClip);
  uint texAlbedo = v_Model == 0u ? pc.frame.texBodyAlbedo0 : pc.frame.texBodyAlbedo1;
  uint texNormal = v_Model == 0u ? pc.frame.texBodyNormal0 : pc.frame.texBodyNormal1;
  uint texMaterial = v_Model == 0u ? pc.frame.texBodyMaterial0 : pc.frame.texBodyMaterial1;
  uint texLayers = v_Model == 0u ? pc.frame.texBodyLayers0 : pc.frame.texBodyLayers1;
  vec4 layers = textureMaterial(texLayers, pc.frame.sampler0, v_UV, pc.frame.mipBias);
  vec3 albedo = textureMaterial(texAlbedo, pc.frame.sampler0, v_UV, pc.frame.mipBias).rgb;
  vec3 tangentNormal = textureMaterial(texNormal, pc.frame.sampler0, v_UV, pc.frame.mipBias).xyz * 2.0 - 1.0;
  vec4 material = textureMaterial(texMaterial, pc.frame.sampler0, v_UV, pc.frame.mipBias);
  vec3 ng = normalize(v_Normal);
  vec3 n = getMappedNormal(ng, v_World, vec2(v_UV.x, 1.0 - v_UV.y), tangentNormal);
  float metallic = material.g;
  vec3 base = kBodyMaxAlbedo * (vec3(1.0) - exp(-albedo * kBodyAlbedoScale / kBodyMaxAlbedo));
  g_Occlusion = pow(material.a, kBodyOcclusionPower);
  bool isSkin = layers.b > kSkinSubsurface && metallic < kSkinMaxMetallic;
  if (isSkin) {
    g_Shading = kShadingSkin;
    writeGBuffer(albedo, n, kSkinRoughness, vec3(kSkinF0), vec3(0.0));
    return;
  }
  g_Shading = kShadingLayered;
  g_Layers = vec4(layers.r, layers.g, kBodyTransmission * layers.b, layers.a);
  writeGBuffer(base * (1.0 - metallic), n, clamp(material.r, 0.045, 1.0), mix(vec3(0.04 * min(material.b * 2.0, 2.0)), base, metallic), vec3(0.0));
}
)";
class HeroBody {
 public:
  bool load(lvk::IContext* ctx, VulkanApp& app, bool hasSkin) {
    const std::string folder = (std::filesystem::path(app.folderContentRoot_) / "src/einar").string();
    const std::vector<uint8_t> body = app.loadFile((folder + "/einar_body.bin").c_str());
    if (body.size() < kHeaderSize || memcmp(body.data(), "BOD3", 4)) {
      LLOGW("Cannot load einar_body.bin\n");
      return false;
    }
    uint32_t header[3];
    memcpy(header, body.data() + 4, sizeof(header));
    const uint32_t numVertices = header[0];
    const uint32_t numIndices = header[1];
    numJoints_ = header[2];
    const size_t indicesAt = kHeaderSize + size_t(numVertices) * sizeof(Vertex);
    const size_t pivotsAt = indicesAt + size_t(numIndices) * sizeof(uint32_t);
    if (body.size() < pivotsAt + size_t(numJoints_) * sizeof(vec4) || !numJoints_) {
      LLOGW("einar_body.bin is truncated\n");
      return false;
    }
    pivots.resize(numJoints_);
    memcpy(pivots.data(), body.data() + pivotsAt, numJoints_ * sizeof(vec4));
    vertices.resize(numVertices);
    memcpy(vertices.data(), body.data() + kHeaderSize, size_t(numVertices) * sizeof(Vertex));
    const uint32_t* indices = reinterpret_cast<const uint32_t*>(body.data() + indicesAt);
    smoothShoulderWeights(vertices, indices, numIndices, pivots);
    std::vector<uint32_t> visible;
    for (uint32_t i = 0; i + 2 < numIndices; i += 3) {
      const bool isHead = hasSkin &&
                          (vertices[indices[i]].model == skin::kHiddenModel || vertices[indices[i + 1]].model == skin::kHiddenModel ||
                           vertices[indices[i + 2]].model == skin::kHiddenModel);
      if (!isHead) {
        visible.insert(visible.end(), {indices[i], indices[i + 1], indices[i + 2]});
      }
    }
    numIndices_ = uint32_t(visible.size());
    bufVertices_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = size_t(numVertices) * sizeof(Vertex),
        .data = vertices.data(),
        .debugName = "Buffer: Hero vertices",
    });
    bufIndices_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Index,
        .storage = lvk::StorageType_Device,
        .size = visible.size() * sizeof(uint32_t),
        .data = visible.data(),
        .debugName = "Buffer: Hero indices",
    });
    bufDualQuats_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = 4 * numJoints_ * sizeof(vec4),
        .debugName = "Buffer: Hero dual quaternions",
    });
    bufJoints_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = 2 * numJoints_ * sizeof(mat4),
        .debugName = "Buffer: Hero joints",
    });
    for (uint32_t i = 0; i != 2; i++) {
      const std::string prefix = folder + (i ? "/einar_satchel_" : "/einar_");
      texAlbedo_[i] = loadTexture(ctx, app, prefix + "albedo.png", true);
      texNormal_[i] = loadTexture(ctx, app, prefix + "normal.png", false);
      texMaterial_[i] = loadTexture(ctx, app, prefix + "material.png", false);
      texLayers_[i] = loadTexture(ctx, app, prefix + "layers.png", false);
      if (!texAlbedo_[i].valid() || !texNormal_[i].valid() || !texMaterial_[i].valid() || !texLayers_[i].valid()) {
        return false;
      }
    }
    const std::string sourceVS = std::string(kCodeFrame) + kCodeBodyTypes + kCodeBodyPush + kCodeBodyVS;
    const std::string sourceFS =
        std::string(kCodeFrame) + kCodeBodyTypes + kCodeBodyPush + kCodeGBufferFormat + kCodeGBufferOut + kCodeBodyFS;
    vert_ = ctx->createShaderModule({sourceVS.c_str(), lvk::Stage_Vert, "Shader Module: body (vert)"});
    frag_ = ctx->createShaderModule({sourceFS.c_str(), lvk::Stage_Frag, "Shader Module: body (frag)"});
    pipeline_ = GBuffer::createPipeline(ctx, vert_, frag_, "Pipeline: Hero");
    if (!bufVertices_.valid() || !bufIndices_.valid() || !bufJoints_.valid() || !bufDualQuats_.valid() || !pipeline_.valid()) {
      return false;
    }
    return !ctx->supportsRayQuery() || createRayTracing(ctx, indices, numIndices);
  }

  void updateRayTracing(lvk::IContext* ctx, lvk::ICommandBuffer& buf, const std::vector<mat4>& joints) {
    if (!blas_.valid()) {
      return;
    }
    const vec3 anchor = getAnchor(joints);
    const BodySkinningPushConstants pc = {
        .vertices = ctx->gpuAddress(bufVertices_),
        .dualQuats = ctx->gpuAddress(bufDualQuats_),
        .positions = ctx->gpuAddress(bufRayPositions_),
        .sources = ctx->gpuAddress(bufRaySources_),
        .anchor = vec4(anchor, 0.0f),
        .count = numVertices_,
    };
    lvk::BufferHandle buffers[] = {bufVertices_, bufDualQuats_, bufRayPositions_, bufRaySources_};
    buf.cmdBindComputePipeline(skinningPipeline_);
    buf.cmdPushConstants(pc);
    buf.cmdDispatch({(numVertices_ + 63) / 64, 1, 1}, {.buffers = {buffers, 4}});
    lvk::AccelStructHandle blas[] = {blas_};
    buf.cmdUpdateBLAS({blas, 1});
  }

  lvk::AccelStructInstance getInstance(lvk::IContext* ctx, const std::vector<mat4>& joints) const {
    const vec3 anchor = getAnchor(joints);
    const lvk::mat3x4 transform = {{{1.0f, 0.0f, 0.0f, anchor.x}, {0.0f, 1.0f, 0.0f, anchor.y}, {0.0f, 0.0f, 1.0f, anchor.z}}};
    return {
        .transform = transform,
        .instanceCustomIndex = kBodyTriangleBase,
        .mask = kHeroMask,
        .flags = lvk::AccelStructInstanceFlagBits_TriangleFacingCullDisable | lvk::AccelStructInstanceFlagBits_ForceOpaque,
        .accelerationStructureReference = blas_.valid() ? ctx->gpuAddress(blas_) : 0,
    };
  }

  void update(lvk::ICommandBuffer& buf, const std::vector<mat4>& joints) {
    if (previousJoints_.size() != joints.size()) {
      previousJoints_ = joints;
    }
    buf.cmdUpdateBuffer(bufJoints_, 0, numJoints_ * sizeof(mat4), joints.data());
    buf.cmdUpdateBuffer(bufJoints_, numJoints_ * sizeof(mat4), numJoints_ * sizeof(mat4), previousJoints_.data());
    std::vector<vec4> dualQuats(4 * numJoints_);
    for (uint32_t j = 0; j != numJoints_; j++) {
      toDualQuat(joints[j], &dualQuats[2 * j]);
      toDualQuat(previousJoints_[j], &dualQuats[2 * (numJoints_ + j)]);
    }
    buf.cmdUpdateBuffer(bufDualQuats_, 0, dualQuats.size() * sizeof(vec4), dualQuats.data());
    previousJoints_ = joints;
  }

  void draw(lvk::IContext* ctx, lvk::ICommandBuffer& buf, lvk::BufferHandle frame) {
    buf.cmdBindRenderPipeline(pipeline_);
    buf.cmdPushConstants(BodyPushConstants{
        .frame = ctx->gpuAddress(frame),
        .vertices = ctx->gpuAddress(bufVertices_),
        .dualQuats = ctx->gpuAddress(bufDualQuats_),
        .previousJoints = numJoints_,
    });
    buf.cmdBindIndexBuffer(bufIndices_, lvk::IndexFormat_UI32);
    buf.cmdDrawIndexed(numIndices_);
  }

  BodyTextures getTextures() const {
    return {
        .albedo = {texAlbedo_[0].index(), texAlbedo_[1].index()},
        .normal = {texNormal_[0].index(), texNormal_[1].index()},
        .material = {texMaterial_[0].index(), texMaterial_[1].index()},
        .layers = {texLayers_[0].index(), texLayers_[1].index()},
    };
  }
  lvk::BufferHandle getJoints() const {
    return bufJoints_;
  }
  uint32_t getNumJoints() const {
    return numJoints_;
  }
  vec3 getHead(const std::vector<mat4>& joints) const {
    return vec3(joints[skin::kHeadJoint] * vec4(vec3(pivots[skin::kHeadJoint]), 1.0f));
  }
  vec3 getAnchor(const std::vector<mat4>& joints) const {
    return joints.empty() ? vec3(0.0f) : vec3(joints[0] * vec4(vec3(pivots[0]), 1.0f));
  }

  std::vector<Vertex> vertices;
  std::vector<vec4> pivots;

 private:
  static constexpr size_t kHeaderSize = 16;

  static void toDualQuat(const mat4& m, vec4* out) {
    const glm::quat real = glm::normalize(glm::quat_cast(glm::mat3(m)));
    const glm::quat dual = 0.5f * (glm::quat(0.0f, m[3].x, m[3].y, m[3].z) * real);
    out[0] = vec4(real.x, real.y, real.z, real.w);
    out[1] = vec4(dual.x, dual.y, dual.z, dual.w);
  }
  static constexpr float kProxyCell = 0.015f;

  bool createRayTracing(lvk::IContext* ctx, const uint32_t* indices, uint32_t numIndices) {
    const size_t count = vertices.size();
    const auto cellKey = [this](size_t i) {
      const glm::ivec3 cell = glm::ivec3(glm::floor(vertices[i].position / kProxyCell)) + glm::ivec3(1 << 20);
      return (uint64_t(cell.x) << 42) | (uint64_t(cell.y) << 21) | uint64_t(cell.z);
    };
    std::vector<uint32_t> order(count);
    for (uint32_t i = 0; i != count; i++) {
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&cellKey](uint32_t a, uint32_t b) { return cellKey(a) < cellKey(b); });
    std::vector<uint32_t> cluster(count);
    std::vector<uint32_t> sources;
    std::vector<vec3> positions;
    for (size_t k = 0; k != count; k++) {
      const bool isNewCell = k == 0 || cellKey(order[k]) != cellKey(order[k - 1]);
      if (isNewCell) {
        sources.push_back(order[k]);
        positions.push_back(vertices[order[k]].position - vec3(pivots[0]));
      }
      cluster[order[k]] = uint32_t(sources.size() - 1);
    }
    std::vector<uint32_t> proxy;
    for (uint32_t i = 0; i + 2 < numIndices; i += 3) {
      const uint32_t a = cluster[indices[i]];
      const uint32_t b = cluster[indices[i + 1]];
      const uint32_t c = cluster[indices[i + 2]];
      if (a != b && b != c && a != c) {
        proxy.insert(proxy.end(), {a, b, c});
      }
    }
    LLOGL("Hero ray tracing proxy: %u vertices, %u triangles\n", uint32_t(sources.size()), uint32_t(proxy.size() / 3));
    numVertices_ = uint32_t(sources.size());
    const lvk::BufferUsageFlags geometry = lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly;
    bufRayPositions_ = ctx->createBuffer({
        .usage = geometry,
        .storage = lvk::StorageType_Device,
        .size = positions.size() * sizeof(vec3),
        .data = positions.data(),
        .debugName = "Buffer: Hero ray tracing positions",
    });
    bufRayIndices_ = ctx->createBuffer({
        .usage = geometry,
        .storage = lvk::StorageType_Device,
        .size = proxy.size() * sizeof(uint32_t),
        .data = proxy.data(),
        .debugName = "Buffer: Hero ray tracing indices",
    });
    bufRaySources_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sources.size() * sizeof(uint32_t),
        .data = sources.data(),
        .debugName = "Buffer: Hero ray tracing source vertices",
    });
    const std::string sourceCS = std::string(kCodeBodyTypes) + kCodeBodySkinCS;
    skinningModule_ = ctx->createShaderModule({sourceCS.c_str(), lvk::Stage_Comp, "Shader Module: body skinning (comp)"});
    skinningPipeline_ = ctx->createComputePipeline({.smComp = skinningModule_, .debugName = "Pipeline: body skinning"});
    if (!bufRayPositions_.valid() || !bufRayIndices_.valid() || !bufRaySources_.valid() || !skinningPipeline_.valid()) {
      return false;
    }
    blas_ = ctx->createAccelerationStructure({
        .type = lvk::AccelStructType_BLAS,
        .geometryType = lvk::AccelStructGeomType_Triangles,
        .geometryFlags = lvk::AccelStructGeometryFlagBits_Opaque,
        .vertexFormat = lvk::VertexFormat_Float3,
        .vertexBuffer = bufRayPositions_,
        .numVertices = numVertices_,
        .indexFormat = lvk::IndexFormat_UI32,
        .indexBuffer = bufRayIndices_,
        .buildRange = {.primitiveCount = uint32_t(proxy.size() / 3)},
        .buildFlags = uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace | lvk::AccelStructBuildFlagBits_AllowUpdate),
        .debugName = "BLAS: Hero",
    });
    return blas_.valid();
  }

  static lvk::Holder<lvk::TextureHandle> loadTexture(lvk::IContext* ctx, VulkanApp& app, const std::string& path, bool isColor) {
    const std::vector<uint8_t> file = app.loadFile(path.c_str());
    int width = 0;
    int height = 0;
    int channels = 0;
    uint8_t* pixels = file.empty() ? nullptr : stbi_load_from_memory(file.data(), (int)file.size(), &width, &height, &channels, 4);
    if (!pixels) {
      LLOGW("Cannot load %s\n", path.c_str());
      return {};
    }
    lvk::Holder<lvk::TextureHandle> texture = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = isColor ? lvk::Format_RGBA_SRGB8 : lvk::Format_RGBA_UN8,
        .dimensions = {(uint32_t)width, (uint32_t)height},
        .usage = lvk::TextureUsageBits_Sampled,
        .numMipLevels = lvk::calcNumMipLevels((uint32_t)width, (uint32_t)height),
        .data = pixels,
        .generateMipmaps = true,
        .debugName = path.c_str(),
    });
    stbi_image_free(pixels);
    return texture;
  }

  uint32_t numJoints_ = 0;
  uint32_t numIndices_ = 0;
  uint32_t numVertices_ = 0;
  std::vector<mat4> previousJoints_;
  lvk::Holder<lvk::BufferHandle> bufVertices_;
  lvk::Holder<lvk::BufferHandle> bufIndices_;
  lvk::Holder<lvk::BufferHandle> bufJoints_;
  lvk::Holder<lvk::BufferHandle> bufDualQuats_;
  lvk::Holder<lvk::TextureHandle> texAlbedo_[2];
  lvk::Holder<lvk::TextureHandle> texNormal_[2];
  lvk::Holder<lvk::TextureHandle> texMaterial_[2];
  lvk::Holder<lvk::TextureHandle> texLayers_[2];
  lvk::Holder<lvk::ShaderModuleHandle> vert_;
  lvk::Holder<lvk::ShaderModuleHandle> frag_;
  lvk::Holder<lvk::RenderPipelineHandle> pipeline_;
  lvk::Holder<lvk::BufferHandle> bufRayPositions_;
  lvk::Holder<lvk::BufferHandle> bufRayIndices_;
  lvk::Holder<lvk::BufferHandle> bufRaySources_;
  lvk::Holder<lvk::ShaderModuleHandle> skinningModule_;
  lvk::Holder<lvk::ComputePipelineHandle> skinningPipeline_;
  lvk::Holder<lvk::AccelStructHandle> blas_;
};

} // namespace dawn
