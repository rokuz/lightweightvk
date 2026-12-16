/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "Bottle.h"
#include "GlassReflections.h"

namespace dawn {

struct BottlePushConstants {
  SceneRefs scene;
  uint64_t prop = 0;
  uint64_t bottle = 0;
  float inset = 1.0f;
};
static_assert(offsetof(BottlePushConstants, inset) == 80);

const char* kCodeBottleGlassPush = R"(
struct PropVertex {
  float x, y, z;
  float nx, ny, nz;
};

layout(std430, buffer_reference) readonly buffer PropVertices {
  PropVertex v[];
};

layout(std430, buffer_reference) readonly buffer BottleData {
  mat4 model;
  vec4 liquidPlane;
};

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  PropVertices prop;
  BottleData bottle;
  float inset;
} pc;
)";

const char* kCodeBottleGlassVS = R"(
const float kLiquidBottom = 0.008;
const float kLiquidTop = 0.228;
layout (location=0) out vec3 v_Normal;
layout (location=1) out vec3 v_World;

void main() {
  PropVertex v = pc.prop.v[gl_VertexIndex];
  vec3 local = vec3(v.x * pc.inset, clamp(v.y, kLiquidBottom, kLiquidTop), v.z * pc.inset);
  vec4 world = pc.bottle.model * vec4(pc.inset < 1.0 ? local : vec3(v.x, v.y, v.z), 1.0);
  gl_Position = pc.frame.viewProj * world;
  v_Normal = mat3(pc.bottle.model) * vec3(v.nx, v.ny, v.nz);
  v_World = world.xyz;
}
)";

const char* kCodeBottleGlassFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec3 v_World;

layout (location=0, index=0) out vec4 out_Color;
layout (location=0, index=1) out vec4 out_Transmittance;

const vec3 kGlassTint = vec3(0.32, 0.52, 0.22);
const float kGlassF0 = 0.04;
const float kGlassRoughness = 0.04;
const float kInnerReflection = 0.3;
const float kEdgePower = 2.0;
const float kEdgeDarkening = 0.5;
const float kMaxGlassHDR = 60000.0;

void main() {
  vec3 v = normalize(pc.frame.camera.xyz - v_World);
  vec3 n = normalize(v_Normal);
  bool isInner = !gl_FrontFacing;
  n = isInner ? -n : n;
  float nDotV = max(dot(n, v), 1e-3);
  float fresnel = kGlassF0 + (1.0 - kGlassF0) * pow(1.0 - nDotV, 5.0);
  vec3 r = reflect(-v, n);
  vec3 reflection;
  float sunVisible;
  bool isSkyHit;
  if (isInner || !getTracedGlass(reflection, sunVisible, isSkyHit)) {
    reflection = getGlassFallback(v_World, n, r);
    isSkyHit = !isInner && getGlassSunFallback() > 0.5;
  }
  vec3 sunDisc = vec3(0.0);
  vec3 c = cross(r, pc.frame.sunDirection.xyz);
  if (pc.frame.sunIlluminance.g > 0.0 && dot(r, pc.frame.sunDirection.xyz) > 0.0 && dot(c, c) < sin(kSolarRadius) * sin(kSolarRadius) && isSkyHit) {
    sunDisc = pc.frame.sunRadiance.rgb;
  }
  vec3 tint = pow(kGlassTint, vec3(0.5 / max(nDotV, 0.25)));
  vec3 highlights = lampHighlights(pc.lamps, pc.numLamps, v_World, n, v, kGlassRoughness, kGlassF0);
  vec3 reflected = fresnel * (reflection + sunDisc) + highlights;
  float edge = pow(1.0 - nDotV, kEdgePower);
  out_Color = vec4(min(reflected * (isInner ? tint * kInnerReflection : vec3(1.0)) * pc.frame.preExposure, vec3(kMaxGlassHDR)), 1.0);
  out_Transmittance = vec4((1.0 - fresnel) * tint * (1.0 - kEdgeDarkening * edge), 1.0);
}
)";

const char* kCodeBottleLiquidFS = R"(
const float kLiquidInsetShader = 0.9;
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec3 v_World;

layout (location=0, index=0) out vec4 out_Color;
layout (location=0, index=1) out vec4 out_Transmittance;

const vec3 kLiquidTint = vec3(0.55, 0.3, 0.06);
const float kLiquidTintDepth = 0.01;
const float kLiquidScatter = 0.6;
const vec3 kLiquidAlbedo = vec3(0.9, 0.5, 0.12);
const float kLiquidF0 = 0.02;

void main() {
  vec4 plane = pc.bottle.liquidPlane;
  if (dot(plane.xyz, v_World) + plane.w > 0.0) {
    discard;
  }
  vec3 v = normalize(pc.frame.camera.xyz - v_World);
  vec3 n = normalize(v_Normal);
  bool isSurface = !gl_FrontFacing;
  vec3 shadingNormal = isSurface ? plane.xyz : n;
  float nDotV = max(abs(dot(shadingNormal, v)), 0.2);
  vec3 tint = pow(kLiquidTint, vec3(0.5 * 0.031 * kLiquidInsetShader / (kLiquidTintDepth * nDotV)));
  vec3 irradiance = nlgIrradianceSky(pc.frame, v_World, shadingNormal);
  vec3 color = irradiance / kPi * kLiquidScatter * (vec3(1.0) - tint) * kLiquidAlbedo;
  if (isSurface) {
    float fresnel = kLiquidF0 + (1.0 - kLiquidF0) * pow(1.0 - nDotV, 5.0);
    vec3 r = reflect(-v, plane.xyz);
    color += fresnel * nlgIrradianceSky(pc.frame, v_World, r) / kPi;
  }
  out_Color = vec4(color * pc.frame.preExposure, 1.0);
  out_Transmittance = vec4(tint, 1.0);
}
)";

class BottleShading {
 public:
  bool create(lvk::IContext* ctx, const LightGrid& grid) {
    std::vector<PropVertex> vertices;
    std::vector<uint32_t> indices;
    makeBottle(vertices, indices);
    numIndices_ = uint32_t(indices.size());
    bufVertices_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = vertices.size() * sizeof(PropVertex),
        .data = vertices.data(),
        .debugName = "Buffer: bottle vertices",
    });
    bufIndices_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Index,
        .storage = lvk::StorageType_Device,
        .size = indices.size() * sizeof(uint32_t),
        .data = indices.data(),
        .debugName = "Buffer: bottle indices",
    });
    bufBottle_ = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(BottleData),
        .debugName = "Buffer: bottle",
    });
    const std::string prefix = grid.getShaderPrefix(ShaderPrefix_Graphics) + kCodeBottleGlassPush;
    const std::string prefixFS = prefix + kCodeGridProbes + kCodeGlassTraced;
    vert_ = ctx->createShaderModule({(prefix + kCodeBottleGlassVS).c_str(), lvk::Stage_Vert, "Shader Module: bottle glass (vert)"});
    fragGlass_ = ctx->createShaderModule({(prefixFS + kCodeBottleGlassFS).c_str(), lvk::Stage_Frag, "Shader Module: bottle glass (frag)"});
    fragLiquid_ =
        ctx->createShaderModule({(prefixFS + kCodeBottleLiquidFS).c_str(), lvk::Stage_Frag, "Shader Module: bottle liquid (frag)"});
    const lvk::ColorAttachment attachment = {.format = GBuffer::kHDR,
                                             .blendEnabled = true,
                                             .srcRGBBlendFactor = lvk::BlendFactor_One,
                                             .srcAlphaBlendFactor = lvk::BlendFactor_Zero,
                                             .dstRGBBlendFactor = lvk::BlendFactor_Src1Color,
                                             .dstAlphaBlendFactor = lvk::BlendFactor_One};
    pipelineGlass_ = ctx->createRenderPipeline({
        .smVert = vert_,
        .smFrag = fragGlass_,
        .color = {attachment},
        .depthFormat = GBuffer::kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = "Pipeline: bottle glass",
    });
    pipelineLiquid_ = ctx->createRenderPipeline({
        .smVert = vert_,
        .smFrag = fragLiquid_,
        .color = {attachment},
        .depthFormat = GBuffer::kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = "Pipeline: bottle liquid",
    });
    for (uint32_t i = 0; i != kGlassLayers; i++) {
      pipelineSurface_[i] = createGlassSurfacePipeline(ctx, vert_, prefix, 1, i, fragSurface_[i], "Pipeline: bottle glass surface");
    }
    return bufVertices_.valid() && bufIndices_.valid() && bufBottle_.valid() && pipelineGlass_.valid() && pipelineLiquid_.valid() &&
           pipelineSurface_[0].valid() && pipelineSurface_[1].valid();
  }

  void update(lvk::ICommandBuffer& buf, const mat4& model, float time, float fill) {
    const BottleData data = {.model = model, .liquidPlane = liquid_.update(model, time, fill)};
    buf.cmdUpdateBuffer(bufBottle_, 0, sizeof(data), &data);
  }

  void drawGlassSurface(lvk::IContext* ctx, lvk::ICommandBuffer& buf, const SceneRefs& scene, uint32_t layer) {
    buf.cmdBindIndexBuffer(bufIndices_, lvk::IndexFormat_UI32);
    buf.cmdBindRenderPipeline(pipelineSurface_[layer]);
    buf.cmdPushConstants(BottlePushConstants{
        .scene = scene,
        .prop = ctx->gpuAddress(bufVertices_),
        .bottle = ctx->gpuAddress(bufBottle_),
    });
    buf.cmdDrawIndexed(numIndices_);
  }

  void draw(lvk::IContext* ctx, lvk::ICommandBuffer& buf, const SceneRefs& scene) {
    const BottlePushConstants liquid = {
        .scene = scene,
        .prop = ctx->gpuAddress(bufVertices_),
        .bottle = ctx->gpuAddress(bufBottle_),
        .inset = kLiquidInset,
    };
    const BottlePushConstants glass = {
        .scene = scene,
        .prop = liquid.prop,
        .bottle = liquid.bottle,
    };
    buf.cmdBindIndexBuffer(bufIndices_, lvk::IndexFormat_UI32);
    buf.cmdBindRenderPipeline(pipelineLiquid_);
    buf.cmdPushConstants(liquid);
    buf.cmdDrawIndexed(numIndices_);
    buf.cmdBindRenderPipeline(pipelineGlass_);
    buf.cmdPushConstants(glass);
    buf.cmdDrawIndexed(numIndices_);
  }

 private:
  BottleLiquid liquid_;
  uint32_t numIndices_ = 0;
  lvk::Holder<lvk::BufferHandle> bufVertices_;
  lvk::Holder<lvk::BufferHandle> bufIndices_;
  lvk::Holder<lvk::BufferHandle> bufBottle_;
  lvk::Holder<lvk::ShaderModuleHandle> vert_;
  lvk::Holder<lvk::ShaderModuleHandle> fragGlass_;
  lvk::Holder<lvk::ShaderModuleHandle> fragLiquid_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineGlass_;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineLiquid_;
  lvk::Holder<lvk::ShaderModuleHandle> fragSurface_[kGlassLayers];
  lvk::Holder<lvk::RenderPipelineHandle> pipelineSurface_[kGlassLayers];
};

} // namespace dawn
