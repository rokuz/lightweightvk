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

constexpr lvk::Format kGlassNormalFormat = lvk::Format_RGBA_F16;

const char* kCodeGlassSurfaceFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=GLASS_WORLD_LOCATION) in vec3 v_World;

layout (location=0) out vec4 out_Normal;

const float kGlassLayerGap = 1e-6;

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  if (gl_FragCoord.z >= texelFetch(kTextures2D[pc.frame.texSceneDepth], px, 0).r) {
    discard;
  }
#if GLASS_LAYER == 1
  if (gl_FragCoord.z <= texelFetch(kTextures2D[pc.frame.texGlassDepth0], px, 0).r + kGlassLayerGap) {
    discard;
  }
#endif
  vec3 n = normalize(v_Normal);
  out_Normal = vec4(gl_FrontFacing ? n : -n, 1.0);
}
)";

const char* kCodeGlassTraced = R"(
const float kGlassDepthTolerance = 1e-6;
const float kGlassSkyHit = 2.0;

bool getTracedGlass(out vec3 reflection, out float sunVisible, out bool isSkyHit) {
  ivec2 px = ivec2(gl_FragCoord.xy);
  bool isFirst = abs(gl_FragCoord.z - texelFetch(kTextures2D[pc.frame.texGlassDepth0], px, 0).r) <= kGlassDepthTolerance;
  if (!isFirst && abs(gl_FragCoord.z - texelFetch(kTextures2D[pc.frame.texGlassDepth1], px, 0).r) > kGlassDepthTolerance) {
    return false;
  }
  vec4 traced = texelFetch(kTextures2D[isFirst ? pc.frame.texGlassReflection0 : pc.frame.texGlassReflection1], px, 0);
  reflection = traced.rgb;
  isSkyHit = traced.a >= kGlassSkyHit;
  sunVisible = traced.a - (isSkyHit ? kGlassSkyHit : 0.0);
  return true;
}

float getGlassSunFallback() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  bool isSky = texelFetch(kTextures2D[pc.frame.texSceneDepth], px, 0).r >= 1.0;
  return isSky ? 1.0 : texelFetch(kTextures2D[pc.frame.texSunVisibility], px, 0).r;
}

vec3 getGlassFallback(vec3 world, vec3 n, vec3 r) {
  vec3 irradianceR;
  float pending;
  float missing;
  nlgIrradiance2(world, n, r, n, kNoLookupLimit, kNoLookupLimit, irradianceR, pending, missing);
  vec3 skyR = skyIrradiance(pc.frame, r);
  float occlusion = mix(clamp(luminance(irradianceR) / max(luminance(skyR), 1e-6), 0.0, 1.0), 1.0, max(pending, missing));
  vec3 radiance = skyRadiance(pc.frame, normalize(vec3(r.x, abs(r.y), r.z))) * occlusion;
  float nearest = 1e30;
  for (uint i = 0u; i != pc.numLamps; i++) {
    Lamp lamp = pc.lamps.l[i];
    vec3 toLamp = lamp.position - world;
    float along = dot(toLamp, r);
    float miss = dot(toLamp, toLamp) - along * along;
    if (along > 0.0 && miss < lamp.radius * lamp.radius && along < nearest) {
      nearest = along;
      radiance = lamp.radiance;
    }
  }
  return radiance;
}
)";

struct GlassReflectionPushConstants {
  SceneRefs scene;
  uint32_t texDepth = 0;
  uint32_t texNormal = 0;
  uint32_t texOut = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};
static_assert(offsetof(GlassReflectionPushConstants, texDepth) == 64);

const char* kCodeGlassReflectionPush = R"(
DISPATCH_GROUP_SIZE

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  uint texDepth;
  uint texNormal;
  uint texOut;
  uint width;
  uint height;
} pc;
)";

const char* kCodeGlassReflectionBody = R"(
const float kGlassRayOffset = 0.02;
const float kGlassSkyHit = 2.0;

void main() {
  uvec2 px = DISPATCH_ID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  float depth = texelFetch(kTextures2D[pc.texDepth], ivec2(px), 0).r;
  if (depth >= 1.0) {
    return;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec4 h = pc.frame.viewProjInverse * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  vec3 world = h.xyz / h.w;
  vec3 n = texelFetch(kTextures2D[pc.texNormal], ivec2(px), 0).xyz;
  vec3 v = normalize(pc.frame.camera.xyz - world);
  vec3 r = reflect(-v, n);
  vec3 origin = world + n * kGlassRayOffset;
  float hitDistance;
  vec3 reflection = traceReflection(origin, r, true, tea(px.y * pc.width + px.x, pc.frame.frameIndex), hitDistance);
  vec3 l = pc.frame.sunDirection.xyz;
  float sunVisible = pc.frame.sunIlluminance.g > 0.0 && dot(n, l) > 0.0 ? traceVisibility(origin, l, 1000.0) : 0.0;
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(reflection, sunVisible + (hitDistance > 1e29 ? kGlassSkyHit : 0.0)));
}
)";

class GlassReflections {
 public:
  bool create(lvk::IContext* ctx, const SceneRayTracing& rt, const LightGrid& grid, uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    bool isValid = true;
    for (uint32_t i = 0; i != kGlassLayers; i++) {
      texDepth_[i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = GBuffer::kDepth,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .debugName = "Glass: depth",
      });
      texNormal_[i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = kGlassNormalFormat,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
          .debugName = "Glass: normal",
      });
      texReflection_[i] = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_F16,
          .dimensions = {width, height},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = "Glass: traced reflection",
      });
      isValid = isValid && texDepth_[i].valid() && texNormal_[i].valid() && texReflection_[i].valid();
    }
    return isValid && pass_.create(ctx,
                                   rt,
                                   grid,
                                   std::string(kCodeGlassReflectionPush) + kCodeTraceGLSL + kCodeGridProbes + kCodeGridTrace +
                                       kCodeGlassReflectionBody,
                                   "Pipeline: glass reflections");
  }

  void beginSurfaces(lvk::ICommandBuffer& buf, lvk::TextureHandle sceneDepth, uint32_t layer) {
    lvk::TextureHandle inputs[] = {sceneDepth, texDepth_[0]};
    buf.cmdBeginRendering(
        lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
                        .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}},
        lvk::Framebuffer{.color = {{.texture = texNormal_[layer]}}, .depthStencil = {.texture = texDepth_[layer]}},
        {.sampledImages = {inputs, layer ? 2u : 1u}});
    buf.cmdBindViewport({.width = float(width_), .height = float(height_)});
    buf.cmdBindScissorRect({.width = width_, .height = height_});
    buf.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
  }

  void endSurfaces(lvk::ICommandBuffer& buf) {
    buf.cmdEndRendering();
  }

  void trace(lvk::ICommandBuffer& buf, const SceneRefs& scene, lvk::BufferHandle probes) const {
    for (uint32_t i = 0; i != kGlassLayers; i++) {
      pass_.record(buf,
                   GlassReflectionPushConstants{
                       .scene = scene,
                       .texDepth = texDepth_[i].index(),
                       .texNormal = texNormal_[i].index(),
                       .texOut = texReflection_[i].index(),
                       .width = width_,
                       .height = height_,
                   },
                   width_,
                   height_,
                   {.sampledImages = {texDepth_[i], texNormal_[i]}, .storageImages = {texReflection_[i]}, .buffers = {probes}});
    }
  }

  GlassFrame getFrame(lvk::TextureHandle sceneDepth, lvk::TextureHandle sunVisibility) const {
    return {
        .texSceneDepth = sceneDepth.index(),
        .texGlassDepth = {texDepth_[0].index(), texDepth_[1].index()},
        .texGlassReflection = {texReflection_[0].index(), texReflection_[1].index()},
        .texSunVisibility = sunVisibility.index(),
    };
  }
  void getSampledTextures(lvk::TextureHandle sunVisibility, lvk::TextureHandle* out) const {
    for (uint32_t i = 0; i != kGlassLayers; i++) {
      out[2 * i] = texDepth_[i];
      out[2 * i + 1] = texReflection_[i];
    }
    out[2 * kGlassLayers] = sunVisibility;
  }

 private:
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  TracedPass pass_;
  lvk::Holder<lvk::TextureHandle> texDepth_[kGlassLayers];
  lvk::Holder<lvk::TextureHandle> texNormal_[kGlassLayers];
  lvk::Holder<lvk::TextureHandle> texReflection_[kGlassLayers];
};

inline lvk::Holder<lvk::RenderPipelineHandle> createGlassSurfacePipeline(lvk::IContext* ctx,
                                                                         lvk::ShaderModuleHandle vert,
                                                                         const std::string& prefix,
                                                                         uint32_t worldLocation,
                                                                         uint32_t layer,
                                                                         lvk::Holder<lvk::ShaderModuleHandle>& outFrag,
                                                                         const char* debugName) {
  const std::string source = prefix + "#define GLASS_WORLD_LOCATION " + std::to_string(worldLocation) + "\n#define GLASS_LAYER " +
                             std::to_string(layer) + "\n" + kCodeGlassSurfaceFS;
  outFrag = ctx->createShaderModule({source.c_str(), lvk::Stage_Frag, debugName});
  return ctx->createRenderPipeline({
      .smVert = vert,
      .smFrag = outFrag,
      .color = {{.format = kGlassNormalFormat}},
      .depthFormat = GBuffer::kDepth,
      .cullMode = lvk::CullMode_None,
      .debugName = debugName,
  });
}

} // namespace dawn
