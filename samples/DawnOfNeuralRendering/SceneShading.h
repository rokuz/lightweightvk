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
#include "Puddles.h"
#include "Scene.h"

namespace dawn {

struct ScenePushConstants {
  uint64_t frame = 0;
  uint64_t vertices = 0;
  uint64_t materials = 0;
  uint64_t params = 0;
  uint64_t bulbs = 0;
  uint64_t ripples = 0;
};

const char* kCodeScenePush = R"(
layout(std430, buffer_reference) readonly buffer Bulbs {
  vec4 palette[6];
  uint colors[];
};

layout(push_constant) uniform PushConstants {
  Frame frame;
  Vertices vertices;
  Materials materials;
  SceneMaterials params;
  Bulbs bulbs;
  Ripples ripples;
} pc;
)";

const char* kCodeSceneVS = R"(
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

const char* kCodeSceneFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec2 v_UV;
layout (location=2) in vec3 v_World;
layout (location=3) flat in uint v_Material;

const uint kModelObj = 0u;
const uint kModelCoatedDiffuse = 1u;
const uint kModelCoatedConductor = 2u;
const uint kModelDielectric = 3u;
const uint kModelPlainDielectric = 4u;
const uint kModelRoughDielectric = 5u;
const float kCoatEta = 1.5;
const float kCoatInternal = 0.2;
const float kCoatDiffuseScale = 0.921;
const float kMinDielectricF0 = 0.04;
const float kMinGlossRoughness = 0.25;
const float kNormalMapGreen = 1.0;
const float kNormalMapStrength = 1.0;
const float kLinearizedFlat = 0.35;
const float kAverageLod = 16.0;
const float kWetDarkening = 0.55;
const float kWetRoughness = 0.07;
const float kWetCavity = 0.75;
const float kWetMaskLod = 3.0;
const float kRoughnessVariation = 0.6;
const float kMinRoughnessScale = 0.7;
const float kMaxRoughnessScale = 1.4;
const float kDampRoughness = 0.3;
const float kPuddleEdge = 0.03;
const float kPuddleMargin = 0.06;
const float kPuddleMarginWetness = 0.7;
const float kPuddleCavity = 0.2;
const float kPuddleDarkening = 0.25;
const float kPuddleRoughness = 0.02;
const float kPuddleMinUp = 0.9;
const float kPuddleCoverShift = 1.0;
const float kCavityFineLod = 1.0;
const float kCavityCoarseLod = 4.0;
const float kCavityStrength = 0.6;

void main() {
  Material m = pc.materials.m[v_Material];
  SceneMaterial p = pc.params.m[v_Material];
  vec4 texel = textureMaterial(m.texDiffuse, pc.frame.sampler0, v_UV, pc.frame.mipBias);
  vec4 albedo = vec4(srgbToLinear(texel.rgb) * m.diffuse.rgb, texel.a);
  if (p.isAlphaTested != 0u) {
    float alpha = m.texAlpha != 0u ? textureBindless2D(m.texAlpha, pc.frame.sampler0, v_UV).r : albedo.a;
    if (alpha < 0.5) {
      discard;
    }
  }
  vec3 emission = p.emission.rgb * pc.frame.lampNits;
  if (p.emission.w > 1.5) {
    uint color = (pc.bulbs.colors[uint(gl_PrimitiveID) >> 2u] >> (8u * (uint(gl_PrimitiveID) & 3u))) & 0xFFu;
    vec3 texel = m.texEmissive != 0u ? srgbToLinear(textureBindless2D(m.texEmissive, pc.frame.sampler0, v_UV).rgb) : vec3(1.0);
    emission *= (color != 0u ? pc.bulbs.palette[color - 1u].rgb : vec3(1.0)) * max(texel.r, max(texel.g, texel.b));
  } else if (p.emission.w > 0.0 && m.texEmissive != 0u) {
    emission *= srgbToLinear(textureBindless2D(m.texEmissive, pc.frame.sampler0, v_UV).rgb);
  }
  vec3 base = min(albedo.rgb, vec3(1.0));
  vec3 diffuse = base;
  vec3 f0 = vec3(0.04);
  float roughness = p.roughness;
  if (p.model == kModelCoatedDiffuse) {
    diffuse = base * kCoatDiffuseScale / (kCoatEta * kCoatEta * (1.0 - base * kCoatDiffuseScale * kCoatInternal)) * 0.92;
  } else if (p.model == kModelCoatedConductor) {
    f0 = max(dot(p.f0.rgb, vec3(1.0)) > 0.0 ? p.f0.rgb : base, vec3(0.02));
    diffuse = vec3(0.0);
  } else if (p.model == kModelPlainDielectric || p.model == kModelRoughDielectric) {
    diffuse = base;
  } else if (p.model == kModelDielectric) {
    diffuse = base * 0.03;
  } else if (p.model == kModelObj && m.texSpecular != 0u) {
    vec4 spec = textureMaterial(m.texSpecular, pc.frame.sampler0, v_UV, pc.frame.mipBias);
    f0 = max(srgbToLinear(spec.rgb), vec3(kMinDielectricF0));
    roughness = max(1.0 - spec.a, kMinGlossRoughness);
    float maxF0 = max(f0.r, max(f0.g, f0.b));
    diffuse = base * (1.0 - maxF0);
  }
  if (p.sheen > 0.0 || p.transmission > 0.0 || p.coat > 0.0) {
    g_Shading = kShadingLayered;
    g_Layers = vec4(p.sheen, p.sheenRoughness, p.transmission, p.coat);
  }
  if (p.model == kModelPlainDielectric || p.model == kModelCoatedConductor) {
    vec3 average = textureBindless2DLod(m.texDiffuse, pc.frame.sampler0, v_UV, kAverageLod).rgb;
    vec3 local = textureBindless2DLod(m.texDiffuse, pc.frame.sampler0, v_UV, kWetMaskLod).rgb;
    float ratio = luminance(local) / max(luminance(average), 1e-3);
    roughness = clamp(roughness * clamp(1.0 + kRoughnessVariation * (1.0 - ratio), kMinRoughnessScale, kMaxRoughnessScale), 0.03, 1.0);
  }
  float cavity = 0.0;
  if (p.wetness > 0.0) {
    vec3 average = textureBindless2DLod(m.texDiffuse, pc.frame.sampler0, v_UV, kAverageLod).rgb;
    vec3 local = textureBindless2DLod(m.texDiffuse, pc.frame.sampler0, v_UV, kWetMaskLod).rgb;
    float ratio = luminance(local) / max(luminance(average), 1e-3);
    cavity = 1.0 - ratio;
    float wet = clamp(p.wetness * (1.0 + kWetCavity * cavity), 0.0, 1.0);
    diffuse *= mix(1.0, kWetDarkening, wet);
    roughness = mix(roughness, kDampRoughness, wet);
    f0 = max(f0, vec3(0.02));
    g_Wetness = wet;
  }
  vec3 vertexNormal = normalize(v_Normal);
  vec3 ng = gl_FrontFacing ? vertexNormal : -vertexNormal;
  vec3 n = ng;
  float cavityOcclusion = 1.0;
  if (m.texNormal != 0u) {
    vec3 encoded = textureMaterial(m.texNormal, pc.frame.sampler0, v_UV, pc.frame.mipBias).xyz;
    vec3 average = textureBindless2DLod(m.texNormal, pc.frame.sampler0, v_UV, kAverageLod).xyz;
    bool isLinearized = average.x < kLinearizedFlat && average.y < kLinearizedFlat;
    vec3 tangentNormal = (isLinearized ? linearToSrgb(encoded) : encoded) * 2.0 - 1.0;
    tangentNormal.y *= kNormalMapGreen;
    tangentNormal.xy *= kNormalMapStrength;
    n = getMappedNormal(ng, v_World, v_UV, normalize(tangentNormal));
    if (p.model == kModelPlainDielectric || p.model == kModelRoughDielectric) {
      float fine = luminance(textureMaterial(m.texDiffuse, pc.frame.sampler0, v_UV, pc.frame.mipBias + kCavityFineLod).rgb);
      float coarse = luminance(textureMaterial(m.texDiffuse, pc.frame.sampler0, v_UV, pc.frame.mipBias + kCavityCoarseLod).rgb);
      cavityOcclusion = 1.0 - kCavityStrength * clamp(1.0 - fine / max(coarse, 1e-3), 0.0, 1.0);
    }
  }
  float puddleShare = 0.0;
  float skyOpen = p.wetness > 0.0 && ng.y > kPuddleMinUp ? getSkyOpenness(pc.frame, v_World) : 0.0;
  if (skyOpen > 0.0) {
    float field = puddleField(v_World.xz * kPuddleScale) + kPuddleCavity * cavity - kPuddleCoverShift * (1.0 - skyOpen);
    float puddle = smoothstep(kPuddleLevel, kPuddleLevel + kPuddleEdge, field);
    float margin = smoothstep(kPuddleLevel - kPuddleMargin, kPuddleLevel, field);
    diffuse *= mix(1.0, kPuddleDarkening, max(puddle, kPuddleMarginWetness * margin));
    roughness = mix(mix(roughness, kWetRoughness, kPuddleMarginWetness * margin), kPuddleRoughness, puddle);
    g_Wetness = max(g_Wetness, max(puddle, kPuddleMarginWetness * margin));
    n = normalize(mix(n, ng, puddle));
    puddleShare = puddle;
  }
  n = normalize(mix(n, ng, g_Wetness * g_Wetness));
  if (puddleShare > 0.0) {
    vec2 ripple = rippleSlope(pc.ripples, v_World.xz);
    n = normalize(n + puddleShare * vec3(-ripple.x, 0.0, -ripple.y));
  }
  if (p.model == kModelRoughDielectric) {
    g_Shading = kShadingRough;
    f0 = g_Wetness > 0.0 ? f0 : vec3(0.0);
  }
  g_Occlusion = mix(cavityOcclusion, 1.0, g_Wetness);
  writeGBuffer(diffuse, n, roughness, f0, emission);
}
)";
class SceneShading {
 public:
  bool create(lvk::IContext* ctx) {
    const std::string prefix = std::string(kCodeColor) + kCodeSceneCommon + kCodeFrame + kCodePuddleGLSL + kCodeScenePush;
    const std::string sourceVS = prefix + kCodeSceneVS;
    const std::string sourceFS = prefix + kCodeSkyCoverGLSL + kCodeRippleGLSL + kCodeGBufferFormat + kCodeGBufferOut + kCodeSceneFS;
    vert_ = ctx->createShaderModule({sourceVS.c_str(), lvk::Stage_Vert, "Shader Module: scene (vert)"});
    frag_ = ctx->createShaderModule({sourceFS.c_str(), lvk::Stage_Frag, "Shader Module: scene (frag)"});
    pipeline_ = GBuffer::createPipeline(ctx, vert_, frag_, "Pipeline: scene");
    return pipeline_.valid();
  }

  void draw(lvk::IContext* ctx, lvk::ICommandBuffer& buf, const BistroWorld& world, lvk::BufferHandle frame, lvk::BufferHandle ripples) {
    buf.cmdBindRenderPipeline(pipeline_);
    buf.cmdPushConstants(ScenePushConstants{
        .frame = ctx->gpuAddress(frame),
        .vertices = ctx->gpuAddress(world.vertices),
        .materials = ctx->gpuAddress(world.materials),
        .params = ctx->gpuAddress(world.sceneMaterials),
        .bulbs = ctx->gpuAddress(world.bulbBuffer),
        .ripples = ctx->gpuAddress(ripples),
    });
    buf.cmdBindIndexBuffer(world.indices, lvk::IndexFormat_UI32);
    buf.cmdDrawIndexed(world.firstTransparentTriangle * 3);
  }

 private:
  lvk::Holder<lvk::ShaderModuleHandle> vert_;
  lvk::Holder<lvk::ShaderModuleHandle> frag_;
  lvk::Holder<lvk::RenderPipelineHandle> pipeline_;
};

} // namespace dawn
