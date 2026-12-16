/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "Scene.h"
#include "Sky.h"

namespace dawn {

struct GBuffer {
  lvk::Holder<lvk::TextureHandle> diffuse;
  lvk::Holder<lvk::TextureHandle> normal;
  lvk::Holder<lvk::TextureHandle> emission;
  lvk::Holder<lvk::TextureHandle> specular;
  lvk::Holder<lvk::TextureHandle> motion;
  lvk::Holder<lvk::TextureHandle> depth;
  lvk::Holder<lvk::TextureHandle> hdr;
  lvk::Holder<lvk::TextureHandle> volume;
  lvk::Holder<lvk::TextureHandle> composite;
  lvk::Holder<lvk::TextureHandle> history[2];
  static constexpr uint32_t kBloomLevels = 6;
  lvk::Holder<lvk::TextureHandle> bloomDown[kBloomLevels];
  lvk::Holder<lvk::TextureHandle> bloomUp[kBloomLevels - 1];
  lvk::Holder<lvk::BufferHandle> exposure;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t outputWidth = 0;
  uint32_t outputHeight = 0;

  static constexpr lvk::Format kDiffuse = lvk::Format_RGBA_SRGB8;
  static constexpr lvk::Format kNormal = lvk::Format_RGBA_F16;
  static constexpr lvk::Format kEmission = lvk::Format_RGBA_F16;
  static constexpr lvk::Format kSpecular = lvk::Format_RGBA_UN8;
  static constexpr lvk::Format kMotion = lvk::Format_RGBA_F16;
  static constexpr lvk::Format kDepth = lvk::Format_Z_F32;
  static constexpr lvk::Format kHDR = lvk::Format_RGBA_F16;

  bool create(lvk::IContext* ctx, uint32_t w, uint32_t h, uint32_t outW, uint32_t outH) {
    width = w;
    height = h;
    outputWidth = outW;
    outputHeight = outH;
    const auto target = [&](lvk::Format format, uint8_t usage, const char* name) {
      return ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = format,
          .dimensions = {w, h},
          .usage = usage,
          .debugName = name,
      });
    };
    const uint8_t attachment = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled;
    diffuse = target(kDiffuse, attachment, "G-buffer: diffuse");
    normal = target(kNormal, attachment, "G-buffer: normal, roughness");
    emission = target(kEmission, attachment, "G-buffer: emission");
    specular = target(kSpecular, attachment, "G-buffer: specular F0");
    motion = target(kMotion, attachment, "G-buffer: motion");
    depth = target(kDepth, attachment, "G-buffer: depth");
    hdr = target(kHDR, lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment, "HDR");
    composite = target(kHDR, lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled, "HDR with the atmosphere");
    history[0] = target(kHDR, lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled, "TAA history 0");
    history[1] = target(kHDR, lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled, "TAA history 1");
    for (uint32_t i = 0; i != kBloomLevels; i++) {
      const lvk::Dimensions size = getBloomSize(i);
      const auto bloom = [&](const char* name) {
        return ctx->createTexture({
            .type = lvk::TextureType_2D,
            .format = kHDR,
            .dimensions = size,
            .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
            .debugName = name,
        });
      };
      bloomDown[i] = bloom("Bloom down");
      if (i + 1 < kBloomLevels) {
        bloomUp[i] = bloom("Bloom up");
      }
    }
    volume = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = kHDR,
        .dimensions = {(w + 1) / 2, (h + 1) / 2},
        .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
        .debugName = "Volumetric light",
    });
    const float initial[8] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f};
    exposure = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = sizeof(initial),
        .data = initial,
        .debugName = "Buffer: exposure",
    });
    return diffuse.valid() && normal.valid() && emission.valid() && specular.valid() && motion.valid() && depth.valid() && hdr.valid() &&
           volume.valid() && composite.valid() && history[0].valid() && history[1].valid() && exposure.valid();
  }
  lvk::Dimensions getBloomSize(uint32_t level) const {
    return {std::max(outputWidth >> (level + 1), 1u), std::max(outputHeight >> (level + 1), 1u)};
  }
  lvk::Viewport getViewport() const {
    return {.width = float(width), .height = float(height)};
  }
  lvk::ScissorRect getScissor() const {
    return {.width = width, .height = height};
  }
  static lvk::Holder<lvk::RenderPipelineHandle> createPipeline(lvk::IContext* ctx,
                                                               lvk::ShaderModuleHandle vert,
                                                               lvk::ShaderModuleHandle frag,
                                                               const char* debugName) {
    return ctx->createRenderPipeline({
        .smVert = vert,
        .smFrag = frag,
        .color = {{.format = kDiffuse}, {.format = kNormal}, {.format = kEmission}, {.format = kSpecular}, {.format = kMotion}},
        .depthFormat = kDepth,
        .cullMode = lvk::CullMode_None,
        .debugName = debugName,
    });
  }
  lvk::Framebuffer framebuffer() const {
    return {.color = {{.texture = diffuse}, {.texture = normal}, {.texture = emission}, {.texture = specular}, {.texture = motion}},
            .depthStencil = {.texture = depth}};
  }
  static lvk::RenderPass renderPass() {
    return {.color = {{.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}},
                      {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 1.0f, 0.0f, 1.0f}},
                      {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}},
                      {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}},
                      {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearColor = {0.0f, 0.0f, 0.0f, 0.0f}}},
            .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f}};
  }
};

struct SkyFrame {
  vec4 sunDirection = vec4(0.0f);
  vec4 sunRadiance = vec4(0.0f);
  vec4 sunIlluminance = vec4(0.0f);
  vec4 cloudSun = vec4(0.0f);
  vec4 skySH[9] = {};
  vec4 skyConfig[3 * kSkyBands] = {};
  vec4 skyBand[kSkyBands] = {};
};

struct BodyTextures {
  uint32_t albedo[2] = {};
  uint32_t normal[2] = {};
  uint32_t material[2] = {};
  uint32_t layers[2] = {};
};

struct SkyCoverFrame {
  uint32_t texture = 0;
  float minX = 0.0f;
  float minZ = 0.0f;
  float scaleX = 0.0f;
  float scaleZ = 0.0f;
};

constexpr uint32_t kGlassLayers = 2;
constexpr uint32_t kGlassSampledTextures = 2 * kGlassLayers + 1;

struct GlassFrame {
  uint32_t texSceneDepth = 0;
  uint32_t texGlassDepth[kGlassLayers] = {};
  uint32_t texGlassReflection[kGlassLayers] = {};
  uint32_t texSunVisibility = 0;
};

struct FrameData {
  mat4 viewProj = mat4(1.0f);
  mat4 viewProjInverse = mat4(1.0f);
  mat4 viewProjUnjittered = mat4(1.0f);
  mat4 previousViewProj = mat4(1.0f);
  mat4 skyRays = mat4(1.0f);
  vec4 camera = vec4(0.0f);
  SkyFrame sky;
  float worldScale = 1.0f;
  float lampNits = 0.0f;
  float preExposure = 1.0f;
  uint32_t sampler0 = 0;
  uint32_t frameIndex = 0;
  float mipBias = 0.0f;
  BodyTextures body;
  SkyCoverFrame skyCover;
  GlassFrame glass;
  uint32_t texLampShadows = 0;
  uint32_t numShadowLamps = 0;
  uint32_t texKeyLampShadows = 0;
  uint32_t numKeyShadowLamps = 0;
};
static_assert(offsetof(FrameData, sky) == 336);
static_assert(offsetof(FrameData, worldScale) == 336 + 16 * (4 + 9 + 4 * kSkyBands));
static_assert(offsetof(FrameData, skyCover) == offsetof(FrameData, worldScale) + 56);
static_assert(offsetof(FrameData, glass) == offsetof(FrameData, skyCover) + 20);

const char* kCodeFrame = R"(
layout(std430, buffer_reference) readonly buffer Frame {
  mat4 viewProj;
  mat4 viewProjInverse;
  mat4 viewProjUnjittered;
  mat4 previousViewProj;
  mat4 skyRays;
  vec4 camera;
  vec4 sunDirection;
  vec4 sunRadiance;
  vec4 sunIlluminance;
  vec4 cloudSun;
  vec4 skySH[9];
  vec4 skyConfig[33];
  vec4 skyBand[11];
  float worldScale;
  float lampNits;
  float preExposure;
  uint sampler0;
  uint frameIndex;
  float mipBias;
  uint texBodyAlbedo0;
  uint texBodyAlbedo1;
  uint texBodyNormal0;
  uint texBodyNormal1;
  uint texBodyMaterial0;
  uint texBodyMaterial1;
  uint texBodyLayers0;
  uint texBodyLayers1;
  uint texSkyCover;
  float skyCoverMinX;
  float skyCoverMinZ;
  float skyCoverScaleX;
  float skyCoverScaleZ;
  uint texSceneDepth;
  uint texGlassDepth0;
  uint texGlassDepth1;
  uint texGlassReflection0;
  uint texGlassReflection1;
  uint texSunVisibility;
  uint texLampShadows;
  uint numShadowLamps;
  uint texKeyLampShadows;
  uint numKeyShadowLamps;
};

vec3 getSkyRay(Frame frame, vec2 ndc) {
  vec4 p = frame.skyRays * vec4(ndc, 0.0, 1.0);
  return normalize(p.xyz / p.w);
}
)";

const char* kCodeColor = R"(
float luminance(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 srgbToLinear(vec3 c) {
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec3 linearToSrgb(vec3 c) {
  return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}
)";

const char* kCodeGBufferFormat = R"(
const float kShadingDefault = 0.0;
const float kShadingRough = 0.25;
const float kShadingLayered = 0.5;
const float kShadingSkin = 1.0;

bool isShading(float encoded, float model) {
  return abs(encoded - model) < 0.125;
}
)";

const char* kCodeGBufferOut = R"(
layout (location=0) out vec4 out_Diffuse;
layout (location=1) out vec4 out_Normal;
layout (location=2) out vec4 out_Emission;
layout (location=3) out vec4 out_Specular;
layout (location=4) out vec4 out_Motion;

vec2 g_Motion = vec2(0.0);
float g_PreviousDepth = 0.0;

vec4 textureMaterial(uint textureId, uint samplerId, vec2 uv, float bias) {
  return texture(nonuniformEXT(sampler2D(kTextures2D[textureId], kSamplers[samplerId])), uv, bias);
}
float g_Wetness = 0.0;
float g_Occlusion = 1.0;
float g_Shading = kShadingDefault;
vec4 g_Layers = vec4(0.0);

vec3 getMappedNormal(vec3 ng, vec3 position, vec2 uv, vec3 tangentNormal) {
  vec3 dp1 = dFdx(position);
  vec3 dp2 = dFdy(position);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, ng);
  vec3 dp1perp = cross(ng, dp1);
  vec3 t = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 b = dp2perp * duv1.y + dp1perp * duv2.y;
  float scale = max(dot(t, t), dot(b, b));
  return scale > 0.0 ? normalize(mat3(t * inversesqrt(scale), b * inversesqrt(scale), ng) * tangentNormal) : ng;
}

void setMotion(vec4 clip, vec4 previousClip) {
  g_Motion = (clip.xy / clip.w - previousClip.xy / previousClip.w) * vec2(0.5, -0.5) + vec2(1e-7, 0.0);
  g_PreviousDepth = previousClip.w;
}

void writeGBuffer(vec3 diffuse, vec3 n, float roughness, vec3 f0, vec3 emission) {
  out_Diffuse = vec4(clamp(diffuse, 0.0, 1.0), g_Occlusion);
  out_Normal = vec4(normalize(n), clamp(roughness, 0.03, 1.0));
  out_Emission = g_Shading == kShadingLayered ? g_Layers : vec4(emission, g_Wetness);
  out_Specular = vec4(clamp(f0, 0.0, 1.0), g_Shading);
  out_Motion = vec4(g_Motion, g_PreviousDepth, 0.0);
}
)";

#define DAWN_BINDLESS_GLSL \
  R"(
#if defined(RAY_TRACING_PIPELINE)
#define DISPATCH_ID gl_LaunchIDEXT
#define DISPATCH_GROUP_SIZE
#else
#define DISPATCH_ID gl_GlobalInvocationID
#define DISPATCH_GROUP_SIZE layout (local_size_x = 8, local_size_y = 8) in;
#endif
layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2) writeonly uniform image2D kTextures2DInOut[];
layout (set = 0, binding = 4) uniform accelerationStructureEXT kTLAS[];

vec4 textureBindless2DLod(uint textureid, uint samplerid, vec2 uv, float lod) {
  return textureLod(sampler2D(kTextures2D[nonuniformEXT(textureid)], kSamplers[nonuniformEXT(samplerid)]), uv, lod);
}

float pixelHash(uvec2 p, uint frame) {
  uint v = p.x * 1973u + p.y * 9277u + frame * 26699u;
  v = (v ^ 61u) ^ (v >> 16u);
  v *= 9u;
  v ^= v >> 4u;
  v *= 0x27d4eb2du;
  v ^= v >> 15u;
  return float(v) * (1.0 / 4294967296.0);
}

vec2 pixelHash2(uvec2 p, uint frame) {
  uvec3 v = uvec3(p, frame) * uvec3(1664525u, 1013904223u, 2654435769u);
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  return vec2(v.xy) * (1.0 / 4294967296.0);
}
)"

const char* kCodeComputeBindless = "#extension GL_EXT_ray_query : require\n" DAWN_BINDLESS_GLSL;

const char* kCodeRayTracingBindless = R"(#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define RAY_TRACING_PIPELINE
)" DAWN_BINDLESS_GLSL;

const char* kCodeSkyGLSL = R"(
const float kPi = 3.14159265;
const float kSolarRadius = 0.51 * kPi / 180.0 / 2.0;

vec3 skyRadiance(Frame f, vec3 d) {
  float cosTheta = max(d.y, 0.0);
  vec3 toSun = normalize(vec3(f.sunDirection.x, max(f.sunDirection.y, 0.0), f.sunDirection.z));
  float gamma = acos(clamp(dot(vec3(d.x, cosTheta, d.z), toSun), -1.0, 1.0));
  float cosGamma = cos(gamma);
  float rayM = cosGamma * cosGamma;
  float zenith = sqrt(cosTheta);
  vec3 rgb = vec3(0.0);
  for (int b = 0; b != 11; b++) {
    vec4 c0 = f.skyConfig[3 * b + 0];
    vec4 c1 = f.skyConfig[3 * b + 1];
    vec4 c2 = f.skyConfig[3 * b + 2];
    float g = c2.x;
    float mieM = (1.0 + rayM) / pow(1.0 + g * g - 2.0 * g * cosGamma, 1.5);
    float value = (1.0 + c0.x * exp(c0.y / (cosTheta + 0.01))) * (c0.z + c0.w * exp(c1.x * gamma) + c1.y * rayM + c1.z * mieM + c1.w * zenith);
    rgb += value * f.skyBand[b].rgb;
  }
  return max(rgb, vec3(0.0)) * f.sunDirection.w;
}

vec3 skyWithSun(Frame f, vec3 d) {
  vec3 sky = d.y > 0.0 ? skyRadiance(f, d) : vec3(0.0);
  vec3 c = cross(d, f.sunDirection.xyz);
  float s = sin(kSolarRadius);
  if (dot(d, f.sunDirection.xyz) > 0.0 && dot(c, c) < s * s) {
    float mu = sqrt(max(0.0, 1.0 - dot(c, c) / (s * s)));
    sky += f.sunRadiance.rgb * (0.397 + 0.503 * mu + 0.1 * mu * mu);
  }
  return sky;
}

vec3 skyIrradiance(Frame f, vec3 n) {
  vec3 e = f.skySH[0].rgb * 0.282095 + f.skySH[1].rgb * (0.488603 * n.y) + f.skySH[2].rgb * (0.488603 * n.z) +
           f.skySH[3].rgb * (0.488603 * n.x) + f.skySH[4].rgb * (1.092548 * n.x * n.y) + f.skySH[5].rgb * (1.092548 * n.y * n.z) +
           f.skySH[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) + f.skySH[7].rgb * (1.092548 * n.x * n.z) +
           f.skySH[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
  return max(e, vec3(0.0));
}
)";

constexpr uint32_t kBodyTriangleBase = 1u << 23;

const char* kCodeTraceGLSL = R"(
struct RayHit {
  uint triangle;
  float t;
  vec2 bc;
  vec3 albedo;
};

const float kAlbedoLod = 3.0;
const uint kBodyTriangleBase = 8388608u;
const uint kBodyMaterial = 0xFFFFu;
const uint kHeroMask = 2u;
const vec3 kBodyAlbedo = vec3(0.2, 0.17, 0.14);

vec3 decodeOctahedral(uint packed) {
  vec2 e = (vec2(float(packed & 0xffu), float((packed >> 8) & 0xffu)) - 127.5) / 127.5;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) {
    n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  }
  return normalize(n);
}

void triangleAt(uint triangle, vec2 bc, out vec2 uv, out vec3 normal, out uint material) {
  if (triangle >= kBodyTriangleBase) {
    uv = vec2(0.0);
    normal = vec3(0.0);
    material = kBodyMaterial;
    return;
  }
  Vertex v0 = pc.vertices.v[pc.indices.i[3 * triangle + 0]];
  Vertex v1 = pc.vertices.v[pc.indices.i[3 * triangle + 1]];
  Vertex v2 = pc.vertices.v[pc.indices.i[3 * triangle + 2]];
  vec3 w = vec3(1.0 - bc.x - bc.y, bc.x, bc.y);
  uv = unpackHalf2x16(v0.uv) * w.x + unpackHalf2x16(v1.uv) * w.y + unpackHalf2x16(v2.uv) * w.z;
  normal = decodeOctahedral(v0.normalAndMaterial & 0xFFFFu) * w.x + decodeOctahedral(v1.normalAndMaterial & 0xFFFFu) * w.y +
           decodeOctahedral(v2.normalAndMaterial & 0xFFFFu) * w.z;
  material = v0.normalAndMaterial >> 16;
}

vec3 gridAlbedo(uint material, vec2 uv) {
  if (material == kBodyMaterial) {
    return kBodyAlbedo;
  }
  Material m = pc.materials.m[material];
  SceneMaterial p = pc.params.m[material];
  vec3 base = min(srgbToLinear(textureBindless2DLod(m.texDiffuse, pc.frame.sampler0, uv, kAlbedoLod).rgb) * m.diffuse.rgb, vec3(1.0));
  if (p.model == 1u) {
    return base * 0.921 / (2.25 * (1.0 - base * 0.921 * 0.2)) * 0.92;
  }
  if (p.model == 2u) {
    return (dot(p.f0.rgb, vec3(1.0)) > 0.0 ? p.f0.rgb : base) * 0.5;
  }
  if (p.model == 3u) {
    return vec3(0.0);
  }
  return base * 0.9;
}

vec3 triangleAlbedo(uint triangle, vec2 bc) {
  vec2 uv;
  vec3 normal;
  uint material;
  triangleAt(triangle, bc, uv, normal, material);
  return gridAlbedo(material, uv);
}

bool isOpaqueAt(uint t, vec2 bc) {
  if (t >= kBodyTriangleBase) {
    return true;
  }
  Vertex v0 = pc.vertices.v[pc.indices.i[3 * t + 0]];
  uint material = v0.normalAndMaterial >> 16;
  SceneMaterial p = pc.params.m[material];
  if (p.f0.w > 0.5 || dot(p.emission.rgb, vec3(1.0)) > 0.0) {
    return false;
  }
  if (p.isAlphaTested == 0u) {
    return true;
  }
  Vertex v1 = pc.vertices.v[pc.indices.i[3 * t + 1]];
  Vertex v2 = pc.vertices.v[pc.indices.i[3 * t + 2]];
  vec2 uv = unpackHalf2x16(v0.uv) * (1.0 - bc.x - bc.y) + unpackHalf2x16(v1.uv) * bc.x + unpackHalf2x16(v2.uv) * bc.y;
  Material m = pc.materials.m[material];
  if (m.texAlpha != 0u) {
    return textureBindless2DLod(m.texAlpha, pc.frame.sampler0, uv, 0.0).r >= 0.5;
  }
  return textureBindless2DLod(m.texDiffuse, pc.frame.sampler0, uv, 0.0).a >= 0.5;
}

#if defined(RAY_TRACING_HIT)
#elif defined(RAY_TRACING_PIPELINE)
layout(location = 0) rayPayloadEXT RayHit g_RayHit;

float traceVisibilityMasked(vec3 origin, vec3 dir, float tmax, uint mask) {
  g_RayHit = RayHit(0u, 0.0, vec2(0.0), vec3(0.0));
  traceRayEXT(kTLAS[pc.tlas], gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, mask, 0, 0, 0, origin, 0.0, dir, tmax, 0);
  return g_RayHit.t < 0.0 ? 1.0 : 0.0;
}

float traceVisibility(vec3 origin, vec3 dir, float tmax) {
  return traceVisibilityMasked(origin, dir, tmax, 0xFFu);
}

bool traceOpaque(vec3 origin, vec3 dir, float tMax, uint rayFlags, out uint triangle, out vec2 bc, out float t) {
  g_RayHit = RayHit(0u, -1.0, vec2(0.0), vec3(0.0));
  traceRayEXT(kTLAS[pc.tlas], rayFlags, 0xFF, 0, 0, 0, origin, 0.0, dir, tMax, 0);
  triangle = g_RayHit.triangle;
  bc = g_RayHit.bc;
  t = g_RayHit.t;
  return t >= 0.0;
}
#else
bool isCandidateOpaque(rayQueryEXT rq) {
  return isOpaqueAt(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
                    rayQueryGetIntersectionBarycentricsEXT(rq, false));
}

float traceVisibilityMasked(vec3 origin, vec3 dir, float tmax, uint mask) {
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, kTLAS[pc.tlas], gl_RayFlagsTerminateOnFirstHitEXT, mask, origin, 0.0, dir, tmax);
  while (rayQueryProceedEXT(rq)) {
    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT && isCandidateOpaque(rq)) {
      rayQueryConfirmIntersectionEXT(rq);
    }
  }
  return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}

float traceVisibility(vec3 origin, vec3 dir, float tmax) {
  return traceVisibilityMasked(origin, dir, tmax, 0xFFu);
}

bool traceOpaque(vec3 origin, vec3 dir, float tMax, uint rayFlags, out uint triangle, out vec2 bc, out float t) {
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, kTLAS[pc.tlas], rayFlags, 0xFF, origin, 0.0, dir, tMax);
  while (rayQueryProceedEXT(rq)) {
    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT && isCandidateOpaque(rq)) {
      rayQueryConfirmIntersectionEXT(rq);
    }
  }
  if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
    return false;
  }
  triangle = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true) + rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
  bc = rayQueryGetIntersectionBarycentricsEXT(rq, true);
  t = rayQueryGetIntersectionTEXT(rq, true);
  return true;
}
#endif
)";

const char* kCodeLamps = R"(
struct Lamp {
  vec3 position;
  float radius;
  vec3 radiance;
  float range;
};

layout(std430, buffer_reference) readonly buffer Lamps {
  Lamp l[];
};

vec3 lampHighlights(Lamps lamps, uint numLamps, vec3 position, vec3 n, vec3 v, float roughness, float f0) {
  vec3 sum = vec3(0.0);
  float nDotV = max(dot(n, v), 1e-3);
  for (uint i = 0u; i != numLamps; i++) {
    Lamp lamp = lamps.l[i];
    vec3 toLamp = lamp.position - position;
    float d2 = max(dot(toLamp, toLamp), lamp.radius * lamp.radius);
    if (d2 > lamp.range * lamp.range) {
      continue;
    }
    float d = sqrt(d2);
    vec3 l = toLamp / d;
    float nDotL = dot(n, l);
    if (nDotL <= 0.0) {
      continue;
    }
    float sinAlpha = min(lamp.radius / d, 1.0);
    float a = clamp(roughness * roughness + sinAlpha * 0.5, 1e-3, 1.0);
    vec3 h = normalize(l + v);
    float nDotH = max(dot(n, h), 0.0);
    float a2 = a * a;
    float t = nDotH * nDotH * (a2 - 1.0) + 1.0;
    float ndf = a2 / (kPi * t * t);
    float k = a * 0.5;
    float visibility = 0.25 / ((nDotL * (1.0 - k) + k) * (nDotV * (1.0 - k) + k));
    float fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    sum += lamp.radiance * (kPi * sinAlpha * sinAlpha * nDotL) * ndf * visibility * fresnel;
  }
  return sum;
}
)";

inline SkyFrame getSkyFrame(const SkyModel& sky, const vec3& cloudSun) {
  SkyFrame f = {
      .sunDirection = vec4(sky.sunDirection, sky.twilight),
      .sunRadiance = vec4(sky.sunRadiance, 0.0f),
      .sunIlluminance = vec4(sky.sunIlluminance, 0.0f),
      .cloudSun = vec4(cloudSun, 0.0f),
  };
  for (uint32_t i = 0; i != 9; i++) {
    f.skySH[i] = vec4(sky.irradianceSH[i], 0.0f);
  }
  for (uint32_t b = 0; b != kSkyBands; b++) {
    const float* c = sky.configs[b];
    f.skyConfig[3 * b + 0] = vec4(c[0], c[1], c[2], c[3]);
    f.skyConfig[3 * b + 1] = vec4(c[4], c[5], c[6], c[7]);
    f.skyConfig[3 * b + 2] = vec4(c[8], 0.0f, 0.0f, 0.0f);
    f.skyBand[b] = vec4(sky.skyBandRgb[b], 0.0f);
  }
  return f;
}

} // namespace dawn
