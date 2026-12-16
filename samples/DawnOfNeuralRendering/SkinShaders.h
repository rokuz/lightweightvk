/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "../Bistro.h"

namespace dawn::skin {

// clang-format off

const char* kCodeFullscreenPushConstants = R"(
layout(push_constant) uniform constants {
  vec2 clipRotation;
  Frame frame;
} pc;
)";

const char* kCodeSurfacePushConstants = R"(
layout(push_constant) uniform constants {
  Frame frame;
  uint material;
  uint firstPrimitive;
} pc;

const uint kPrimitive_Coat = 0x80000000u;
)";

const char* kCodeDeclarations = R"(
#extension GL_EXT_buffer_reference : require

const float kPi = 3.14159265358979;
const uint kMode_Subsurface = 0u;
const uint kMode_Diffuse = 1u;
const uint kFlag_Specular = 1u;
const uint kFlag_Bump = 2u;
const uint kFlag_AlbedoMap = 4u;
const uint kFlag_EnvironmentSampling = 8u;
const uint kFlag_HairAlbedo = 16u;

const uint kMaterial_Skin = 0u;
const uint kMaterial_Eye = 1u;
const uint kMaterial_Cornea = 2u;
const uint kMaterial_Hair = 3u;
const uint kMaterial_Cloth = 4u;
const float kClothAlbedoScale = 4.0;
const float kClothMaxAlbedo = 0.85;

const uint kMask_All = 0xFFu;
const uint kMask_Skin = 1u;
const uint kMask_Shadow = 0xFBu;
const uint kMask_Hair = 8u;
const uint kStrandRayFlags = gl_RayFlagsNoOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT;
const float kMaxStrands = 16.0;
const float kMaxShadowStrands = 12.0;

const uint kRealtime_Transmission = 1u;
const uint kRealtime_ExitRay = 2u;
const uint kRealtime_ExitBounce = 4u;
const uint kRealtime_Denoise = 8u;
const uint kRealtime_HairVoxels = 64u;

struct Vertex {
  float px, py, pz;
  float nx, ny, nz;
  float u, v;
};

layout(std430, buffer_reference) readonly buffer Vertices {
  Vertex vtx[];
};

layout(std430, buffer_reference) readonly buffer Indices {
  uint idx[];
};

layout(std430, buffer_reference) readonly buffer Floats {
  float v[];
};

struct WorldVertex {
  float x, y, z;
  uint uv;
  uint normalAndMaterial;
};

struct WorldMaterial {
  vec4 ambient;
  vec4 diffuse;
  uint texAmbient;
  uint texDiffuse;
  uint texAlpha;
  uint texSpecular;
  uint texNormal;
  uint texEmissive;
  uint textureLogSizes;
  uint padding;
};

struct WorldSceneMaterial {
  vec4 emission;
  uint isAlphaTested;
  uint model;
  float roughness;
  float metallic;
  vec4 f0;
  float wetness;
  float sheen;
  float transmission;
  float sheenRoughness;
};

layout(std430, buffer_reference) readonly buffer WorldVertices {
  WorldVertex v[];
};
layout(std430, buffer_reference) readonly buffer WorldMaterials {
  WorldMaterial m[];
};
layout(std430, buffer_reference) readonly buffer WorldSceneMaterials {
  WorldSceneMaterial m[];
};
layout(std430, buffer_reference) readonly buffer WorldIndices {
  uint i[];
};

layout(std430, buffer_reference) readonly buffer Frame {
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
  Vertices vertices;
  Indices indices;
  Floats environmentCdf;
  vec2 resolution;
  uint environmentWidth;
  uint environmentHeight;
  uint tlas;
  uint texAlbedo;
  uint texHeight;
  uint texEnvironment;
  uint samplerLinear;
  uint samplerEnvironment;
  uint texPrevious;
  uint sampleIndex;
  uint samplesPerFrame;
  uint frameSeed;
  uint maxWalkSteps;
  uint maxBounces;
  uint mode;
  uint flags;
  float rayOffset;
  uint texEye;
  uint texCloth;
  uint texClothNormal;
  uint firstTriangle[5];
  uint texFiltered;
  uint numFilteredMips;
  uint texScatter;
  uint texSurface;
  uint texGAlbedo;
  uint texDepth;
  uint texColor;
  uint texHistory;
  uint samplerClamp;
  uint realtimeFlags;
  uint texPreviousDiffuse;
  uint texStrands;
  uint texHairGrid;
  uint samplerHairGrid;
  uint texFeatures1;
  uint texWalk;
  uint texFeatures0;
  uint padding0;
  vec4 anchor;
  mat4 rasterPreviousViewProj;
  WorldVertices worldVertices;
  WorldIndices worldIndices;
  WorldMaterials worldMaterials;
  WorldSceneMaterials worldParams;
  Vertices previousVertices;
  uint worldTLAS;
  uint worldSampler;
  float lightRange;
  uint padding2;
};

vec3 windOffset(vec4 wind, vec3 rest, float intercept, float time) {
  float phase = dot(rest, vec3(127.0, 89.0, 113.0));
  float gust = 0.6 + 0.25 * sin(time * 2.3 + phase) + 0.15 * sin(time * 5.7 + 1.9 * phase);
  return wind.xyz * (wind.w * intercept * intercept * gust);
}

vec3 hairPrevious(vec4 wind, vec4 windTime, vec3 p, float intercept) {
  return wind.w > 0.0 ? p + windOffset(wind, p, intercept, windTime.y) - windOffset(wind, p, intercept, windTime.x) : p;
}
)";

const char* kCodeWorldOpacity = R"(
bool isWorldOpaqueAt(uint t, vec2 bc) {
  WorldVertex v0 = pc.frame.worldVertices.v[pc.frame.worldIndices.i[3 * t + 0]];
  uint material = v0.normalAndMaterial >> 16;
  WorldSceneMaterial p = pc.frame.worldParams.m[material];
  if (p.f0.w > 0.5 || dot(p.emission.rgb, vec3(1.0)) > 0.0) {
    return false;
  }
  if (p.isAlphaTested == 0u) {
    return true;
  }
  WorldVertex v1 = pc.frame.worldVertices.v[pc.frame.worldIndices.i[3 * t + 1]];
  WorldVertex v2 = pc.frame.worldVertices.v[pc.frame.worldIndices.i[3 * t + 2]];
  vec2 uv = unpackHalf2x16(v0.uv) * (1.0 - bc.x - bc.y) + unpackHalf2x16(v1.uv) * bc.x + unpackHalf2x16(v2.uv) * bc.y;
  WorldMaterial m = pc.frame.worldMaterials.m[material];
  if (m.texAlpha != 0u) {
    return textureBindless2DLod(m.texAlpha, pc.frame.worldSampler, uv, 0.0).r >= 0.5;
  }
  return textureBindless2DLod(m.texDiffuse, pc.frame.worldSampler, uv, 0.0).a >= 0.5;
}
)";

const char* kCodeFunctions = R"(
#ifndef FRAG_COORD
#define FRAG_COORD gl_FragCoord.xy
#endif
struct Surface {
  vec3 position;
  vec3 geometricNormal;
  vec3 normal;
  vec3 shadingNormal;
  vec3 albedo;
  vec3 tangent;
  uint material;
  float ior;
  float coverage;
  float intercept;
};

uint pcg(inout uint state) {
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float rand(inout uint state) {
  return float(pcg(state) >> 8u) * (1.0 / 16777216.0);
}

float sqr(float x) {
  return x * x;
}

void makeBasis(vec3 n, out vec3 t, out vec3 b) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float c = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = vec3(c, s + n.y * n.y * a, -n.y);
}

vec3 toWorld(vec3 n, vec3 v) {
  vec3 t;
  vec3 b;
  makeBasis(n, t, b);
  return normalize(t * v.x + b * v.y + n * v.z);
}

vec3 sampleCosine(vec3 n, inout uint rng) {
  float u1 = rand(rng);
  float phi = 2.0 * kPi * rand(rng);
  float r = sqrt(u1);
  return toWorld(n, vec3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1))));
}

vec3 sampleCone(vec3 n, float cosMax, inout uint rng) {
  float cosTheta = 1.0 - rand(rng) * (1.0 - cosMax);
  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  float phi = 2.0 * kPi * rand(rng);
  return toWorld(n, vec3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta));
}

vec3 samplePhase(vec3 d, float g, inout uint rng) {
  float u1 = rand(rng);
  float cosTheta = abs(g) < 1e-3 ? 1.0 - 2.0 * u1 : (1.0 + g * g - sqr((1.0 - g * g) / (1.0 - g + 2.0 * g * u1))) / (2.0 * g);
  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  float phi = 2.0 * kPi * rand(rng);
  return toWorld(d, vec3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta));
}

#if RT_PIPELINE
struct SkinPayload {
  float t;
  uint triangle;
  vec2 bc;
  uint material;
  uint count;
  uint limit;
};

layout(location = 0) rayPayloadEXT SkinPayload payload;

const uint kHitGroup_Skin = 0u;
const uint kHitGroup_World = 1u;

bool traceRay(vec3 origin, vec3 dir, float tMax, uint mask, out uint triangle, out vec2 bc, out float t, out uint material) {
  payload = SkinPayload(-1.0, 0u, vec2(0.0), 0u, 0u, 0u);
  traceRayEXT(kTLAS[pc.frame.tlas], gl_RayFlagsOpaqueEXT, mask, kHitGroup_Skin, 0, 0, origin, 0.0, dir, tMax, 0);
  if (payload.t < 0.0) {
    return false;
  }
  material = payload.material;
  triangle = pc.frame.firstTriangle[material] + payload.triangle;
  bc = payload.bc;
  t = payload.t;
  return true;
}

bool isOccludedBy(vec3 origin, vec3 dir, float tMax, uint mask) {
  payload = SkinPayload(0.0, 0u, vec2(0.0), 0u, 0u, 0u);
  traceRayEXT(kTLAS[pc.frame.tlas],
              gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
              mask,
              kHitGroup_Skin,
              0,
              0,
              origin,
              0.0,
              dir,
              tMax,
              0);
  return payload.t >= 0.0;
}

float countHits(vec3 origin, vec3 dir, uint mask, float limit) {
  payload = SkinPayload(-1.0, 0u, vec2(0.0), 0u, 0u, uint(limit));
  traceRayEXT(kTLAS[pc.frame.tlas], kStrandRayFlags | gl_RayFlagsSkipClosestHitShaderEXT, mask, kHitGroup_Skin, 0, 0, origin, 0.0, dir, 1e30, 0);
  return float(payload.count);
}

bool isWorldOccluded(vec3 origin, vec3 dir, float tMax) {
  payload = SkinPayload(0.0, 0u, vec2(0.0), 0u, 0u, 0u);
  traceRayEXT(kTLAS[pc.frame.worldTLAS],
              gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
              0xFF,
              kHitGroup_World,
              0,
              0,
              origin + pc.frame.anchor.xyz,
              0.0,
              dir,
              tMax,
              0);
  return payload.t >= 0.0;
}
#else
bool traceRay(vec3 origin, vec3 dir, float tMax, uint mask, out uint triangle, out vec2 bc, out float t, out uint material) {
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, kTLAS[pc.frame.tlas], gl_RayFlagsOpaqueEXT, mask, origin, 0.0, dir, tMax);
  while (rayQueryProceedEXT(rq)) {
  }
  if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
    return false;
  }
  material = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true));
  triangle = pc.frame.firstTriangle[material] + uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
  bc = rayQueryGetIntersectionBarycentricsEXT(rq, true);
  t = rayQueryGetIntersectionTEXT(rq, true);
  return true;
}

bool isOccludedBy(vec3 origin, vec3 dir, float tMax, uint mask) {
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, kTLAS[pc.frame.tlas], gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT, mask, origin, 0.0, dir, tMax);
  while (rayQueryProceedEXT(rq)) {
  }
  return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

float countHits(vec3 origin, vec3 dir, uint mask, float limit) {
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, kTLAS[pc.frame.tlas], kStrandRayFlags, mask, origin, 0.0, dir, 1e30);
  float hits = 0.0;
  while (rayQueryProceedEXT(rq)) {
    if (++hits >= limit) {
      rayQueryTerminateEXT(rq);
    }
  }
  return hits;
}
#endif

#if !RT_PIPELINE
bool isWorldCandidateOpaque(rayQueryEXT rq) {
  return isWorldOpaqueAt(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
                         rayQueryGetIntersectionBarycentricsEXT(rq, false));
}

bool isWorldOccluded(vec3 origin, vec3 dir, float tMax) {
  rayQueryEXT rq;
  rayQueryInitializeEXT(rq, kTLAS[pc.frame.worldTLAS], gl_RayFlagsTerminateOnFirstHitEXT, 0xFF, origin + pc.frame.anchor.xyz, 0.0, dir, tMax);
  while (rayQueryProceedEXT(rq)) {
    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT && isWorldCandidateOpaque(rq)) {
      rayQueryConfirmIntersectionEXT(rq);
    }
  }
  return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
#endif

float lightRange(vec3 dir) {
  return dot(dir, pc.frame.sunDir.xyz) > dot(dir, pc.frame.lightDir.xyz) ? pc.frame.anchor.w : pc.frame.lightRange;
}

bool isOccluded(vec3 origin, vec3 dir) {
  return isOccludedBy(origin, dir, 1e30, kMask_Shadow);
}

vec2 barycentrics(uint triangle, vec3 p) {
  Vertex v0 = pc.frame.vertices.vtx[pc.frame.indices.idx[3u * triangle + 0u]];
  Vertex v1 = pc.frame.vertices.vtx[pc.frame.indices.idx[3u * triangle + 1u]];
  Vertex v2 = pc.frame.vertices.vtx[pc.frame.indices.idx[3u * triangle + 2u]];
  vec3 p0 = vec3(v0.px, v0.py, v0.pz);
  vec3 e1 = vec3(v1.px, v1.py, v1.pz) - p0;
  vec3 e2 = vec3(v2.px, v2.py, v2.pz) - p0;
  vec3 e = p - p0;
  float d11 = dot(e1, e1);
  float d12 = dot(e1, e2);
  float d22 = dot(e2, e2);
  float d1 = dot(e, e1);
  float d2 = dot(e, e2);
  float det = d11 * d22 - d12 * d12;
  return det > 0.0 ? vec2(d22 * d1 - d12 * d2, d11 * d2 - d12 * d1) / det : vec2(1.0 / 3.0);
}

float height(vec2 uv) {
  return textureBindless2DLod(pc.frame.texHeight, pc.frame.samplerLinear, uv, 0.0).r;
}

Surface getSurface(uint triangle, vec2 bc, uint material) {
  Vertex v0 = pc.frame.vertices.vtx[pc.frame.indices.idx[3u * triangle + 0u]];
  Vertex v1 = pc.frame.vertices.vtx[pc.frame.indices.idx[3u * triangle + 1u]];
  Vertex v2 = pc.frame.vertices.vtx[pc.frame.indices.idx[3u * triangle + 2u]];
  vec3 w = vec3(1.0 - bc.x - bc.y, bc.x, bc.y);
  vec3 p0 = vec3(v0.px, v0.py, v0.pz);
  vec3 p1 = vec3(v1.px, v1.py, v1.pz);
  vec3 p2 = vec3(v2.px, v2.py, v2.pz);
  vec2 uv0 = vec2(v0.u, v0.v);
  vec2 uv1 = vec2(v1.u, v1.v);
  vec2 uv2 = vec2(v2.u, v2.v);
  vec2 uv = uv0 * w.x + uv1 * w.y + uv2 * w.z;
  Surface s;
  s.position = p0 * w.x + p1 * w.y + p2 * w.z;
  s.normal = normalize(vec3(v0.nx, v0.ny, v0.nz) * w.x + vec3(v1.nx, v1.ny, v1.nz) * w.y + vec3(v2.nx, v2.ny, v2.nz) * w.z);
  vec3 dp1 = p1 - p0;
  vec3 dp2 = p2 - p0;
  vec3 ng = normalize(cross(dp1, dp2));
  s.geometricNormal = dot(ng, s.normal) < 0.0 ? -ng : ng;
  s.shadingNormal = s.normal;
  s.tangent = vec3(0.0);
  s.material = material;
  s.intercept = uv.y;
  if (material == kMaterial_Hair) {
    bool is01 = uv0.y == uv1.y;
    bool is02 = uv0.y == uv2.y;
    vec3 a = is01 || is02 ? p0 : p1;
    vec3 b = is01 ? p1 : p2;
    vec3 c = is01 ? p2 : is02 ? p1 : p0;
    float va = is01 || is02 ? uv0.y : uv1.y;
    float vc = is01 ? uv2.y : is02 ? uv1.y : uv0.y;
    vec3 t = cross(ng, b - a);
    t = dot(t, t) > 0.0 ? normalize(t) : normalize(dp1);
    s.tangent = dot(t, c - a) * (vc - va) < 0.0 ? -t : t;
  }
  bool hasBump = (pc.frame.flags & kFlag_Bump) != 0u;
  vec2 duv1 = uv1 - uv0;
  vec2 duv2 = uv2 - uv0;
  float det = duv1.x * duv2.y - duv2.x * duv1.y;
  vec3 dPdu = (dp1 * duv2.y - dp2 * duv1.y) / det;
  vec3 dPdv = (dp2 * duv1.x - dp1 * duv2.x) / det;
  if (hasBump && material == kMaterial_Cloth && abs(det) > 1e-20) {
    vec3 m = textureBindless2DLod(pc.frame.texClothNormal, pc.frame.samplerLinear, uv, 0.0).xyz * 2.0 - 1.0;
    vec3 tangent = dPdu - s.normal * dot(s.normal, dPdu);
    if (dot(tangent, tangent) > 0.0) {
      tangent = normalize(tangent);
      vec3 bitangent = cross(s.normal, tangent);
      bitangent = dot(bitangent, dPdv) > 0.0 ? -bitangent : bitangent;
      s.shadingNormal = normalize(tangent * m.x + bitangent * m.y + s.normal * max(m.z, 0.05));
    }
  }
  if (hasBump && material == kMaterial_Skin) {
    if (abs(det) > 1e-20) {
      vec2 du = vec2(pc.frame.bump.y, 0.0);
      vec2 dv = vec2(0.0, pc.frame.bump.z);
      float dHdu = (height(uv + du) - height(uv - du)) * pc.frame.bump.x / (2.0 * du.x);
      float dHdv = (height(uv + dv) - height(uv - dv)) * pc.frame.bump.x / (2.0 * dv.y);
      vec3 r1 = cross(dPdv, s.normal);
      vec3 r2 = cross(s.normal, dPdu);
      float d = dot(dPdu, r1);
      s.shadingNormal = normalize(abs(d) * s.normal - sign(d) * (dHdu * r1 + dHdv * r2));
    }
  }
  s.albedo = vec3(0.8);
  if (material == kMaterial_Hair) {
    s.albedo = (pc.frame.flags & kFlag_HairAlbedo) != 0u
                   ? pow(unpackUnorm4x8(floatBitsToUint(v0.u)).rgb, vec3(2.2)) * w.x + pow(unpackUnorm4x8(floatBitsToUint(v1.u)).rgb, vec3(2.2)) * w.y +
                         pow(unpackUnorm4x8(floatBitsToUint(v2.u)).rgb, vec3(2.2)) * w.z
                   : mix(mix(pc.frame.hairColors[0].rgb,
                             pc.frame.hairColors[1].rgb,
                             pc.frame.hairColors[0].w > 0.0 ? step(pc.frame.hairColors[0].w, uv.x) : uv.x),
                         vec3(0.09, 0.04, 0.01),
                         pc.frame.hairColors[1].w * (1.0 - smoothstep(0.0, 0.42, uv.y)));
  } else if (material == kMaterial_Cornea) {
    s.albedo = vec3(1.0);
    float rim = uv.x * uv.x;
    bool isMeniscus = uv.y < 0.0;
    s.ior = isMeniscus ? mix(1.4, 1.0, rim) : pc.frame.cornea.x;
    s.coverage = isMeniscus ? 0.8 * (1.0 - rim) : 1.0;
  } else if ((pc.frame.flags & kFlag_AlbedoMap) != 0u) {
    uint tex = material == kMaterial_Eye ? pc.frame.texEye : material == kMaterial_Cloth ? pc.frame.texCloth : pc.frame.texAlbedo;
    s.albedo = textureBindless2DLod(tex, pc.frame.samplerLinear, uv, 0.0).rgb;
    s.albedo = material == kMaterial_Skin    ? min(s.albedo * pc.frame.skinTint.rgb, vec3(0.99))
               : material == kMaterial_Cloth ? min(s.albedo * kClothAlbedoScale, vec3(kClothMaxAlbedo))
                                             : s.albedo;
  }
  return s;
}

vec2 environmentUV(vec3 d) {
  vec2 r = pc.frame.environment.yz;
  vec3 dir = vec3(r.x * d.x - r.y * d.z, d.y, r.y * d.x + r.x * d.z);
  return vec2(atan(dir.z, dir.x) / (2.0 * kPi) + 0.5, acos(clamp(dir.y, -1.0, 1.0)) / kPi);
}

vec3 environmentRadiance(vec3 d) {
  return textureBindless2DLod(pc.frame.texEnvironment, pc.frame.samplerEnvironment, environmentUV(d), 0.0).rgb;
}

vec3 environment(vec3 d) {
  return environmentRadiance(d) * pc.frame.environment.x;
}

vec3 environmentIrradiance(vec3 d);

vec3 environmentFiltered(vec3 d, float lod) {
  return environmentIrradiance(d) / kPi;
}

float environmentPdf(vec3 d) {
  vec2 r = pc.frame.environment.yz;
  vec3 dir = vec3(r.x * d.x - r.y * d.z, d.y, r.y * d.x + r.x * d.z);
  uint w = pc.frame.environmentWidth;
  uint h = pc.frame.environmentHeight;
  uint x = min(uint((atan(dir.z, dir.x) / (2.0 * kPi) + 0.5) * float(w)), w - 1u);
  uint y = min(uint(acos(clamp(dir.y, -1.0, 1.0)) / kPi * float(h)), h - 1u);
  uint row = h + 1u + y * (w + 1u);
  float marginal = (pc.frame.environmentCdf.v[y + 1u] - pc.frame.environmentCdf.v[y]) * float(h);
  float conditional = (pc.frame.environmentCdf.v[row + x + 1u] - pc.frame.environmentCdf.v[row + x]) * float(w);
  return marginal * conditional / (2.0 * kPi * kPi * max(sqrt(max(0.0, 1.0 - dir.y * dir.y)), 1e-6));
}

float sampleCdf(uint base, uint count, float u) {
  uint lo = 0u;
  uint hi = count;
  while (hi - lo > 1u) {
    uint mid = (lo + hi) >> 1u;
    if (pc.frame.environmentCdf.v[base + mid] <= u) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  float c0 = pc.frame.environmentCdf.v[base + lo];
  float c1 = pc.frame.environmentCdf.v[base + lo + 1u];
  return (float(lo) + clamp((u - c0) / max(c1 - c0, 1e-30), 0.0, 1.0)) / float(count);
}

vec3 sampleEnvironment(inout uint rng) {
  uint w = pc.frame.environmentWidth;
  uint h = pc.frame.environmentHeight;
  float v = sampleCdf(0u, h, rand(rng));
  uint y = min(uint(v * float(h)), h - 1u);
  float u = sampleCdf(h + 1u + y * (w + 1u), w, rand(rng));
  float phi = (u - 0.5) * 2.0 * kPi;
  float theta = v * kPi;
  vec3 dir = vec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
  vec2 r = pc.frame.environment.yz;
  return vec3(r.x * dir.x + r.y * dir.z, dir.y, -r.y * dir.x + r.x * dir.z);
}

float misWeight(float a, float b) {
  return a * a / max(a * a + b * b, 1e-30);
}

float fresnel(float cosTheta) {
  float f0 = pc.frame.specular.w;
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float dielectricReflectance(float cosI, float ior) {
  float cosT = sqrt(max(0.0, 1.0 - (1.0 - cosI * cosI) / (ior * ior)));
  float rs = (cosI - ior * cosT) / (cosI + ior * cosT);
  float rp = (ior * cosI - cosT) / (ior * cosI + cosT);
  return 0.5 * (rs * rs + rp * rp);
}

float diffuseTransmission(float cosTheta, bool hasSpecular) {
  if (!hasSpecular) {
    return 1.0;
  }
  float f0 = pc.frame.specular.w;
  float average = f0 + (1.0 - f0) / 21.0;
  return (1.0 - fresnel(cosTheta)) * inversesqrt(1.0 - average);
}

float ggxD(float NdotH, float a) {
  float a2 = a * a;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / (kPi * d * d);
}

float ggxV(float NdotV, float NdotL, float a) {
  float a2 = a * a;
  float gv = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
  float gl = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
  return 0.5 / max(gv + gl, 1e-9);
}

float ggxG1(float NdotV, float a) {
  float a2 = a * a;
  return 2.0 * NdotV / (NdotV + sqrt(a2 + (1.0 - a2) * NdotV * NdotV));
}

float specularBRDF(vec3 n, vec3 v, vec3 l) {
  vec3 h = normalize(v + l);
  float NdotV = max(dot(n, v), 1e-4);
  float NdotL = max(dot(n, l), 1e-4);
  float NdotH = max(dot(n, h), 0.0);
  float a0 = sqr(pc.frame.specular.x);
  float a1 = sqr(pc.frame.specular.y);
  float lobes = mix(ggxD(NdotH, a0) * ggxV(NdotV, NdotL, a0), ggxD(NdotH, a1) * ggxV(NdotV, NdotL, a1), pc.frame.specular.z);
  return lobes * fresnel(max(dot(v, h), 0.0));
}

float specularPdf(vec3 n, vec3 v, vec3 l) {
  vec3 h = normalize(v + l);
  float NdotV = max(dot(n, v), 1e-4);
  float NdotH = max(dot(n, h), 0.0);
  float a0 = sqr(pc.frame.specular.x);
  float a1 = sqr(pc.frame.specular.y);
  return mix(ggxG1(NdotV, a0) * ggxD(NdotH, a0), ggxG1(NdotV, a1) * ggxD(NdotH, a1), pc.frame.specular.z) / (4.0 * NdotV);
}

vec3 sampleGGX(vec3 n, vec3 v, float a, inout uint rng) {
  vec3 t;
  vec3 b;
  makeBasis(n, t, b);
  vec3 ve = vec3(dot(v, t), dot(v, b), dot(v, n));
  vec3 vh = normalize(vec3(a * ve.x, a * ve.y, ve.z));
  float lensq = dot(vh.xy, vh.xy);
  vec3 t1 = lensq > 0.0 ? vec3(-vh.y, vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
  vec3 t2 = cross(vh, t1);
  float r = sqrt(rand(rng));
  float phi = 2.0 * kPi * rand(rng);
  float p1 = r * cos(phi);
  float p2 = r * sin(phi);
  float s = 0.5 * (1.0 + vh.z);
  p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
  vec3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
  vec3 h = normalize(vec3(a * nh.x, a * nh.y, max(0.0, nh.z)));
  return reflect(-v, normalize(t * h.x + b * h.y + n * h.z));
}

vec3 sampleSpecular(vec3 n, vec3 v, inout uint rng) {
  return sampleGGX(n, v, sqr(rand(rng) < pc.frame.specular.z ? pc.frame.specular.y : pc.frame.specular.x), rng);
}

vec3 lightSample(vec3 position, vec3 offsetNormal, inout uint rng, out vec3 l) {
  l = sampleCone(pc.frame.lightDir.xyz, pc.frame.lightDir.w, rng);
  if (dot(l, offsetNormal) <= 0.0 || isOccluded(position + offsetNormal * pc.frame.rayOffset, l)) {
    return vec3(0.0);
  }
  return pc.frame.lightRadiance.rgb * pc.frame.lightRadiance.w;
}

vec3 environmentSample(vec3 position, vec3 offsetNormal, inout uint rng, out vec3 l, out float pdf) {
  pdf = 0.0;
  l = offsetNormal;
  if (pc.frame.environment.x <= 0.0 || (pc.frame.flags & kFlag_EnvironmentSampling) == 0u) {
    return vec3(0.0);
  }
  l = sampleEnvironment(rng);
  pdf = environmentPdf(l);
  if (pdf <= 0.0 || dot(l, offsetNormal) <= 0.0 || isOccluded(position + offsetNormal * pc.frame.rayOffset, l)) {
    return vec3(0.0);
  }
  return environment(l) / pdf;
}

void getMedium(vec3 color, out vec3 sigmaS, out vec3 sigmaT) {
  float g = pc.frame.meanFreePath.w;
  vec3 c = clamp(color, vec3(0.0), vec3(0.999));
  vec3 s = 4.09712 + 4.20863 * c - sqrt(9.59217 + 41.6808 * c + 17.7126 * c * c);
  vec3 reducedAlbedo = 1.0 - s * s;
  vec3 reducedSigmaT = 1.0 / (max(pc.frame.meanFreePath.rgb, vec3(1e-9)) * sqrt(3.0 * (1.0 - reducedAlbedo)));
  sigmaS = reducedAlbedo * reducedSigmaT / (1.0 - g);
  sigmaT = sigmaS + (1.0 - reducedAlbedo) * reducedSigmaT;
}

bool randomWalk(Surface entry, inout uint rng, out Surface exit, out vec3 weight) {
  float g = pc.frame.meanFreePath.w;
  vec3 sigmaS;
  vec3 sigmaT;
  getMedium(entry.albedo, sigmaS, sigmaT);
  vec3 alpha = sigmaS / sigmaT;
  vec3 origin = entry.position - entry.geometricNormal * pc.frame.rayOffset;
  vec3 dir = sampleCosine(-entry.normal, rng);
  if (dot(dir, entry.geometricNormal) > 0.0) {
    dir = reflect(dir, entry.geometricNormal);
  }
  weight = vec3(1.0);
  for (uint i = 0u; i != pc.frame.maxWalkSteps; i++) {
    vec3 channelPdf = weight * alpha;
    channelPdf /= channelPdf.r + channelPdf.g + channelPdf.b;
    float u = rand(rng);
    float sigma = u < channelPdf.r ? sigmaT.r : u < channelPdf.r + channelPdf.g ? sigmaT.g : sigmaT.b;
    float t = -log(max(1.0 - rand(rng), 1e-30)) / sigma;
    uint triangle;
    uint material;
    vec2 bc;
    float tHit;
    if (traceRay(origin, dir, t, kMask_Skin, triangle, bc, tHit, material)) {
      vec3 transmittance = exp(-sigmaT * tHit);
      weight *= transmittance / dot(channelPdf, transmittance);
      exit = getSurface(triangle, bc, material);
      return true;
    }
    vec3 transmittance = exp(-sigmaT * t);
    weight *= sigmaS * transmittance / dot(channelPdf, sigmaT * transmittance);
    origin += dir * t;
    dir = samplePhase(dir, g, rng);
    if (i >= 16u) {
      float survive = min(max(weight.r, max(weight.g, weight.b)), 1.0);
      if (rand(rng) >= survive) {
        return false;
      }
      weight /= survive;
    }
  }
  return false;
}

const float kHairOffset = 2e-4;
const float kHairVoxelSkip = 1.0;
const float kHairSkinRange = 0.1;
const float kHairSkinBounce = 0.1;
const float kHairSkinFalloff = 0.005;
const float kHairTransmission = 0.35;
const float kHairRoughness = 0.35;
const float kHairF0 = 0.0337;
const float kHairSpecularProbability = 0.25;

vec3 hairEvaluate(vec3 albedo, vec3 n, vec3 v, vec3 l, out float pdf) {
  float NdotL = dot(n, l);
  float side = (NdotL > 0.0 ? 1.0 - kHairTransmission : kHairTransmission) * abs(NdotL) / kPi;
  vec3 value = albedo * side;
  pdf = (1.0 - kHairSpecularProbability) * side;
  if (NdotL <= 0.0) {
    return value;
  }
  vec3 h = normalize(v + l);
  float a = kHairRoughness * kHairRoughness;
  float NdotV = max(dot(n, v), 1e-3);
  float d = ggxD(max(dot(n, h), 0.0), a);
  float f = kHairF0 + (1.0 - kHairF0) * pow(clamp(1.0 - dot(h, v), 0.0, 1.0), 5.0);
  pdf += kHairSpecularProbability * ggxG1(NdotV, a) * d / (4.0 * NdotV);
  return value + vec3(f * d * ggxV(NdotV, NdotL, a) * NdotL);
}

vec3 hairSample(vec3 albedo, vec3 n, vec3 v, inout uint rng, out vec3 wi, out float pdf) {
  if (rand(rng) < kHairSpecularProbability) {
    wi = sampleGGX(n, v, kHairRoughness * kHairRoughness, rng);
  } else {
    wi = sampleCosine(rand(rng) < kHairTransmission ? -n : n, rng);
  }
  return hairEvaluate(albedo, n, v, wi, pdf);
}

vec3 strandTransmittance() {
  return kHairTransmission * 0.5 * (pc.frame.hairColors[0].rgb + pc.frame.hairColors[1].rgb);
}

vec3 hairTransmittance(vec3 strand, float count) {
  return (pc.frame.realtimeFlags & kRealtime_HairVoxels) != 0u ? exp(-count * (1.0 - strand)) : pow(strand, vec3(count));
}

float marchStrands(vec3 origin, vec3 dir, float limit) {
  vec3 lo = pc.frame.hairGridMin.xyz;
  vec3 size = pc.frame.hairGridSize.xyz;
  vec3 d = mix(dir, vec3(1e-6), lessThan(abs(dir), vec3(1e-6)));
  vec3 ta = (lo - origin) / d;
  vec3 tb = (lo + size - origin) / d;
  vec3 tNear = min(ta, tb);
  vec3 tFar = max(ta, tb);
  float t = max(max(tNear.x, tNear.y), max(tNear.z, 0.0));
  float tEnd = min(tFar.x, min(tFar.y, tFar.z));
  float voxel = pc.frame.hairGridMin.w;
  float step = voxel;
  float u = 0.5;
  float limitDensity = limit / pc.frame.hairGridSize.w;
  float sum = 0.0;
  for (int i = 0; i != 40 && t < tEnd && sum < limitDensity; i++) {
    vec3 uvw = (origin + dir * (t + u * step) - lo) / size;
    sum += textureBindless3DLod(pc.frame.texHairGrid, pc.frame.samplerHairGrid, uvw, log2(step / voxel)).r * step;
    t += step;
    step *= 1.12;
  }
  return min(sum * pc.frame.hairGridSize.w, limit);
}

float countStrands(vec3 origin, vec3 dir, out bool isBlocked) {
  isBlocked = isOccludedBy(origin, dir, 1e30, kMask_Shadow & ~kMask_Hair);
  bool isLight = dot(dir, pc.frame.lightDir.xyz) > 0.999 || dot(dir, pc.frame.sunDir.xyz) > 0.999;
  isBlocked = isBlocked || (isLight && isWorldOccluded(origin, dir, lightRange(dir)));
  if (isBlocked) {
    return 0.0;
  }
  if ((pc.frame.realtimeFlags & kRealtime_HairVoxels) != 0u) {
    return marchStrands(origin + dir * (kHairVoxelSkip * pc.frame.hairGridMin.w), dir, kMaxStrands);
  }
  return countHits(origin, dir, kMask_Hair, kMaxStrands);
}

const int kHairEnvironmentRays = 16;

void hairRayDirections(out vec3 dirs[3]) {
  dirs[0] = pc.frame.lightDir.xyz;
  dirs[1] = pc.frame.sunDir.xyz;
  dirs[2] = vec3(0.0, 1.0, 0.0);
}

vec3 hairCountStrands(vec3 position, vec3 dirs[3]) {
  vec3 counts;
  for (int i = 0; i != 3; i++) {
    bool isBlocked;
    float numStrands = countStrands(position + dirs[i] * kHairOffset, dirs[i], isBlocked);
    counts[i] = isBlocked ? -1.0 : numStrands;
  }
  float strand = dot(strandTransmittance(), vec3(1.0 / 3.0));
  float through = 0.0;
  float total = 0.0;
  for (int i = 0; i != kHairEnvironmentRays; i++) {
    float z = 1.0 - (2.0 * float(i) + 1.0) / float(kHairEnvironmentRays);
    float phi = 2.399963 * float(i);
    vec3 dir = vec3(sqrt(1.0 - z * z) * cos(phi), z, sqrt(1.0 - z * z) * sin(phi));
    float weight = dot(environmentFiltered(dir, 5.0), vec3(1.0 / 3.0)) + 1e-6;
    bool isBlocked;
    float numStrands = countStrands(position + dir * kHairOffset, dir, isBlocked);
    through += isBlocked ? 0.0 : weight * hairTransmittance(vec3(strand), numStrands).x;
    total += weight;
  }
  through /= total;
  bool hasVoxels = (pc.frame.realtimeFlags & kRealtime_HairVoxels) != 0u;
  counts[2] = through < 1e-4 ? -1.0 : hasVoxels ? -log(through) / (1.0 - strand) : log(through) / log(strand);
  return counts;
}

vec3 environmentIrradiance(vec3 d) {
  vec2 r = pc.frame.environment.yz;
  vec3 n = vec3(r.x * d.x - r.y * d.z, d.y, r.y * d.x + r.x * d.z);
  vec3 e = pc.frame.sh[0].rgb * 0.282095 + pc.frame.sh[1].rgb * (0.488603 * n.y) + pc.frame.sh[2].rgb * (0.488603 * n.z) +
           pc.frame.sh[3].rgb * (0.488603 * n.x) + pc.frame.sh[4].rgb * (1.092548 * n.x * n.y) + pc.frame.sh[5].rgb * (1.092548 * n.y * n.z) +
           pc.frame.sh[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) + pc.frame.sh[7].rgb * (1.092548 * n.x * n.z) +
           pc.frame.sh[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
  return max(e, vec3(0.0)) * pc.frame.environment.x;
}

vec3 hairLitRadiance(vec3 lit[3], vec3 shadow, vec3 tangent, vec3 v) {
  vec3 across = v - tangent * dot(v, tangent);
  vec3 z = dot(across, across) > 1e-12 ? normalize(across) : normalize(cross(tangent, abs(tangent.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
  vec3 y = cross(z, tangent);
  vec3 lights[2] = vec3[2](pc.frame.lightRadiance.rgb * pc.frame.lightRadiance.w, pc.frame.sunIrradiance.rgb * pc.frame.environment.x);
  vec3 dirs[2] = vec3[2](pc.frame.lightDir.xyz, pc.frame.sunDir.xyz);
  vec3 radiance = vec3(0.0);
  for (int i = 0; i != 4; i++) {
    float offset = (float(i) + 0.5) / 2.0 - 1.0;
    vec3 n = sqrt(1.0 - offset * offset) * z + offset * y;
    radiance += ((1.0 - kHairTransmission) * environmentIrradiance(n) + kHairTransmission * environmentIrradiance(-n)) * lit[2] / kPi;
    for (int l = 0; l != 2; l++) {
      float pdf;
      vec3 specular = hairEvaluate(vec3(0.0), n, v, dirs[l], pdf);
      float diffuse = (hairEvaluate(vec3(1.0), n, v, dirs[l], pdf) - specular).x;
      radiance += lights[l] * (lit[l] * diffuse + shadow[l] * specular);
    }
  }
  return radiance / 4.0;
}

vec3 hairSampleRadiance(vec3 albedo, vec3 tangent, vec3 v, vec3 counts) {
  vec3 lit[3];
  vec3 shadow;
  for (int i = 0; i != 3; i++) {
    vec3 through = counts[i] < 0.0 ? vec3(0.0) : hairTransmittance(kHairTransmission * albedo, counts[i]);
    lit[i] = albedo * through;
    shadow[i] = dot(through, vec3(1.0 / 3.0));
  }
  return hairLitRadiance(lit, shadow, tangent, v);
}

vec3 tracePath(vec3 origin, vec3 dir, inout uint rng, out vec3 diffuse) {
  vec3 radiance = vec3(0.0);
  vec3 radianceAtLobe = vec3(0.0);
  bool isFirstHit = true;
  bool isDiffuseFirst = false;
  vec3 throughput = vec3(1.0);
  float misPdf = 0.0;
  bool isDeltaPath = true;
  uint numPassThrough = 0u;
  for (uint bounce = 0u; bounce <= pc.frame.maxBounces; bounce++) {
    uint triangle;
    uint material;
    vec2 bc;
    float t;
    if (!traceRay(origin, dir, 1e30, kMask_All, triangle, bc, t, material)) {
      bool hasSampling = (pc.frame.flags & kFlag_EnvironmentSampling) != 0u;
      float weight = bounce == 0u ? pc.frame.environment.w : hasSampling && !isDeltaPath ? misWeight(misPdf, environmentPdf(dir)) : 1.0;
      radiance += throughput * environment(dir) * weight;
      if (bounce != 0u && isDeltaPath && dot(dir, pc.frame.lightDir.xyz) >= pc.frame.lightDir.w) {
        radiance += throughput * pc.frame.lightRadiance.rgb;
      }
      break;
    }
    Surface s = getSurface(triangle, bc, material);
    vec3 v = -dir;
    if (material == kMaterial_Cornea) {
      bool isEntering = dot(s.geometricNormal, v) > 0.0;
      vec3 n = isEntering ? s.normal : -s.normal;
      if (dot(n, v) <= 0.0) {
        n = isEntering ? s.geometricNormal : -s.geometricNormal;
      }
      if (rand(rng) >= s.coverage) {
        origin = s.position + s.geometricNormal * (dot(dir, s.geometricNormal) > 0.0 ? pc.frame.rayOffset : -pc.frame.rayOffset);
        continue;
      }
      float eta = isEntering ? 1.0 / s.ior : s.ior;
      float cosI = dot(n, v);
      float sin2T = eta * eta * (1.0 - cosI * cosI);
      float reflectance = 1.0;
      if (sin2T < 1.0) {
        float cosT = sqrt(1.0 - sin2T);
        float rs = (eta * cosI - cosT) / (eta * cosI + cosT);
        float rp = (cosI - eta * cosT) / (cosI + eta * cosT);
        reflectance = 0.5 * (rs * rs + rp * rp);
      }
      dir = rand(rng) < reflectance ? reflect(dir, n) : refract(dir, n, eta);
      origin = s.position + s.geometricNormal * (dot(dir, s.geometricNormal) > 0.0 ? pc.frame.rayOffset : -pc.frame.rayOffset);
      continue;
    }
    if (material == kMaterial_Hair) {
      if (dot(s.geometricNormal, v) <= 0.0) {
        if (++numPassThrough > 64u) {
          break;
        }
        origin = s.position + dir * kHairOffset;
        bounce--;
        continue;
      }
      isDeltaPath = false;
      if (isFirstHit) {
        isFirstHit = false;
        isDiffuseFirst = true;
        radianceAtLobe = radiance;
      }
      float pdf;
      vec3 hairNormal = dot(s.normal, v) > 0.0 ? s.normal : s.geometricNormal;
      vec3 l = sampleCone(pc.frame.lightDir.xyz, pc.frame.lightDir.w, rng);
      if (!isOccluded(s.position + l * kHairOffset, l)) {
        radiance += throughput * pc.frame.lightRadiance.rgb * pc.frame.lightRadiance.w * hairEvaluate(s.albedo, hairNormal, v, l, pdf);
      }
      if (pc.frame.environment.x > 0.0 && (pc.frame.flags & kFlag_EnvironmentSampling) != 0u) {
        l = sampleEnvironment(rng);
        float environmentPdfL = environmentPdf(l);
        if (environmentPdfL > 0.0 && !isOccluded(s.position + l * kHairOffset, l)) {
          vec3 f = hairEvaluate(s.albedo, hairNormal, v, l, pdf);
          radiance += throughput * environment(l) / environmentPdfL * f * misWeight(environmentPdfL, pdf);
        }
      }
      vec3 f = hairSample(s.albedo, hairNormal, v, rng, l, pdf);
      if (pdf <= 0.0) {
        break;
      }
      throughput *= f / pdf;
      misPdf = pdf;
      origin = s.position + l * kHairOffset;
      dir = l;
      if (bounce >= 2u) {
        float survive = min(max(throughput.r, max(throughput.g, throughput.b)), 1.0);
        if (rand(rng) >= survive) {
          break;
        }
        throughput /= survive;
      }
      continue;
    }
    isDeltaPath = false;
    bool hasSpecular = (pc.frame.flags & kFlag_Specular) != 0u && material != kMaterial_Eye && material != kMaterial_Cloth;
    if (dot(s.geometricNormal, v) <= 0.0) {
      break;
    }
    float NdotV = dot(s.shadingNormal, v);
    if (NdotV < 0.01) {
      s.shadingNormal = normalize(s.shadingNormal + v * (0.01 - NdotV));
    }
    float reflectance = fresnel(max(dot(s.shadingNormal, v), 0.0));
    float maxAlbedo = max(s.albedo.r, max(s.albedo.g, s.albedo.b));
    float specularProbability = hasSpecular ? clamp(reflectance / (reflectance + (1.0 - reflectance) * maxAlbedo), 0.05, 0.95) : 0.0;
    vec3 l;
    float pdf;
    if (hasSpecular) {
      vec3 light = lightSample(s.position, s.geometricNormal, rng, l);
      radiance += throughput * light * specularBRDF(s.shadingNormal, v, l) * max(dot(s.shadingNormal, l), 0.0);
      light = environmentSample(s.position, s.geometricNormal, rng, l, pdf);
      radiance += throughput * light * specularBRDF(s.shadingNormal, v, l) * max(dot(s.shadingNormal, l), 0.0) *
                  misWeight(pdf, specularProbability * specularPdf(s.shadingNormal, v, l));
    }
    bool isSpecularLobe = rand(rng) < specularProbability;
    if (isFirstHit) {
      isFirstHit = false;
      isDiffuseFirst = !isSpecularLobe;
      radianceAtLobe = radiance;
    }
    if (isSpecularLobe) {
      l = sampleSpecular(s.shadingNormal, v, rng);
      pdf = specularPdf(s.shadingNormal, v, l);
      if (dot(l, s.geometricNormal) <= 0.0 || dot(l, s.shadingNormal) <= 0.0 || pdf <= 0.0) {
        break;
      }
      throughput *= specularBRDF(s.shadingNormal, v, l) * dot(s.shadingNormal, l) / (pdf * specularProbability);
      misPdf = pdf * specularProbability;
      origin = s.position + s.geometricNormal * pc.frame.rayOffset;
      dir = l;
      continue;
    }
    throughput *= diffuseTransmission(max(dot(s.shadingNormal, v), 0.0), hasSpecular) / (1.0 - specularProbability);
    Surface exit = s;
    if (pc.frame.mode == kMode_Subsurface && material == kMaterial_Skin) {
      vec3 weight;
      if (!randomWalk(s, rng, exit, weight)) {
        break;
      }
      throughput *= weight;
    } else {
      throughput *= s.albedo;
    }
    vec3 light = lightSample(exit.position, exit.geometricNormal, rng, l);
    float NdotL = max(dot(exit.shadingNormal, l), 0.0);
    radiance += throughput * light * diffuseTransmission(NdotL, hasSpecular) * NdotL / kPi;
    light = environmentSample(exit.position, exit.geometricNormal, rng, l, pdf);
    NdotL = max(dot(exit.shadingNormal, l), 0.0);
    radiance += throughput * light * diffuseTransmission(NdotL, hasSpecular) * NdotL / kPi * misWeight(pdf, NdotL / kPi);
    l = sampleCosine(exit.shadingNormal, rng);
    if (dot(l, exit.geometricNormal) <= 0.0) {
      break;
    }
    throughput *= diffuseTransmission(dot(exit.shadingNormal, l), hasSpecular);
    misPdf = dot(exit.shadingNormal, l) / kPi;
    origin = exit.position + exit.geometricNormal * pc.frame.rayOffset;
    dir = l;
    if (bounce >= 2u) {
      float survive = min(max(throughput.r, max(throughput.g, throughput.b)), 1.0);
      if (rand(rng) >= survive) {
        break;
      }
      throughput /= survive;
    }
  }
  diffuse = isDiffuseFirst ? radiance - radianceAtLobe : vec3(0.0);
  return radiance;
}

vec3 burleyShape(vec3 albedo) {
  vec3 a = albedo - 0.33;
  return (3.5 + 100.0 * a * a * a * a) / max(pc.frame.meanFreePath.rgb, vec3(1e-9));
}

vec3 burleyPdf(float r, vec3 shape) {
  vec3 e = exp(-shape * r / 3.0);
  return 0.25 * shape * (e * e * e + e);
}

float sampleBurley(float u, float d) {
  float v = 1.0 - u;
  float g = 1.0 + 4.0 * v * (2.0 * v + sqrt(1.0 + 4.0 * v * v));
  float n = pow(g, -1.0 / 3.0);
  float c = 1.0 + g * n * n + n;
  return 3.0 * log(c / (4.0 * v)) * d;
}

vec3 worldPosition(vec2 pixel, float depth) {
  vec2 ndc = vec2(pixel.x / pc.frame.resolution.x * 2.0 - 1.0, 1.0 - pixel.y / pc.frame.resolution.y * 2.0) - pc.frame.jitter.xy;
  vec4 p = pc.frame.invViewProj * vec4(ndc, depth, 1.0);
  return p.xyz / p.w;
}
)";

const char* kCodeSurfaceFS = R"(

vec2 environmentBRDF(float NdotV, float roughness) {
  vec4 r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a004 + r.zw;
}

float environmentLod(float roughness) {
  float lod = log2(max(roughness * roughness * float(pc.frame.environmentWidth) / (2.0 * kPi), 1.0));
  return min(lod, float(pc.frame.numFilteredMips - 1u));
}

vec3 specularEnvironment(vec3 n, vec3 v, float occlusion) {
  float NdotV = max(dot(n, v), 1e-4);
  vec3 r = reflect(-v, n);
  float f0 = pc.frame.specular.w;
  vec2 ab0 = environmentBRDF(NdotV, pc.frame.specular.x);
  vec2 ab1 = environmentBRDF(NdotV, pc.frame.specular.y);
  vec3 e0 = environmentFiltered(r, environmentLod(pc.frame.specular.x)) * (f0 * ab0.x + ab0.y);
  vec3 e1 = environmentFiltered(r, environmentLod(pc.frame.specular.y)) * (f0 * ab1.x + ab1.y);
  return mix(e0, e1, pc.frame.specular.z) * occlusion;
}


bool isOccludedWithin(vec3 origin, vec3 dir, float tMax) {
  return isOccludedBy(origin, dir, tMax, kMask_Shadow);
}

bool hasHairVoxels() {
  return (pc.frame.realtimeFlags & kRealtime_HairVoxels) != 0u;
}

uint shadowMask() {
  return hasHairVoxels() ? kMask_Shadow & ~kMask_Hair : kMask_Shadow;
}

vec3 hairVoxelTransmittance(vec3 origin, vec3 dir) {
  return hasHairVoxels() ? hairTransmittance(strandTransmittance(), marchStrands(origin, dir, kMaxShadowStrands)) : vec3(1.0);
}

float ambientOcclusion(vec3 origin, vec3 n, inout uint rng) {
  uint numRays = uint(pc.frame.realtime.w);
  if (numRays == 0u) {
    return 1.0;
  }
  float visible = 0.0;
  for (uint i = 0u; i != numRays; i++) {
    vec3 dir = sampleCosine(n, rng);
    if (!isOccludedBy(origin, dir, pc.frame.sunIrradiance.w, shadowMask())) {
      visible += dot(hairVoxelTransmittance(origin, dir), vec3(1.0 / 3.0));
    }
  }
  return visible / float(numRays);
}

vec3 lightVisibility(vec3 origin, vec3 dir) {
  if (isOccludedBy(origin, dir, 1e30, kMask_Shadow & ~kMask_Hair) || isWorldOccluded(origin, dir, lightRange(dir))) {
    return vec3(0.0);
  }
  float hits = (pc.frame.realtimeFlags & kRealtime_HairVoxels) != 0u ? marchStrands(origin, dir, kMaxShadowStrands)
                                                                        : countHits(origin, dir, kMask_Hair, kMaxShadowStrands);
  return hits >= kMaxShadowStrands ? vec3(0.0) : hits > 0.0 ? hairTransmittance(strandTransmittance(), hits) : vec3(1.0);
}

vec3 exitIrradiance(Surface e, inout uint rng, bool hasSpecular, float environmentTransmission) {
  vec3 origin = e.position + e.geometricNormal * (4.0 * pc.frame.rayOffset);
  vec3 lightDirs[2] = vec3[2](sampleCone(pc.frame.lightDir.xyz, pc.frame.lightDir.w, rng), sampleCone(pc.frame.sunDir.xyz, pc.frame.sunDir.w, rng));
  vec3 lights[2] = vec3[2](pc.frame.lightRadiance.rgb * pc.frame.lightRadiance.w, pc.frame.sunIrradiance.rgb * pc.frame.environment.x);
  vec3 irradiance = vec3(0.0);
  for (int i = 0; i != 2; i++) {
    vec3 l = lightDirs[i];
    if (dot(l, e.geometricNormal) <= 0.0) {
      continue;
    }
    float NdotL = max(dot(e.shadingNormal, l), 0.0);
    irradiance += lights[i] * lightVisibility(origin, l) * NdotL * diffuseTransmission(NdotL, hasSpecular);
  }
  if ((pc.frame.realtimeFlags & kRealtime_ExitRay) == 0u) {
    return irradiance + environmentIrradiance(e.shadingNormal) * (ambientOcclusion(origin, e.geometricNormal, rng) * environmentTransmission);
  }
  vec3 dir = sampleCosine(e.shadingNormal, rng);
  if (dot(dir, e.geometricNormal) <= 0.0) {
    return irradiance;
  }
  uint triangle;
  uint material;
  vec2 bc;
  float t;
  vec3 hairThrough = hairVoxelTransmittance(origin, dir);
  if (!traceRay(origin, dir, 1e30, shadowMask(), triangle, bc, t, material)) {
    return irradiance + kPi * environmentFiltered(dir, 0.0) * environmentTransmission * hairThrough;
  }
  if ((pc.frame.realtimeFlags & kRealtime_ExitBounce) == 0u) {
    return irradiance;
  }
  Surface h = getSurface(triangle, bc, material);
  if (dot(h.geometricNormal, dir) > 0.0) {
    return irradiance;
  }
  vec3 hitOrigin = h.position + h.geometricNormal * (4.0 * pc.frame.rayOffset);
  vec3 hitIrradiance = environmentIrradiance(h.shadingNormal);
  for (int i = 0; i != 2; i++) {
    vec3 l = lightDirs[i];
    if (dot(l, h.geometricNormal) > 0.0) {
      hitIrradiance += lights[i] * lightVisibility(hitOrigin, l) * max(dot(h.shadingNormal, l), 0.0);
    }
  }
  return irradiance + h.albedo * hitIrradiance * environmentTransmission * hairThrough;
}

void shadeSurface(ivec2 pixel, uint material, uint triangle, vec2 bc, bool isCoat) {
  Surface s = getSurface(triangle, bc, material);
  vec3 v = normalize(pc.frame.cameraPos.xyz - s.position);
  if (material != kMaterial_Cornea && dot(s.geometricNormal, v) <= 0.0) {
    out_Scatter = vec4(0.0);
    out_Surface = vec4(0.0);
    out_Albedo = vec4(0.0);
    out_Features0 = vec4(0.0);
    out_Features1 = vec4(0.0);
    out_Walk = vec4(0.0);
    out_Strands = vec4(0.0);
    return;
  }
  if (dot(s.geometricNormal, v) < 0.0) {
    s.geometricNormal = -s.geometricNormal;
    s.normal = -s.normal;
    s.shadingNormal = -s.shadingNormal;
  }
  if (material == kMaterial_Cornea) {
    float reflectance = dielectricReflectance(clamp(dot(s.normal, v), 0.0, 1.0), s.ior) * s.coverage;
    vec3 r = reflect(-v, s.normal);
    vec3 lights = (dot(r, pc.frame.lightDir.xyz) >= pc.frame.lightDir.w ? pc.frame.lightRadiance.rgb : vec3(0.0)) +
                  (dot(r, pc.frame.sunDir.xyz) >= pc.frame.sunDir.w
                       ? pc.frame.sunIrradiance.rgb * (pc.frame.environment.x / (2.0 * kPi * (1.0 - pc.frame.sunDir.w)))
                       : vec3(0.0));
    if (isCoat && dot(lights, lights) > 0.0) {
      lights *= lightVisibility(s.position + s.geometricNormal * (4.0 * pc.frame.rayOffset), r);
    }
    vec3 reflected = environmentFiltered(r, 0.0) + lights;
    out_Scatter = vec4(0.0);
    out_Surface = vec4(reflectance * reflected, reflectance);
    out_Albedo = vec4(0.0);
    out_Features0 = vec4(0.0);
    out_Features1 = vec4(0.0);
    out_Walk = vec4(dot(s.normal, normalize(pc.frame.cameraRight.xyz)),
                    dot(s.normal, normalize(pc.frame.cameraUp.xyz)),
                    dot(s.position - pc.frame.cameraPos.xyz, normalize(pc.frame.cameraForward.xyz)),
                    1.0);
    out_Strands = vec4(reflectance * reflected, reflectance);
    return;
  }
  float NdotV = dot(s.shadingNormal, v);
  if (NdotV < 0.01) {
    s.shadingNormal = normalize(s.shadingNormal + v * (0.01 - NdotV));
  }
  uint rng = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + pc.frame.frameSeed * 26699u;
  pcg(rng);
  float offset = 4.0 * pc.frame.rayOffset;
  vec3 origin = s.position + s.geometricNormal * offset;
  vec3 lightDirs[2] = vec3[2](sampleCone(pc.frame.lightDir.xyz, pc.frame.lightDir.w, rng), sampleCone(pc.frame.sunDir.xyz, pc.frame.sunDir.w, rng));
  vec3 lights[2] = vec3[2](pc.frame.lightRadiance.rgb * pc.frame.lightRadiance.w, pc.frame.sunIrradiance.rgb * pc.frame.environment.x);
  if (material == kMaterial_Hair) {
    uint segment = (triangle - pc.frame.firstTriangle[material]) / 6u;
    rng = (segment * 2654435761u + 12345u) ^ 0x9E3779B9u;
    pcg(rng);
    vec3 bounce = vec3(0.0);
    float bounceDistance = kHairSkinRange;
    vec3 dirs[3];
    hairRayDirections(dirs);
    vec3 counts = hairCountStrands(s.position, dirs);
    uint bounceTriangle;
    uint bounceMaterial;
    vec2 bounceBC;
    float hitDistance;
    if (traceRay(s.position - v * kHairOffset, -v, kHairSkinRange, kMask_Skin, bounceTriangle, bounceBC, hitDistance, bounceMaterial)) {
      Surface k = getSurface(bounceTriangle, bounceBC, bounceMaterial);
      vec3 bounceOrigin = k.position + k.geometricNormal * offset;
      vec3 irradiance = environmentIrradiance(k.shadingNormal) * ambientOcclusion(bounceOrigin, k.geometricNormal, rng);
      for (int i = 0; i != 2; i++) {
        if (dot(lightDirs[i], k.geometricNormal) > 0.0) {
          irradiance += lights[i] * lightVisibility(bounceOrigin, lightDirs[i]) * max(dot(k.shadingNormal, lightDirs[i]), 0.0);
        }
      }
      vec3 tint = s.albedo / max(dot(0.5 * (pc.frame.hairColors[0].rgb + pc.frame.hairColors[1].rgb), vec3(1.0 / 3.0)), 1e-3);
      bounce = k.albedo * irradiance * tint * exp(-hitDistance / kHairSkinFalloff);
      bounceDistance = hitDistance;
    }
    out_Scatter = vec4(dot(s.normal, v) > 0.0 ? s.normal : s.geometricNormal, 0.25);
    out_Surface = vec4(counts, 1.0);
    out_Albedo = vec4(s.albedo, 1.0);
    out_Features0 = vec4(dot(s.tangent, normalize(pc.frame.cameraRight.xyz)),
                         dot(s.tangent, normalize(pc.frame.cameraUp.xyz)),
                         -dot(s.tangent, normalize(pc.frame.cameraForward.xyz)),
                         1.0);
    out_Features1 = vec4(0.0, bounceDistance, (float(material) + 0.5) / 8.0, dot(s.position - pc.frame.cameraPos.xyz, normalize(pc.frame.cameraForward.xyz)));
    out_Walk = vec4(float(segment & 2047u), float(segment >> 11u), s.intercept, 1.0);
    out_Strands = vec4(bounce, 1.0);
    return;
  }
  bool hasSpecular = (pc.frame.flags & kFlag_Specular) != 0u && material != kMaterial_Eye && material != kMaterial_Cloth;
  bool isScattering = material == kMaterial_Skin && pc.frame.mode == kMode_Subsurface;
  bool isCoated = material == kMaterial_Eye && pc.frame.cornea.y > 0.0;
  vec3 direct = vec3(0.0);
  vec3 transmitted = vec3(0.0);
  vec3 specular = vec3(0.0);
  for (int i = 0; i != 2; i++) {
    vec3 l = lightDirs[i];
    if (dot(l, s.geometricNormal) <= 0.0) {
      continue;
    }
    vec3 light = lights[i] * lightVisibility(origin, l);
    float NdotL = max(dot(s.shadingNormal, l), 0.0);
    direct += light * NdotL * diffuseTransmission(NdotL, hasSpecular) * (isCoated ? 1.0 - dielectricReflectance(NdotL, pc.frame.cornea.x) : 1.0);
    specular += hasSpecular ? light * specularBRDF(s.shadingNormal, v, l) * NdotL : vec3(0.0);
  }
  uint exitTriangle;
  uint exitMaterial;
  vec2 exitBC;
  float thickness;
  bool isDenoised = (pc.frame.realtimeFlags & kRealtime_Denoise) != 0u;
  uint walkOffset = pc.frame.frameSeed & 3u;
  bool isWalkPixel = !isDenoised || (uvec2(pixel) & 1u) == uvec2(walkOffset & 1u, walkOffset >> 1u);
  uint numWalks = isScattering && isWalkPixel ? (pc.frame.realtimeFlags >> 8u) & 127u : 0u;
  bool hasTransmission = isScattering && (numWalks == 0u || isDenoised) && (pc.frame.realtimeFlags & kRealtime_Transmission) != 0u;
  if (hasTransmission &&
      traceRay(s.position - s.geometricNormal * offset, -s.geometricNormal, 0.05, kMask_Skin, exitTriangle, exitBC, thickness, exitMaterial)) {
    Surface exit = getSurface(exitTriangle, exitBC, exitMaterial);
    vec3 n = dot(exit.geometricNormal, s.geometricNormal) > 0.0 ? -exit.geometricNormal : exit.geometricNormal;
    vec3 e = exp(-burleyShape(s.albedo) * (thickness + offset) / 3.0);
    vec3 profile = 0.25 * (e * e * e + 3.0 * e);
    for (int i = 0; i != 2; i++) {
      float NdotL = dot(n, lightDirs[i]);
      if (NdotL > 0.0) {
        transmitted += profile * lights[i] * lightVisibility(exit.position + n * offset, lightDirs[i]) * NdotL *
                       diffuseTransmission(NdotL, (pc.frame.flags & kFlag_Specular) != 0u);
      }
    }
  }
  float occlusion = ambientOcclusion(origin, s.geometricNormal, rng);
  float f0 = pc.frame.specular.w;
  float coatF0 = dielectricReflectance(1.0, pc.frame.cornea.x);
  float environmentTransmission = hasSpecular ? sqrt(1.0 - (f0 + (1.0 - f0) / 21.0)) : isCoated ? 1.0 - (coatF0 + (1.0 - coatF0) / 21.0) : 1.0;
  vec3 irradiance = direct + transmitted + environmentIrradiance(s.shadingNormal) * (occlusion * environmentTransmission);
  specular += hasSpecular ? specularEnvironment(s.shadingNormal, v, occlusion) : vec3(0.0);
  vec3 diffuse = s.albedo * irradiance / kPi;
  vec3 walked = vec3(0.0);
  if (numWalks > 0u) {
    vec3 sum = vec3(0.0);
    for (uint i = 0u; i != numWalks; i++) {
      Surface exit;
      vec3 weight;
      if (randomWalk(s, rng, exit, weight)) {
        sum += weight * exitIrradiance(exit, rng, hasSpecular, environmentTransmission);
      }
    }
    walked = sum / (float(numWalks) * kPi);
    diffuse = isDenoised ? diffuse : walked;
  }
  float viewTransmission = diffuseTransmission(max(dot(s.shadingNormal, v), 0.0), hasSpecular);
  vec3 luminance = vec3(0.2126, 0.7152, 0.0722);
  vec3 viewNormal = vec3(dot(s.shadingNormal, normalize(pc.frame.cameraRight.xyz)),
                         dot(s.shadingNormal, normalize(pc.frame.cameraUp.xyz)),
                         -dot(s.shadingNormal, normalize(pc.frame.cameraForward.xyz)));
  out_Albedo = vec4(s.albedo, 1.0);
  out_Scatter = vec4(diffuse, isScattering && (numWalks == 0u || isDenoised) ? 1.0 : 0.5);
  out_Walk = vec4(walked * viewTransmission, 1.0);
  out_Strands = vec4(0.0);
  out_Surface = vec4(specular, viewTransmission);
  out_Features0 = vec4(viewNormal, occlusion);
  out_Features1 = vec4(dot(direct, luminance),
                       dot(transmitted, luminance),
                       (float(material) + 0.5) / 8.0,
                       dot(s.position - pc.frame.cameraPos.xyz, normalize(pc.frame.cameraForward.xyz)));
}
)";

const char* kCodeResolveFS = R"(
layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;
layout (location=1) out vec4 out_Diffuse;

vec3 subsurface(ivec2 pixel, float depth, vec3 center) {
  vec3 shape = burleyShape(texelFetch(kTextures2D[pc.frame.texGAlbedo], pixel, 0).rgb);
  float shapeMin = min(shape.r, min(shape.g, shape.b));
  vec3 p = worldPosition(vec2(pixel) + 0.5, depth);
  float viewDepth = max(dot(p - pc.frame.cameraPos.xyz, normalize(pc.frame.cameraForward.xyz)), 1e-4);
  float pixelsPerMeter = pc.frame.realtime.y / viewDepth;
  uint numSamples = uint(pc.frame.realtime.x);
  if (numSamples == 0u || pixelsPerMeter < 0.5 * shapeMin) {
    return center;
  }
  uint rng = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + pc.frame.frameSeed * 26699u;
  pcg(rng);
  float rotation = 2.0 * kPi * rand(rng);
  float offset = rand(rng);
  vec3 weights = shape / shapeMin;
  vec3 sum = center * weights;
  ivec2 size = ivec2(pc.frame.resolution);
  for (uint i = 0u; i != numSamples; i++) {
    float r = sampleBurley((float(i) + offset) / float(numSamples), 1.0 / shapeMin);
    float phi = rotation + float(i) * 2.39996323;
    ivec2 q = ivec2(floor(vec2(pixel) + 0.5 + r * pixelsPerMeter * vec2(cos(phi), sin(phi))));
    if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
      continue;
    }
    vec4 value = texelFetch(kTextures2D[pc.frame.texScatter], q, 0);
    if (value.a < 0.75) {
      continue;
    }
    float distance = length(worldPosition(vec2(q) + 0.5, texelFetch(kTextures2D[pc.frame.texDepth], q, 0).r) - p);
    vec3 w = burleyPdf(distance, shape) / burleyPdf(r, vec3(shapeMin)).x;
    sum += w * value.rgb;
    weights += w;
  }
  return sum / weights;
}

bool isEye(ivec2 pixel) {
  return uint(texelFetch(kTextures2D[pc.frame.texFeatures1], pixel, 0).z * 8.0) == kMaterial_Eye;
}

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  float depth = texelFetch(kTextures2D[pc.frame.texDepth], pixel, 0).r;
  if (depth >= 1.0) {
    vec3 d = normalize(worldPosition(gl_FragCoord.xy, 1.0) - pc.frame.cameraPos.xyz);
    out_FragColor = vec4(environment(d) * pc.frame.environment.w, 1.0);
    out_Diffuse = vec4(0.0);
    return;
  }
  vec4 scatter = texelFetch(kTextures2D[pc.frame.texScatter], pixel, 0);
  vec4 surface = texelFetch(kTextures2D[pc.frame.texSurface], pixel, 0);
  if (abs(scatter.a - 0.25) < 0.1) {
    vec3 radiance = vec3(0.0);
    vec3 p = worldPosition(vec2(pixel) + 0.5, depth);
    vec3 bounce = texelFetch(kTextures2D[pc.frame.texStrands], pixel, 0).rgb;
    vec3 counts = surface.rgb;
    vec3 f0 = texelFetch(kTextures2D[pc.frame.texFeatures0], pixel, 0).xyz;
    vec3 tangent = normalize(normalize(pc.frame.cameraRight.xyz) * f0.x + normalize(pc.frame.cameraUp.xyz) * f0.y - normalize(pc.frame.cameraForward.xyz) * f0.z);
    vec3 albedo = texelFetch(kTextures2D[pc.frame.texGAlbedo], pixel, 0).rgb;
    vec3 v = normalize(pc.frame.cameraPos.xyz - p);
    radiance = hairSampleRadiance(albedo, tangent, v, counts) + kHairSkinBounce * bounce;
    out_FragColor = vec4(radiance, 1.0);
    out_Diffuse = vec4(radiance, scatter.a);
    return;
  }
  vec4 coat = texelFetch(kTextures2D[pc.frame.texStrands], pixel, 0);
  if (coat.a > 0.0 && isEye(pixel)) {
    vec4 shell = texelFetch(kTextures2D[pc.frame.texWalk], pixel, 0);
    vec3 forward = normalize(pc.frame.cameraForward.xyz);
    vec3 base = worldPosition(vec2(pixel) + 0.5, depth);
    vec3 ray = normalize(base - pc.frame.cameraPos.xyz);
    vec3 entry = pc.frame.cameraPos.xyz + ray * (shell.z / dot(ray, forward));
    vec3 n = normalize(normalize(pc.frame.cameraRight.xyz) * shell.x + normalize(pc.frame.cameraUp.xyz) * shell.y -
                       forward * sqrt(max(0.0, 1.0 - dot(shell.xy, shell.xy))));
    vec3 refracted = refract(ray, n, 1.0 / pc.frame.cornea.x);
    vec4 from = pc.frame.viewProj * vec4(base, 1.0);
    vec4 to = pc.frame.viewProj * vec4(entry + refracted * distance(base, entry), 1.0);
    vec2 delta = (to.xy / to.w - from.xy / from.w) * vec2(0.5, -0.5) * pc.frame.resolution;
    vec2 source = vec2(pixel) + delta;
    ivec2 corner = ivec2(floor(source));
    vec2 f = source - vec2(corner);
    vec4 diffuseSum = vec4(0.0);
    vec3 specularSum = vec3(0.0);
    for (int t = 0; t != 4; t++) {
      ivec2 q = clamp(corner + ivec2(t & 1, t >> 1), ivec2(0), ivec2(pc.frame.resolution) - 1);
      float w = ((t & 1) != 0 ? f.x : 1.0 - f.x) * ((t >> 1) != 0 ? f.y : 1.0 - f.y);
      if (!isEye(q)) {
        continue;
      }
      vec4 baseSurface = texelFetch(kTextures2D[pc.frame.texSurface], q, 0);
      diffuseSum += w * vec4(texelFetch(kTextures2D[pc.frame.texScatter], q, 0).rgb * baseSurface.a, 1.0);
      specularSum += w * baseSurface.rgb;
    }
    vec3 diffuse = (diffuseSum.a > 1e-3 ? diffuseSum.rgb / diffuseSum.a : scatter.rgb * surface.a) * (1.0 - coat.a);
    vec3 specular = (diffuseSum.a > 1e-3 ? specularSum / diffuseSum.a : surface.rgb) * (1.0 - coat.a);
    out_FragColor = vec4(coat.rgb + specular + diffuse, 1.0);
    out_Diffuse = vec4(diffuse, scatter.a);
    return;
  }
  vec3 diffuse = (scatter.a > 0.75 ? subsurface(pixel, depth, scatter.rgb) : scatter.rgb) * surface.a;
  out_FragColor = vec4((scatter.a < 0.375 ? vec3(0.0) : surface.rgb) + diffuse, 1.0);
  out_Diffuse = vec4(diffuse, scatter.a);
}
)";

const char* kCodeDenoiseGatherCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout (set = 0, binding = 0) uniform texture2D kTextures2D[];

#if GRAPH
layout(std430, buffer_reference) writeonly buffer OutFloats {
  uint v[];
};
#elif HWC
layout(std430, buffer_reference) writeonly buffer OutFloats {
  uvec4 v[];
};
#else
layout(std430, buffer_reference) writeonly buffer OutFloats {
  float v[];
};
#endif

struct WalkTexel {
  vec4 walk;
  float depth;
  float residual[3];
};

layout(std430, buffer_reference) buffer WalkHistory {
  WalkTexel v[];
};

layout(push_constant) uniform constants {
  OutFloats inputs;
  uint texWalk;
  uint texDiffuse;
  uint texAlbedo;
  uint texFeatures0;
  uint texFeatures1;
  int width;
  int height;
  int widthHalf;
  int heightHalf;
  uint walkOffset;
  WalkHistory historyIn;
  WalkHistory historyOut;
  uint texMotion;
} pc;

const float kMaxHistory = 32.0;

vec4 previousWalk(ivec2 block, float viewDepth) {
  if ((pc.walkOffset & 4u) != 0u) {
    return vec4(0.0);
  }
  ivec2 center = min(block * 2 + 1, ivec2(pc.width, pc.height) - 1);
  vec2 uv = vec2(block * 2 + 1) / vec2(pc.width, pc.height);
  vec3 motion = texelFetch(kTextures2D[pc.texMotion], center, 0).xyz;
  vec2 previousUv = uv - motion.xy;
  vec4 previous = vec4(0.0, 0.0, 0.0, motion.z > 0.0 ? motion.z : viewDepth);
  vec2 src = previousUv * vec2(pc.width, pc.height) * 0.5 - 0.5;
  ivec2 i0 = ivec2(floor(src));
  vec2 f = src - vec2(i0);
  vec4 sum = vec4(0.0);
  float total = 0.0;
  for (int t = 0; t != 4; t++) {
    ivec2 q = i0 + ivec2(t & 1, t >> 1);
    if (q.x < 0 || q.y < 0 || q.x >= pc.widthHalf || q.y >= pc.heightHalf) {
      continue;
    }
    WalkTexel texel = pc.historyIn.v[q.y * pc.widthHalf + q.x];
    float w = ((t & 1) != 0 ? f.x : 1.0 - f.x) * ((t >> 1) != 0 ? f.y : 1.0 - f.y);
    if (texel.walk.w > 0.0 && abs(texel.depth - previous.w) < 0.05 * previous.w) {
      sum += w * texel.walk;
      total += w;
    }
  }
  return total > 0.01 ? sum / total : vec4(0.0);
}

void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= pc.widthHalf || p.y >= pc.heightHalf) {
    return;
  }
  ivec2 walkPixel = p * 2 + ivec2(pc.walkOffset & 1u, (pc.walkOffset >> 1u) & 1u);
  vec3 pickedWalk = vec3(0.0);
  bool hasWalk = false;
  float sum[16];
  for (int i = 0; i != 16; i++) {
    sum[i] = 0.0;
  }
  float coverage = 0.0;
  vec3 pickedLinear = vec3(0.0);
  vec3 profileLinear = vec3(0.0);
  float depthSum = 0.0;
  for (int dy = 0; dy != 2; dy++) {
    for (int dx = 0; dx != 2; dx++) {
      ivec2 f = p * 2 + ivec2(dx, dy);
      if (f.x >= pc.width || f.y >= pc.height) {
        continue;
      }
      vec4 albedo = texelFetch(kTextures2D[pc.texAlbedo], f, 0);
      vec4 f1 = texelFetch(kTextures2D[pc.texFeatures1], f, 0);
      if (albedo.a <= 0.5 || uint(f1.z * 8.0) != 0u) {
        continue;
      }
      vec3 a = max(albedo.rgb, vec3(0.02));
      vec3 walked = log(texelFetch(kTextures2D[pc.texWalk], f, 0).rgb / a + 1e-3);
      vec3 profile = log(texelFetch(kTextures2D[pc.texDiffuse], f, 0).rgb / a + 1e-3);
      vec4 f0 = texelFetch(kTextures2D[pc.texFeatures0], f, 0);
      pickedLinear = f == walkPixel ? texelFetch(kTextures2D[pc.texWalk], f, 0).rgb / a : pickedLinear;
      profileLinear += texelFetch(kTextures2D[pc.texDiffuse], f, 0).rgb / a;
      depthSum += f1.w;
      pickedWalk = f == walkPixel ? walked : pickedWalk;
      hasWalk = hasWalk || f == walkPixel;
      float values[16] = float[16](walked.r, walked.g, walked.b, profile.r, profile.g, profile.b, f0.x, f0.y, f0.z, f0.w, log(1.0 + f1.x), a.r, a.g, a.b,
                                   1.0, log(max(f1.w, 1e-3)));
      for (int i = 0; i != 16; i++) {
        sum[i] += values[i];
      }
      coverage += 1.0;
    }
  }
  for (int i = 0; i != 3; i++) {
    sum[i] = hasWalk ? pickedWalk[i] * coverage : sum[3 + i];
  }
  vec4 history = vec4(0.0);
  if (coverage > 0.0) {
    vec3 current = hasWalk ? pickedLinear : profileLinear / coverage;
    float viewDepth = depthSum / coverage;
    vec4 previous = previousWalk(p, viewDepth);
    float alpha = max(1.0 / (previous.w + 1.0), 1.0 / kMaxHistory);
    float samples = 1.0 / ((1.0 - alpha) * (1.0 - alpha) / max(previous.w, 1e-6) + alpha * alpha);
    history = vec4(mix(previous.rgb, current, alpha), previous.w > 0.0 ? samples : 1.0);
    pc.historyOut.v[p.y * pc.widthHalf + p.x] =
      WalkTexel(history, viewDepth, float[3](sum[3] / coverage, sum[4] / coverage, sum[5] / coverage));
  } else {
    pc.historyOut.v[p.y * pc.widthHalf + p.x] = WalkTexel(vec4(0.0), 0.0, float[3](0.0, 0.0, 0.0));
  }
  float values[INPUTS];
  for (int i = 0; i != INPUTS; i++) {
    values[i] = i < 16 && coverage > 0.0 ? sum[i] / coverage : 0.0;
  }
  values[14] = 0.25 * coverage;
#if INPUTS > 16
  if (coverage > 0.0) {
    values[16] = log(history.r + 1e-3);
    values[17] = log(history.g + 1e-3);
    values[18] = log(history.b + 1e-3);
    values[19] = log2(history.w) / 6.0;
  }
#endif
#if GRAPH
  const vec2 kLog = vec2(-7.0, 4.5);
  const vec2 kUnit = vec2(0.0, 1.0);
  const vec2 ranges[20] = vec2[20](kLog, kLog, kLog, vec2(-7.0, 1.5), vec2(-7.0, 1.5), vec2(-7.0, 1.5), kUnit, kUnit, kUnit, kUnit,
                                   vec2(0.0, 2.0), kUnit, kUnit, kUnit, kUnit, vec2(-4.5, 0.5), kLog, kLog, kLog, kUnit);
  for (int i = 0; i != INPUTS / 4; i++) {
    uint word = 0u;
    for (int c = 0; c != 4; c++) {
      int k = 4 * i + c;
      float byte = k >= 6 && k <= 8 ? 128.0 + floor(clamp(values[k], -1.0, 1.0) * 127.0 + 0.5)
                                    : floor(clamp((values[k] - ranges[k].x) / (ranges[k].y - ranges[k].x), 0.0, 1.0) * 255.0 + 0.5);
      word |= (uint(int(byte) - 128) & 0xFFu) << (8 * c);
    }
    pc.inputs.v[(p.y * pc.widthHalf + p.x) * 6 + i] = word;
  }
  uint fine = 0x80000000u;
  for (int c = 0; c != 3; c++) {
    float byte = 128.0 + floor(clamp(values[16 + c] - values[3 + c], -1.5, 1.5) / 1.5 * 127.0 + 0.5);
    fine |= (uint(int(byte) - 128) & 0xFFu) << (8 * c);
  }
  pc.inputs.v[(p.y * pc.widthHalf + p.x) * 6 + 5] = fine;
#elif HWC
  float x[HWC];
  for (int i = 0; i != HWC; i++) {
    x[i] = i < INPUTS ? values[i] : 0.0;
  }
  int base = ((p.y + 1) * (pc.widthHalf + 2) + p.x + 1) * (HWC / 8);
  for (int i = 0; i != HWC / 8; i++) {
    pc.inputs.v[base + i] = uvec4(packHalf2x16(vec2(x[8 * i], x[8 * i + 1])),
                                  packHalf2x16(vec2(x[8 * i + 2], x[8 * i + 3])),
                                  packHalf2x16(vec2(x[8 * i + 4], x[8 * i + 5])),
                                  packHalf2x16(vec2(x[8 * i + 6], x[8 * i + 7])));
  }
#else
  int n = pc.widthHalf * pc.heightHalf;
  int index = p.y * pc.widthHalf + p.x;
  for (int i = 0; i != INPUTS; i++) {
    pc.inputs.v[i * n + index] = values[i];
  }
#endif
}
)";

const char* kCodeDenoiseMaskCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

struct WalkTexel {
  vec4 walk;
  float depth;
  float residual[3];
};

layout(std430, buffer_reference) readonly buffer WalkHistory {
  WalkTexel v[];
};

layout(std430, buffer_reference) buffer Mask {
  uint v[];
};

layout(push_constant) uniform constants {
  WalkHistory history;
  Mask cells;
  Mask mask;
  int width;
  int height;
  int maskWidth;
  int maskHeight;
  int radius;
} pc;

void main() {
  const ivec2 c = ivec2(gl_GlobalInvocationID.xy);
  if (c.x >= pc.maskWidth || c.y >= pc.maskHeight) {
    return;
  }
#if PASS == 0
  uint isSkin = 0u;
  for (int y = 8 * c.y; y != min(8 * c.y + 8, pc.height); y++) {
    for (int x = 8 * c.x; x != min(8 * c.x + 8, pc.width); x++) {
      isSkin |= pc.history.v[y * pc.width + x].depth > 0.0 ? 1u : 0u;
    }
  }
  pc.cells.v[c.y * pc.maskWidth + c.x] = isSkin;
#else
  int d = pc.radius + 1;
  for (int y = max(c.y - pc.radius, 0); y <= min(c.y + pc.radius, pc.maskHeight - 1); y++) {
    for (int x = max(c.x - pc.radius, 0); x <= min(c.x + pc.radius, pc.maskWidth - 1); x++) {
      if (pc.cells.v[y * pc.maskWidth + x] != 0u) {
        d = min(d, max(abs(x - c.x), abs(y - c.y)));
      }
    }
  }
  pc.mask.v[c.y * pc.maskWidth + c.x] = uint(d);
#endif
}
)";

const char* kCodeDenoiseConvCS = R"(
layout (local_size_x = 16, local_size_y = 16) in;

layout(std430, buffer_reference) readonly buffer Floats {
  float v[];
};

layout(std430, buffer_reference) writeonly buffer OutFloats {
  float v[];
};

layout(std430, buffer_reference) readonly buffer Vec4s {
  vec4 v[];
};

layout(std430, buffer_reference) readonly buffer Mask {
  uint v[];
};

bool isSkipped(Mask mask, ivec2 maskSize, ivec2 origin, ivec2 size) {
  if (maskSize.x == 0) {
    return false;
  }
  const ivec2 c0 = (origin << LEVEL) >> 3;
  const ivec2 c1 = min((((origin + size) << LEVEL) - 1) >> 3, maskSize - 1);
  for (int y = c0.y; y <= c1.y; y++) {
    for (int x = c0.x; x <= c1.x; x++) {
      if (mask.v[y * maskSize.x + x] <= uint(MASK_T)) {
        return false;
      }
    }
  }
  return true;
}

layout(push_constant) uniform constants {
  Floats inA;
  Floats inB;
  Vec4s weights;
  OutFloats outputs;
  Floats residual;
  Mask mask;
  int width;
  int height;
  int widthA;
  int heightA;
  int maskWidth;
  int maskHeight;
} pc;

#define CIN (CA + CB)
#define TILE (16 + K - 1)
#define CHUNK 8

shared float tile[CHUNK * TILE * TILE];

float loadA(int c, ivec2 q) {
  int plane = c * pc.widthA * pc.heightA;
#if MODE == 0
  return pc.inA.v[plane + q.y * pc.widthA + q.x];
#elif MODE == 1
  int i = plane + 2 * q.y * pc.widthA + 2 * q.x;
  return 0.25 * (pc.inA.v[i] + pc.inA.v[i + 1] + pc.inA.v[i + pc.widthA] + pc.inA.v[i + pc.widthA + 1]);
#else
  vec2 src = max((vec2(q) + 0.5) * 0.5 - 0.5, vec2(0.0));
  ivec2 i0 = ivec2(src);
  ivec2 i1 = min(i0 + 1, ivec2(pc.widthA - 1, pc.heightA - 1));
  vec2 f = src - vec2(i0);
  float a = pc.inA.v[plane + i0.y * pc.widthA + i0.x];
  float b = pc.inA.v[plane + i0.y * pc.widthA + i1.x];
  float c0 = pc.inA.v[plane + i1.y * pc.widthA + i0.x];
  float d = pc.inA.v[plane + i1.y * pc.widthA + i1.x];
  return mix(mix(a, b, f.x), mix(c0, d, f.x), f.y);
#endif
}

float loadInput(int c, ivec2 q) {
  if (c >= CIN || q.x < 0 || q.y < 0 || q.x >= pc.width || q.y >= pc.height) {
    return 0.0;
  }
#if CB > 0
  if (c >= CA) {
    return pc.inB.v[((c - CA) * pc.height + q.y) * pc.width + q.x];
  }
#endif
  return loadA(c, q);
}

void main() {
  if (isSkipped(pc.mask, ivec2(pc.maskWidth, pc.maskHeight), ivec2(gl_WorkGroupID.xy) * 16, ivec2(16))) {
    return;
  }
  ivec2 local = ivec2(gl_LocalInvocationID.xy);
  ivec2 origin = ivec2(gl_WorkGroupID.xy) * 16 - K / 2;
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  int lane = int(gl_LocalInvocationIndex);
  int group = int(gl_WorkGroupID.z) * GROUP;
  vec4 acc[GROUP];
  for (int o = 0; o != GROUP; o++) {
    acc[o] = pc.weights.v[BOFF + min(group + o, COUT4 - 1)];
  }
  for (int c0 = 0; c0 < CIN; c0 += CHUNK) {
    barrier();
    for (int i = lane; i < CHUNK * TILE * TILE; i += 256) {
      int c = i / (TILE * TILE);
      int r = i - c * TILE * TILE;
      tile[i] = loadInput(c0 + c, origin + ivec2(r % TILE, r / TILE));
    }
    barrier();
    for (int c = 0; c != CHUNK; c++) {
      if (c0 + c >= CIN) {
        break;
      }
      for (int ky = 0; ky != K; ky++) {
        for (int kx = 0; kx != K; kx++) {
          float x = tile[(c * TILE + local.y + ky) * TILE + local.x + kx];
          int w = WOFF + (((c0 + c) * K + ky) * K + kx) * COUT4 + group;
          for (int o = 0; o != GROUP; o++) {
            acc[o] += x * pc.weights.v[w + o];
          }
        }
      }
    }
  }
  if (p.x >= pc.width || p.y >= pc.height) {
    return;
  }
  int n = pc.width * pc.height;
  int index = p.y * pc.width + p.x;
  for (int j = 0; j != 4 * GROUP; j++) {
    int o = 4 * group + j;
    if (o >= COUT) {
      break;
    }
    float v = acc[j / 4][j % 4];
#if RESIDUAL
    v += pc.residual.v[(3 + o) * n + index];
#endif
#if RELU
    v = max(v, 0.0);
#endif
    pc.outputs.v[o * n + index] = v;
  }
}
)";

const char* kCodeDenoiseComposeFS = R"(
#extension GL_EXT_buffer_reference : require
#if GRAPH
#extension GL_EXT_shader_16bit_storage : require
layout(std430, buffer_reference) readonly buffer Shorts {
  int16_t v[];
};
layout(std430, buffer_reference) readonly buffer Words {
  uint v[];
};
#elif HWC
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(std430, buffer_reference) readonly buffer Halves {
  float16_t v[];
};
#endif

layout(std430, buffer_reference) readonly buffer Floats {
  float v[];
};

struct WalkTexel {
  vec4 walk;
  float depth;
  float residual[3];
};

layout(std430, buffer_reference) readonly buffer WalkHistory {
  WalkTexel v[];
};

layout(push_constant) uniform constants {
  vec2 clipRotation;
#if GRAPH
  Shorts prediction;
  Words inputs;
#elif HWC
  Floats prediction;
  Halves inputs;
#else
  Floats prediction;
  Floats inputs;
#endif
  uint texColor;
  uint texDiffuse;
  uint texAlbedo;
  uint texFeatures1;
  int widthHalf;
  int heightHalf;
  WalkHistory aux;
} pc;

layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;
layout (location=1) out vec4 out_Diffuse;

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  vec4 color = texelFetch(kTextures2D[pc.texColor], pixel, 0);
  vec4 diffuse = texelFetch(kTextures2D[pc.texDiffuse], pixel, 0);
  vec4 albedo = texelFetch(kTextures2D[pc.texAlbedo], pixel, 0);
  vec4 f1 = texelFetch(kTextures2D[pc.texFeatures1], pixel, 0);
  out_FragColor = color;
  out_Diffuse = diffuse;
  if (albedo.a <= 0.5 || uint(f1.z * 8.0) != 0u) {
    return;
  }
  vec2 src = max((vec2(pixel) + 0.5) * 0.5 - 0.5, vec2(0.0));
  ivec2 i0 = ivec2(src);
  ivec2 i1 = min(i0 + 1, ivec2(pc.widthHalf - 1, pc.heightHalf - 1));
  vec2 f = src - vec2(i0);
  ivec2 taps[4] = ivec2[4](i0, ivec2(i1.x, i0.y), ivec2(i0.x, i1.y), i1);
  float weights[4] = float[4]((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  int n = pc.widthHalf * pc.heightHalf;
  vec3 sum = vec3(0.0);
  float total = 0.0;
  for (int t = 0; t != 4; t++) {
#if GRAPH
    int index = taps[t].y * pc.widthHalf + taps[t].x;
    float w = weights[t] * float(((pc.inputs.v[index * 6 + 3] >> 16) & 0xFFu) ^ 0x80u) / 255.0;
    vec3 residual = vec3(pc.aux.v[index].residual[0], pc.aux.v[index].residual[1], pc.aux.v[index].residual[2]);
    vec3 predicted = vec3(int(pc.prediction.v[index * 3]), int(pc.prediction.v[index * 3 + 1]), int(pc.prediction.v[index * 3 + 2])) *
                       OUTPUT_SCALE + residual;
#elif HWC
    int index = (taps[t].y + 1) * (pc.widthHalf + 2) + taps[t].x + 1;
    float w = weights[t] * float(pc.inputs.v[index * HWC + 14]);
    int at = index * PREDICTION;
    vec3 residual = vec3(pc.inputs.v[index * HWC + 3], pc.inputs.v[index * HWC + 4], pc.inputs.v[index * HWC + 5]);
    vec3 predicted = vec3(pc.prediction.v[at], pc.prediction.v[at + 1], pc.prediction.v[at + 2]) + residual;
#else
    int index = taps[t].y * pc.widthHalf + taps[t].x;
    float w = weights[t] * pc.inputs.v[14 * n + index];
    vec3 predicted = vec3(pc.prediction.v[index], pc.prediction.v[n + index], pc.prediction.v[2 * n + index]);
#endif
    if (w <= 0.0) {
      continue;
    }
    sum += w * max(exp(predicted) - 1e-3, vec3(0.0));
    total += w;
  }
  if (total <= 0.0) {
    return;
  }
  vec3 denoised = sum / total * max(albedo.rgb, vec3(0.02));
  out_FragColor = vec4(color.rgb - diffuse.rgb + denoised, 1.0);
  out_Diffuse = vec4(denoised, diffuse.a);
}
)";

const char* kCodeHairVoxelizeCS = R"(
layout (local_size_x = 64) in;

layout(std430, buffer_reference) readonly buffer Positions {
  float v[];
};

layout(std430, buffer_reference) readonly buffer Segments {
  uint v[];
};

layout(std430, buffer_reference) buffer Density {
  uint v[];
};

layout(push_constant) uniform constants {
  vec4 gridMin;
  Positions vertices;
  Segments segments;
  Density density;
  uint dimX;
  uint dimY;
  uint dimZ;
  uint count;
} pc;

vec3 hairPosition(uint i) {
  return vec3(pc.vertices.v[i * 8u + 0u], pc.vertices.v[i * 8u + 1u], pc.vertices.v[i * 8u + 2u]);
}

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) {
    return;
  }
  uint first = pc.segments.v[i];
  vec3 a0 = hairPosition(first);
  vec3 a = (a0 + hairPosition(first + 1u) + hairPosition(first + 2u)) / 3.0;
  vec3 b0 = hairPosition(first + 3u);
  vec3 b = (b0 + hairPosition(first + 4u) + hairPosition(first + 5u)) / 3.0;
  float len = distance(a, b);
  if (len <= 0.0) {
    return;
  }
  float voxel = pc.gridMin.w;
  float radius = 0.5 * (distance(a0, a) + distance(b0, b));
  uint numSamples = max(uint(ceil(2.0 * len / voxel)), 1u);
  float weight = len / float(numSamples) * 1.6540 * radius / (voxel * voxel) * 65536.0;
  ivec3 dims = ivec3(pc.dimX, pc.dimY, pc.dimZ);
  for (uint k = 0u; k != numSamples; k++) {
    vec3 g = (mix(a, b, (float(k) + 0.5) / float(numSamples)) - pc.gridMin.xyz) / voxel - 0.5;
    vec3 base = floor(g);
    vec3 f = g - base;
    for (int corner = 0; corner != 8; corner++) {
      ivec3 offset = ivec3(corner & 1, (corner >> 1) & 1, corner >> 2);
      ivec3 c = ivec3(base) + offset;
      if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, dims))) {
        continue;
      }
      vec3 w = mix(1.0 - f, f, vec3(offset));
      atomicAdd(pc.density.v[(uint(c.z) * pc.dimY + uint(c.y)) * pc.dimX + uint(c.x)], uint(weight * w.x * w.y * w.z + 0.5));
    }
  }
}
)";

const char* kCodeHairGridCS = R"(
layout (local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout (set = 0, binding = 2, r16f) uniform writeonly image3D kImages3D[];

layout(std430, buffer_reference) readonly buffer Density {
  uint v[];
};

layout(push_constant) uniform constants {
  Density density;
  uint dimX;
  uint dimY;
  uint dimZ;
  uint image;
} pc;

void main() {
  uvec3 p = gl_GlobalInvocationID;
  if (p.x >= pc.dimX || p.y >= pc.dimY || p.z >= pc.dimZ) {
    return;
  }
  imageStore(kImages3D[pc.image], ivec3(p), vec4(float(pc.density.v[(p.z * pc.dimY + p.y) * pc.dimX + p.x]) / 65536.0));
}
)";

const char* kCodeCoopExtensions = R"(
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
)";

const char* kCodeCoopConvCS = R"(
layout (local_size_x = BH * SG) in;

layout(std430, buffer_reference) readonly buffer Vectors {
  uvec4 v[];
};

layout(std430, buffer_reference) readonly buffer Halves {
  float16_t v[];
};

layout(std430, buffer_reference) readonly buffer Floats {
  float v[];
};

layout(std430, buffer_reference) readonly buffer Mask {
  uint v[];
};

bool isSkipped(Mask mask, ivec2 maskSize, ivec2 origin, ivec2 size) {
  if (maskSize.x == 0) {
    return false;
  }
  const ivec2 c0 = (origin << LEVEL) >> 3;
  const ivec2 c1 = min((((origin + size) << LEVEL) - 1) >> 3, maskSize - 1);
  for (int y = c0.y; y <= c1.y; y++) {
    for (int x = c0.x; x <= c1.x; x++) {
      if (mask.v[y * maskSize.x + x] <= uint(MASK_T)) {
        return false;
      }
    }
  }
  return true;
}

#if OUTF32
layout(std430, buffer_reference) writeonly buffer Outputs {
  float v[];
};
#else
layout(std430, buffer_reference) writeonly buffer Outputs {
  float16_t v[];
};
#endif

layout(push_constant) uniform constants {
  Vectors inA;
  Vectors inB;
  Vectors weights;
  Floats biases;
  Outputs outputs;
  Mask mask;
  int widthA;
  int heightA;
  int width;
  int height;
  int maskWidth;
  int maskHeight;
} pc;

#define MatA coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA>
#define MatB coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>
#define MatH coopmat<float16_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>

#define BW (ROWS * TM)
#define HW (BW + K - 1)
#define HH (BH + K - 1)

const uint kTilesN = NP / TN;
const uint kRow = CPA + CPB;
const uint kVectors = TK / 8u;

shared uvec4 tile[HH * HW * kVectors];
shared uvec4 weightTile[K * K * TK * NP / 8u];

void stageWeights(uint kc) {
  for (uint i = gl_LocalInvocationIndex; i < K * K * TK * NP / 8u; i += BH * SG) {
    const uint tap = i / (TK * NP / 8u);
    weightTile[i] = pc.weights.v[(WOFF + (tap * kRow + kc) * NP) / 8u + i % (TK * NP / 8u)];
  }
}

#if MODE == 0
#define STAGE_A stage(pc.inA, CPA, kc, x0, y0, stride)
#else
#define STAGE_A stageResampled(kc, x0, y0)
#endif

void stage(Vectors src, uint channels, uint kc, uint x0, uint y0, uint stride) {
  for (uint i = gl_LocalInvocationIndex; i < HH * HW * kVectors; i += BH * SG) {
    const uint v = i % kVectors;
    const uint pixel = i / kVectors;
    const uint x = x0 + pixel % HW + 1u - K / 2u;
    const uint y = y0 + pixel / HW + 1u - K / 2u;
    const bool isInside = x < stride && y < uint(pc.height) + 2u;
    tile[i] = isInside ? src.v[((y * stride + x) * channels + kc) / 8u + v] : uvec4(0u);
  }
}

uvec4 pack(vec4 lo, vec4 hi) {
  return uvec4(packHalf2x16(lo.xy), packHalf2x16(lo.zw), packHalf2x16(hi.xy), packHalf2x16(hi.zw));
}

void fetch(ivec2 q, uint v, inout vec4 lo, inout vec4 hi, float w) {
  const uvec4 value = pc.inA.v[(uint((q.y + 1) * (pc.widthA + 2) + q.x + 1) * CPA) / 8u + v];
  lo += w * vec4(unpackHalf2x16(value.x), unpackHalf2x16(value.y));
  hi += w * vec4(unpackHalf2x16(value.z), unpackHalf2x16(value.w));
}

void stageResampled(uint kc, uint x0, uint y0) {
  for (uint i = gl_LocalInvocationIndex; i < HH * HW * kVectors; i += BH * SG) {
    const uint pixel = i / kVectors;
    const ivec2 q = ivec2(x0 + pixel % HW, y0 + pixel / HW) - int(K / 2u);
    const uint v = (i % kVectors) + kc / 8u;
    vec4 lo = vec4(0.0);
    vec4 hi = vec4(0.0);
    if (q.x >= 0 && q.y >= 0 && q.x < pc.width && q.y < pc.height) {
#if MODE == 1
      fetch(2 * q, v, lo, hi, 0.25);
      fetch(2 * q + ivec2(1, 0), v, lo, hi, 0.25);
      fetch(2 * q + ivec2(0, 1), v, lo, hi, 0.25);
      fetch(2 * q + ivec2(1, 1), v, lo, hi, 0.25);
#else
      const vec2 src = max((vec2(q) + 0.5) * 0.5 - 0.5, vec2(0.0));
      const ivec2 i0 = ivec2(src);
      const ivec2 i1 = min(i0 + 1, ivec2(pc.widthA - 1, pc.heightA - 1));
      const vec2 f = src - vec2(i0);
      fetch(i0, v, lo, hi, (1.0 - f.x) * (1.0 - f.y));
      fetch(ivec2(i1.x, i0.y), v, lo, hi, f.x * (1.0 - f.y));
      fetch(ivec2(i0.x, i1.y), v, lo, hi, (1.0 - f.x) * f.y);
      fetch(i1, v, lo, hi, f.x * f.y);
#endif
    }
    tile[i] = pack(lo, hi);
  }
}

void main() {
  const uint stride = uint(pc.width) + 2u;
  const uint segments = uint(pc.width) / TM;
  const uint groups = (segments + ROWS - 1u) / ROWS;
  const uint bx = gl_WorkGroupID.x % groups;
  const uint x0 = bx * BW;
  const uint y0 = gl_WorkGroupID.x / groups * BH;
  const uint count = min(ROWS, segments - bx * ROWS);
  if (isSkipped(pc.mask, ivec2(pc.maskWidth, pc.maskHeight), ivec2(x0, y0), ivec2(count * TM, BH))) {
    return;
  }
  const uint passes = (BH + gl_NumSubgroups - 1u) / gl_NumSubgroups;
  for (uint pass = 0u; pass != passes; pass++) {
    const uint row = pass * gl_NumSubgroups + gl_SubgroupID;
    const uint y = y0 + row;
    const bool isActive = row < BH && y < uint(pc.height);
    MatC c[ROWS * kTilesN];
    [[unroll]] for (uint r = 0u; r != ROWS; r++) {
      [[unroll]] for (uint j = 0u; j != kTilesN; j++) {
        coopMatLoad(c[r * kTilesN + j], pc.biases.v, BOFF + j * TN, NP, gl_CooperativeMatrixLayoutRowMajor);
      }
    }
    for (uint kc = 0u; kc != kRow; kc += TK) {
      barrier();
#if CPB > 0
      if (kc >= CPA) {
        stage(pc.inB, CPB, kc - CPA, x0, y0, stride);
      } else {
        STAGE_A;
      }
#else
      STAGE_A;
#endif
      stageWeights(kc);
      barrier();
      if (!isActive) {
        continue;
      }
      for (uint tap = 0u; tap != K * K; tap++) {
        MatA a[ROWS];
        [[unroll]] for (uint r = 0u; r != ROWS; r++) {
          if (r < count) {
            coopMatLoad(a[r], tile, ((row + tap / K) * HW + r * TM + tap % K) * kVectors, kVectors, gl_CooperativeMatrixLayoutRowMajor);
          }
        }
        [[unroll]] for (uint j = 0u; j != kTilesN; j++) {
          MatB b;
          coopMatLoad(b, weightTile, (tap * TK * NP + j * TN) / 8u, NP / 8u, gl_CooperativeMatrixLayoutRowMajor);
          [[unroll]] for (uint r = 0u; r != ROWS; r++) {
            if (r < count) {
              c[r * kTilesN + j] = coopMatMulAdd(a[r], b, c[r * kTilesN + j]);
            }
          }
        }
      }
    }
    if (!isActive) {
      continue;
    }
    [[unroll]] for (uint r = 0u; r != ROWS; r++) {
      if (r >= count) {
        break;
      }
      const uint at = ((y + 1u) * stride + x0 + r * TM + 1u) * NP;
      [[unroll]] for (uint j = 0u; j != kTilesN; j++) {
#if RELU
        for (int i = 0; i < c[r * kTilesN + j].length(); i++) {
          c[r * kTilesN + j][i] = max(c[r * kTilesN + j][i], 0.0);
        }
#endif
#if OUTF32
        coopMatStore(c[r * kTilesN + j], pc.outputs.v, at + j * TN, NP, gl_CooperativeMatrixLayoutRowMajor);
#else
        MatH h = MatH(c[r * kTilesN + j]);
        coopMatStore(h, pc.outputs.v, at + j * TN, NP, gl_CooperativeMatrixLayoutRowMajor);
#endif
      }
    }
  }
}
)";


const char* kCodeSurfaceVS = R"(
layout (location=0) out vec3 out_Position;

invariant gl_Position;

void main() {
  Vertex v = pc.frame.vertices.vtx[gl_VertexIndex];
  out_Position = vec3(v.px, v.py, v.pz);
  gl_Position = pc.frame.viewProj * vec4(out_Position, 1.0);
  gl_Position.xy += pc.frame.jitter.xy * gl_Position.w;
}
)";

const char* kCodeSurfaceIO = R"(
layout (location=0) in vec3 in_Position;

layout (location=0) out vec4 out_Scatter;
layout (location=1) out vec4 out_Surface;
layout (location=2) out vec4 out_Albedo;
layout (location=3) out vec4 out_Features0;
layout (location=4) out vec4 out_Features1;
layout (location=5) out vec4 out_Walk;
layout (location=6) out vec4 out_Strands;
)";

const char* kCodeSurfaceMainFS = R"(
void main() {
  uint material = pc.material;
  uint triangle = pc.frame.firstTriangle[material] + (pc.firstPrimitive & ~kPrimitive_Coat) + uint(gl_PrimitiveID);
  shadeSurface(ivec2(gl_FragCoord.xy), material, triangle, barycentrics(triangle, in_Position), (pc.firstPrimitive & kPrimitive_Coat) != 0u);
}
)";

const char* kCodeComputeHeader = R"(
#extension GL_EXT_ray_query : require

layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 0) uniform utexture2D kTextures2DUint[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2) writeonly uniform image2D kTextures2DInOut[];
layout (set = 0, binding = 4) uniform accelerationStructureEXT kTLAS[];

vec4 textureBindless2DLod(uint textureid, uint samplerid, vec2 uv, float lod) {
  return textureLod(nonuniformEXT(sampler2D(kTextures2D[textureid], kSamplers[samplerid])), uv, lod);
}

vec4 textureBindless3DLod(uint textureid, uint samplerid, vec3 uvw, float lod) {
  return textureLod(nonuniformEXT(sampler3D(kTextures3D[textureid], kSamplers[samplerid])), uvw, lod);
}

#define FRAG_COORD (vec2(gl_GlobalInvocationID.xy) + 0.5)
)";

const char* kCodeRayTracingHeader = R"(#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define RT_PIPELINE 1

layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 0) uniform utexture2D kTextures2DUint[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2) writeonly uniform image2D kTextures2DInOut[];
layout (set = 0, binding = 4) uniform accelerationStructureEXT kTLAS[];

vec4 textureBindless2DLod(uint textureid, uint samplerid, vec2 uv, float lod) {
  return textureLod(sampler2D(kTextures2D[nonuniformEXT(textureid)], kSamplers[nonuniformEXT(samplerid)]), uv, lod);
}

vec4 textureBindless3DLod(uint textureid, uint samplerid, vec3 uvw, float lod) {
  return textureLod(sampler3D(kTextures3D[nonuniformEXT(textureid)], kSamplers[nonuniformEXT(samplerid)]), uvw, lod);
}

#define FRAG_COORD (vec2(gl_LaunchIDEXT.xy) + 0.5)
)";

const char* kCodeSkinHitPayload = R"(
struct SkinPayload {
  float t;
  uint triangle;
  vec2 bc;
  uint material;
  uint count;
  uint limit;
};

layout(location = 0) rayPayloadInEXT SkinPayload payload;
)";

const char* kCodeSkinClosestHit = R"(
hitAttributeEXT vec2 g_Barycentrics;

void main() {
  payload = SkinPayload(gl_HitTEXT, uint(gl_PrimitiveID), g_Barycentrics, uint(gl_InstanceCustomIndexEXT), payload.count, payload.limit);
}
)";

const char* kCodeSkinCountHit = R"(
void main() {
  uint count = payload.count + 1u;
  payload = SkinPayload(payload.t, payload.triangle, payload.bc, payload.material, count, payload.limit);
  if (count >= payload.limit) {
    terminateRayEXT;
  }
  ignoreIntersectionEXT;
}
)";

const char* kCodeSkinWorldHit = R"(
hitAttributeEXT vec2 g_Barycentrics;

void main() {
  if (!isWorldOpaqueAt(uint(gl_InstanceCustomIndexEXT + gl_PrimitiveID), g_Barycentrics)) {
    ignoreIntersectionEXT;
  }
}
)";

const char* kCodeSkinMiss = R"(
void main() {
  payload = SkinPayload(-1.0, payload.triangle, payload.bc, payload.material, payload.count, payload.limit);
}
)";

const char* kCodeSkinningCS = R"(
layout (local_size_x = 64) in;

layout(std430, buffer_reference) writeonly buffer OutVertices {
  Vertex vtx[];
};

layout(std430, buffer_reference) readonly buffer Weights {
  uvec4 v[];
};

layout(std430, buffer_reference) readonly buffer Joints {
  mat4 m[];
};

layout(push_constant) uniform constants {
  Vertices rest;
  OutVertices outVertices;
  Weights weights;
  Joints joints;
  vec4 anchor;
  uint count;
} pc;

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) {
    return;
  }
  Vertex v = pc.rest.vtx[i];
  uvec4 w = pc.weights.v[i];
  vec4 weights = vec4(uintBitsToFloat(w.yzw), 0.0);
  weights.w = 1.0 - weights.x - weights.y - weights.z;
  vec3 p = vec3(0.0);
  vec3 n = vec3(0.0);
  for (int k = 0; k != 4; k++) {
    if (weights[k] == 0.0) {
      continue;
    }
    mat4 m = pc.joints.m[(w.x >> (8 * k)) & 0xFFu];
    p += weights[k] * (m * vec4(v.px, v.py, v.pz, 1.0)).xyz;
    n += weights[k] * (mat3(m) * vec3(v.nx, v.ny, v.nz));
  }
  p -= pc.anchor.xyz;
  n = dot(n, n) > 0.0 ? normalize(n) : vec3(0.0, 1.0, 0.0);
  pc.outVertices.vtx[i] = Vertex(p.x, p.y, p.z, n.x, n.y, n.z, v.u, v.v);
}
)";

const char* kCodeRasterVS = R"(
layout (location=0) out vec3 out_Position;
layout (location=1) out vec4 out_Clip;
layout (location=2) out vec4 out_PreviousClip;

void main() {
  Vertex v = pc.frame.vertices.vtx[gl_VertexIndex];
  Vertex p = pc.frame.previousVertices.vtx[gl_VertexIndex];
  out_Position = vec3(v.px, v.py, v.pz);
  out_Clip = pc.frame.viewProj * vec4(out_Position, 1.0);
  out_PreviousClip = pc.frame.rasterPreviousViewProj * vec4(p.px, p.py, p.pz, 1.0);
  gl_Position = out_Clip;
  gl_Position.xy += pc.frame.jitter.xy * gl_Position.w;
}
)";

const char* kCodeRasterFS = R"(
layout (location=0) in vec3 in_Position;
layout (location=1) in vec4 in_Clip;
layout (location=2) in vec4 in_PreviousClip;

layout (location=0) out vec4 out_Diffuse;
layout (location=1) out vec4 out_Normal;
layout (location=2) out vec4 out_Emission;
layout (location=3) out vec4 out_Specular;
layout (location=4) out vec4 out_Motion;
layout (location=5) out uvec2 out_Visibility;

void main() {
  uint material = pc.material;
  uint triangle = pc.frame.firstTriangle[material] + uint(gl_PrimitiveID);
  vec2 bc = barycentrics(triangle, in_Position);
  Surface s = getSurface(triangle, bc, material);
  vec3 v = normalize(pc.frame.cameraPos.xyz - s.position);
  vec3 n = dot(s.shadingNormal, v) < 0.0 ? -s.shadingNormal : s.shadingNormal;
  float roughness = material == kMaterial_Hair ? kHairRoughness : material == kMaterial_Cloth ? 0.8 : material == kMaterial_Eye ? 0.1 : pc.frame.specular.x;
  float f0 = material == kMaterial_Hair ? kHairF0 : material == kMaterial_Cloth ? 0.04 : pc.frame.specular.w;
  out_Diffuse = vec4(clamp(s.albedo, 0.0, 1.0), 1.0);
  out_Normal = vec4(n, roughness);
  out_Emission = vec4(0.0);
  out_Specular = vec4(vec3(f0), 1.0);
  out_Motion = vec4((in_Clip.xy / in_Clip.w - in_PreviousClip.xy / in_PreviousClip.w) * vec2(0.5, -0.5) + vec2(1e-7, 0.0), in_PreviousClip.w, 0.0);
  out_Visibility = uvec2(triangle | (material << 28u), packUnorm2x16(bc));
}
)";

const char* kCodeShadingPushConstants = R"(
#if !RT_PIPELINE
layout (local_size_x = 8, local_size_y = 8) in;
#endif

layout(push_constant) uniform constants {
  Frame frame;
  uint texVisibility;
  uint texScatter;
  uint texSurface;
  uint texAlbedo;
  uint texFeatures0;
  uint texFeatures1;
  uint texWalk;
  uint texStrands;
} pc;

vec4 out_Scatter;
vec4 out_Surface;
vec4 out_Albedo;
vec4 out_Features0;
vec4 out_Features1;
vec4 out_Walk;
vec4 out_Strands;
)";

const char* kCodeShadingMainCS = R"(
void main() {
  ivec2 pixel = ivec2(FRAG_COORD);
  if (pixel.x >= int(pc.frame.resolution.x) || pixel.y >= int(pc.frame.resolution.y)) {
    return;
  }
  uvec2 visibility = texelFetch(kTextures2DUint[pc.texVisibility], pixel, 0).xy;
  out_Scatter = vec4(0.0);
  out_Surface = vec4(0.0);
  out_Albedo = vec4(0.0);
  out_Features0 = vec4(0.0);
  out_Features1 = vec4(0.0);
  out_Walk = vec4(0.0);
  out_Strands = vec4(0.0);
  if (visibility.x != 0xFFFFFFFFu) {
    shadeSurface(pixel, visibility.x >> 28u, visibility.x & 0x0FFFFFFFu, unpackUnorm2x16(visibility.y), false);
  }
  imageStore(kTextures2DInOut[pc.texScatter], pixel, out_Scatter);
  imageStore(kTextures2DInOut[pc.texSurface], pixel, out_Surface);
  imageStore(kTextures2DInOut[pc.texAlbedo], pixel, out_Albedo);
  imageStore(kTextures2DInOut[pc.texFeatures0], pixel, out_Features0);
  imageStore(kTextures2DInOut[pc.texFeatures1], pixel, out_Features1);
  imageStore(kTextures2DInOut[pc.texWalk], pixel, out_Walk);
  imageStore(kTextures2DInOut[pc.texStrands], pixel, out_Strands);
}
)";

const char* kCodeOutputCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform constants {
  uint texVisibility;
  uint texColor;
  uint texOut;
  uint width;
  uint height;
  float scale;
} pc;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (pixel.x >= int(pc.width) || pixel.y >= int(pc.height)) {
    return;
  }
  if (texelFetch(kTextures2DUint[pc.texVisibility], pixel, 0).x == 0xFFFFFFFFu) {
    return;
  }
  imageStore(kTextures2DInOut[pc.texOut], pixel, vec4(texelFetch(kTextures2D[pc.texColor], pixel, 0).rgb / pc.scale, 1.0));
}
)";

const char* kCodeHairTemporalCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform constants {
  uint texColor;
  uint texVisibility;
  uint texMotion;
  uint texFeatures1;
  uint texHistory;
  uint texOut;
  uint samplerClamp;
  uint width;
  uint height;
  uint isHistoryValid;
  float blend;
  float depthTolerance;
} pc;

const uint kHairMaterial = 3u;

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (pixel.x >= int(pc.width) || pixel.y >= int(pc.height)) {
    return;
  }
  vec4 current = texelFetch(kTextures2D[pc.texColor], pixel, 0);
  uint visibility = texelFetch(kTextures2DUint[pc.texVisibility], pixel, 0).x;
  bool isHair = visibility != 0xFFFFFFFFu && (visibility >> 28u) == kHairMaterial;
  float depth = isHair ? texelFetch(kTextures2D[pc.texFeatures1], pixel, 0).w : 0.0;
  vec4 result = vec4(current.rgb, depth);
  if (isHair && pc.isHistoryValid != 0u) {
    vec2 uv = (vec2(pixel) + 0.5) / vec2(pc.width, pc.height);
    vec2 previousUv = uv - texelFetch(kTextures2D[pc.texMotion], pixel, 0).xy;
    bool isInside = all(greaterThanEqual(previousUv, vec2(0.0))) && all(lessThanEqual(previousUv, vec2(1.0)));
    vec4 history = isInside ? textureBindless2DLod(pc.texHistory, pc.samplerClamp, previousUv, 0.0) : vec4(0.0);
    bool isSameStrands = history.a > 0.0 && abs(history.a - depth) < pc.depthTolerance * depth;
    result.rgb = isSameStrands ? mix(history.rgb, current.rgb, pc.blend) : current.rgb;
  }
  imageStore(kTextures2DInOut[pc.texOut], pixel, result);
}
)";

const char* kCodeLightingSHPush = R"(
layout (local_size_x = 64) in;

layout(push_constant) uniform PushConstants {
  vec4 center;
  Frame frame;
  Nlg nlg;
  Vec4sRW outSH;
  float scale;
} pc;
)";

const char* kCodeLightingSHBody = R"(
const uint kDirections = 64u;

shared vec3 sSH[9][kDirections];

void main() {
  uint i = gl_LocalInvocationID.x;
  float z = 1.0 - (2.0 * float(i) + 1.0) / float(kDirections);
  float phi = 2.399963 * float(i);
  vec3 n = vec3(sqrt(1.0 - z * z) * cos(phi), z, sqrt(1.0 - z * z) * sin(phi));
  vec3 irradiance = nlgIrradianceSky(pc.frame, pc.center.xyz + n * pc.center.w, n);
  float y[9];
  shBasis(n, y);
  for (int k = 0; k != 9; k++) {
    sSH[k][i] = irradiance * y[k];
  }
  barrier();
  if (i < 9u) {
    vec3 sum = vec3(0.0);
    for (uint j = 0u; j != kDirections; j++) {
      sum += sSH[i][j];
    }
    pc.outSH.v[i] = vec4(sum * (4.0 * kPi / float(kDirections) * pc.scale), 0.0);
  }
}
)";

const char* kCodeFullscreenVS = FULLSCREEN_TRIANGLE_GLSL R"(
layout(push_constant) uniform constants {
  vec2 clipRotation;
} pc;

layout (location=0) out vec2 uv;

void main() {
  gl_Position = fullscreenTriangle(pc.clipRotation, uv);
}
)";

// clang-format on

} // namespace dawn::skin
