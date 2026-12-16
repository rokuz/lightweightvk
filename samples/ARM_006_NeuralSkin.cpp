/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 Skin with subsurface scattering, real-time and path-traced: a head (with --model head that of Lee Perry-Smith, Infinite-Realities, CC
 BY 3.0, by default the head of Einar, CC-BY, Blender Foundation, studio.blender.org, with its eyes (Lambertian under a refracting cornea,
 which shadow rays ignore), its hair (strands as tubes shaded as surfaces, as in its Blender material) and its hat (Lambertian, baked color
 and normal map)) under a dual-lobe GGX specular, lit by a disc light and an HDR environment.

 The reference (--mode reference) traces paths: the diffuse light of skin is a volumetric random walk under the surface (homogeneous
 medium, Henyey-Greenstein phase, spectral MIS over RGB, single scattering albedo from the surface color after van de Hulst as in Kulla and
 Conty 2017, extinction from the measured diffuse mean free path of skin, Jensen et al. 2001, index-matched boundary with Lambertian entry
 and exit), the environment is importance-sampled with MIS.

 The real-time renderer (default) rasterizes the head and uses only real-time techniques, nothing precomputed for the scene: one shadow
 ray per pixel to a random point of the disc light and of the sun extracted from the HDR (its texels above 64 times the average
 luminance), the rest of the environment as L2 spherical harmonics occluded by ray-traced ambient occlusion and as a mipmapped copy for the
 specular, no interreflections, and for skin the light entering the surface is scattered in screen space by the Burley normalized
 diffusion profile of the same diffuse mean free path (Christensen and Burley 2015; importance-sampled disc of world-space distances, as in
 Golubev 2018), plus the light transmitted through thin parts (a ray through the skin and a shadow ray at its exit); temporal antialiasing
 resolves the noise of all of it.

 The cornea is a clear coat over the eye: its shell is drawn over the G-buffer of the eyeball and leaves its normal, its depth and its
 mirror reflection of the environment and of the lights (one shadow ray when a light is in it) times the Fresnel reflectance, and the
 resolve pass adds that to the eye behind it, taken where the view ray refracted at the shell meets it in screen space; the tear menisci
 are blended over it.

 A strand is shaded as the surface of its tube, after the Principled BSDF of the einar.hair material of the Blender file: the color of the
 point as a Lambertian reflection, 35% of it transmitted diffusely to the other side, and a GGX specular of roughness 0.35 (IOR 1.45);
 the reference samples it and treats the other strands as opaque in shadow rays, which under a uniform white light gives the beard of
 Cycles within 40% (the fibre BSDF of Chiang et al. 2016 with the same colors gave a translucent beard three times as bright and redder).
 The real-time renderer lights it directly: every hair pixel counts the strands towards the light, the sun and 16 directions of the
 environment and takes the light of the skin behind it, and the resolve pass evaluates the BSDF with those counts, every strand on the
 way letting 35% of its color through; no light is reflected between strands. The strands are counted by marching through a grid of
 their density (1.2 mm voxels, built at start-up; the density times pi / 4 is the expected count for strands of any direction, taken as
 the mean of a Poisson distribution) or with --hair-rays by ray queries through their tubes, front faces only.
 Around hair, temporal antialiasing keeps the history by its depth (in the alpha of the history, within 4%) instead of clamping it to the
 colors of the neighbourhood, and blends a twentieth of the new frame instead of a tenth; the history is sampled bicubically.

 Options: --model einar|head (einar by default), --model-folder FOLDER (head.obj, albedo.png, eyes.obj, eyes.png, hair.bin of
 make_heads.py), --mode realtime|reference, --lambert, --sss-samples N, --walks N (random walks per pixel instead of the diffusion profile),
 --exit-ray,
 --exit-bounce, --no-denoise (the skin
 denoiser of src/neural/skin/skin_denoise.bin, which cleans up one walk with --exit-bounce per 2x2 block, is on whenever the file is
 there),
 --network cm|compute|graph (how the network runs at start-up, also a choice of the UI that switches at run time: as
 VK_KHR_cooperative_matrix tiles, the default where they are supported, every layer one dispatch staging its input tile and its weights
 in shared memory, as plain compute shaders, or as a TOSA graph dispatched as a VK_ARM_data_graph pipeline, the int8 graph of
 skin_denoise_q8.bin instead of the f16 weights; the Arm ML emulation layers are always asked for), --dump-network PREFIX (the int8
 inputs and the int16 outputs of the graph at the --screenshot-frame, PREFIX_skin.bin, after a width, a height and the channel
 counts), --hair-rays, --wind MM, --ao-rays N, --ao-radius R,
 --no-transmission, --no-taa,
 --timings, --spp N, --radius-scale S, --radius R G B (diffuse mean free path, mm), --anisotropy G, --light-elevation E, --light-azimuth A,
 --light-size DEG, --light-intensity I, --environment I, --environment-rotation DEG, --background I, --exposure E, --fov DEG,
 --camera X Y Z, --target X Y Z, --near D (near plane, 0.01 m), --max-walk N, --max-bounces N, --subdivisions N, --displacement S,
 --no-specular, --no-bump,
 --no-hair, --no-hat, --white, --no-environment-sampling, --dump FILE (the linear RGBA32F layers of the --screenshot-frame after a width, a
 height and their count: the color and its diffuse part for the reference; the color after and before TAA, its diffuse part, the albedo,
 the view-space normal with the AO, the direct and the transmitted irradiance with the material and the view depth, the light to scatter
 with its kind, and the specular with the view transmission for the real-time renderer; for hair the distance to the skin behind it
 instead of the transmitted irradiance, the normal of the tube instead of the light to scatter, the strands counted towards the light,
 the sun and the environment (-1 behind an opaque surface) instead of the specular,
 and in the last layer the light of the skin behind it), --dataset FOLDER (--dataset-views N random
 views, each the reference after --dataset-frames F frames (0: none) and --dataset-rt-frames N real-time frames, dumped as
 FOLDER/<model>_NNNN_ref.bin, _rt.bin of the last one and _mean.bin, the diffuse part averaged over the N frames;
 --dataset-skin-tint also tints the skin randomly per view, --dataset-close-ups looks at random points of the skin from 4 to 30 cm, lit
 from behind in 60% of the views),
 --no-ui.
*/

#include <algorithm>
#include <cstring>
#include <string>

#include "Bistro.h"

const char* kCodeFullscreenVS = FULLSCREEN_TRIANGLE_GLSL R"(
layout(push_constant) uniform constants {
  vec2 clipRotation;
} pc;

layout (location=0) out vec2 uv;

void main() {
  gl_Position = fullscreenTriangle(pc.clipRotation, uv);
}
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
bool traceRay(vec3 origin, vec3 dir, float tMax, uint mask, out uint triangle, out vec2 bc, out float t, out uint material) {
  payload.t = -1.0;
  traceRayEXT(kTLAS[pc.frame.tlas], gl_RayFlagsOpaqueEXT, mask, 0, 0, 0, origin, 0.0, dir, tMax, 0);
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
  payload.t = 0.0;
  traceRayEXT(kTLAS[pc.frame.tlas],
              gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
              mask,
              0,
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
  payload.count = 0u;
  payload.limit = uint(limit);
  traceRayEXT(kTLAS[pc.frame.tlas], kStrandRayFlags | gl_RayFlagsSkipClosestHitShaderEXT, mask, 0, 0, 0, origin, 0.0, dir, 1e30, 0);
  return float(payload.count);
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
    s.albedo = material == kMaterial_Skin ? min(s.albedo * pc.frame.skinTint.rgb, vec3(0.99)) : s.albedo;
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

vec3 environmentFiltered(vec3 d, float lod) {
  return textureBindless2DLod(pc.frame.texFiltered, pc.frame.samplerEnvironment, environmentUV(d), lod).rgb * pc.frame.environment.x;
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

const char* kCodeTraceFS = R"(
layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;
layout (location=1) out vec4 out_Diffuse;

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  uint rng = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + pc.frame.frameSeed * 26699u;
  pcg(rng);
  vec3 sum = vec3(0.0);
  vec3 sumDiffuse = vec3(0.0);
  for (uint i = 0u; i != pc.frame.samplesPerFrame; i++) {
    vec2 ndc = (vec2(pixel) + vec2(rand(rng), rand(rng))) / pc.frame.resolution * 2.0 - 1.0;
    vec3 d = normalize(pc.frame.cameraForward.xyz + ndc.x * pc.frame.cameraRight.xyz - ndc.y * pc.frame.cameraUp.xyz);
    vec3 diffuse;
    vec3 color = tracePath(pc.frame.cameraPos.xyz, d, rng, diffuse);
    bool isValid = !any(isnan(color)) && !any(isinf(color)) && !any(isnan(diffuse)) && !any(isinf(diffuse));
    sum += isValid ? color : vec3(0.0);
    sumDiffuse += isValid ? diffuse : vec3(0.0);
  }
  float weight = 1.0 / float(pc.frame.sampleIndex + 1u);
  vec3 previous = texelFetch(kTextures2D[pc.frame.texPrevious], pixel, 0).rgb;
  vec3 previousDiffuse = texelFetch(kTextures2D[pc.frame.texPreviousDiffuse], pixel, 0).rgb;
  out_FragColor = vec4(mix(previous, sum / float(pc.frame.samplesPerFrame), weight), 1.0);
  out_Diffuse = vec4(mix(previousDiffuse, sumDiffuse / float(pc.frame.samplesPerFrame), weight), 1.0);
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

const char* kCodeVisibilityFS = R"(
layout (location=0) in vec3 in_Position;

layout (location=0) out uvec2 out_Visibility;

void main() {
  uint triangle = pc.frame.firstTriangle[pc.material] + uint(gl_PrimitiveID);
  out_Visibility = uvec2(triangle | (pc.material << 28u), packUnorm2x16(barycentrics(triangle, in_Position)));
}
)";

const char* kCodeRayPayload = R"(
struct RayPayload {
  vec2 bc;
  float t;
  uint triangle;
  uint material;
  uint count;
  uint limit;
};
)";

const char* kCodeRayGenHeader = R"(
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#if !RT_PIPELINE
#extension GL_EXT_ray_query : require
#endif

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

#define FRAG_COORD (vec2(gl_LaunchIDEXT.xy) + 0.5)
)";

const char* kCodeRayGenPushConstants = R"(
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

layout(location = 0) rayPayloadEXT RayPayload payload;

vec4 out_Scatter;
vec4 out_Surface;
vec4 out_Albedo;
vec4 out_Features0;
vec4 out_Features1;
vec4 out_Walk;
vec4 out_Strands;
)";

const char* kCodeRayGenMain = R"(
void main() {
  ivec2 pixel = ivec2(gl_LaunchIDEXT.xy);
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

const char* kCodeRayClosestHit = R"(#version 460
#extension GL_EXT_ray_tracing : require
)"
                                 "%PAYLOAD%"
                                 R"(
layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attributes;

void main() {
  RayPayload p = payload;
  p.bc = attributes;
  p.t = gl_HitTEXT;
  p.triangle = uint(gl_PrimitiveID);
  p.material = uint(gl_InstanceCustomIndexEXT);
  payload = p;
}
)";

const char* kCodeRayAnyHit = R"(#version 460
#extension GL_EXT_ray_tracing : require
)"
                             "%PAYLOAD%"
                             R"(
layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
  RayPayload p = payload;
  p.count++;
  payload = p;
  if (p.count >= p.limit) {
    terminateRayEXT;
  }
  ignoreIntersectionEXT;
}
)";

const char* kCodeRayMiss = R"(#version 460
#extension GL_EXT_ray_tracing : require
)"
                           "%PAYLOAD%"
                           R"(
layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
  RayPayload p = payload;
  p.t = -1.0;
  payload = p;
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
  if (isOccludedBy(origin, dir, 1e30, kMask_Shadow & ~kMask_Hair)) {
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

const char* kCodeTAAFS = R"(
layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;

vec3 compress(vec3 c) {
  return c / (1.0 + max(c.r, max(c.g, c.b)));
}

vec3 expand(vec3 c) {
  return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4);
}

vec3 toYCoCg(vec3 c) {
  return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

vec3 fromYCoCg(vec3 c) {
  return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

const float kHairBlend = 0.05;
const float kDisocclusionTolerance = 0.1;
const float kHairDepthTolerance = 0.04;
const float kBackgroundDepth = 1e4;

vec3 historyCubic(vec2 uv) {
  vec2 size = pc.frame.resolution;
  vec2 position = uv * size;
  vec2 center = floor(position - 0.5) + 0.5;
  vec2 f = position - center;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2;
  vec2 t[3] = vec2[3]((center - 1.0) / size, (center + w2 / w12) / size, (center + 2.0) / size);
  vec2 w[3] = vec2[3](w0, w12, w3);
  vec3 sum = vec3(0.0);
  for (int y = 0; y != 3; y++) {
    for (int x = 0; x != 3; x++) {
      sum += textureBindless2DLod(pc.frame.texHistory, pc.frame.samplerClamp, vec2(t[x].x, t[y].y), 0.0).rgb * (w[x].x * w[y].y);
    }
  }
  return max(sum, vec3(0.0));
}

void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  ivec2 size = ivec2(pc.frame.resolution);
  vec3 current = compress(texelFetch(kTextures2D[pc.frame.texColor], pixel, 0).rgb);
  float depth = texelFetch(kTextures2D[pc.frame.texDepth], pixel, 0).r;
  vec3 p = worldPosition(gl_FragCoord.xy, min(depth, 1.0));
  float viewDepth = depth < 1.0 ? dot(p - pc.frame.cameraPos.xyz, normalize(pc.frame.cameraForward.xyz)) : kBackgroundDepth;
  if (pc.frame.realtime.z >= 1.0) {
    out_FragColor = vec4(expand(current), viewDepth);
    return;
  }
  vec3 lo = vec3(1e30);
  vec3 hi = vec3(-1e30);
  bool isNearHair = false;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 q = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
      vec3 c = toYCoCg(compress(texelFetch(kTextures2D[pc.frame.texColor], q, 0).rgb));
      lo = min(lo, c);
      hi = max(hi, c);
      isNearHair = isNearHair || uint(texelFetch(kTextures2D[pc.frame.texFeatures1], q, 0).z * 8.0) == kMaterial_Hair;
    }
  }
  bool isHairPixel = uint(texelFetch(kTextures2D[pc.frame.texFeatures1], pixel, 0).z * 8.0) == kMaterial_Hair;
  vec3 wind = isHairPixel ? hairPrevious(pc.frame.wind, pc.frame.windTime, p, texelFetch(kTextures2D[pc.frame.texWalk], pixel, 0).z) - p
                          : vec3(0.0);
  vec4 ndc = vec4(vec2(gl_FragCoord.x / pc.frame.resolution.x * 2.0 - 1.0, 1.0 - gl_FragCoord.y / pc.frame.resolution.y * 2.0) -
                      pc.frame.jitter.xy,
                  min(depth, 1.0), 1.0);
  float q = dot(vec4(pc.frame.invViewProj[0][3], pc.frame.invViewProj[1][3], pc.frame.invViewProj[2][3], pc.frame.invViewProj[3][3]), ndc);
  vec4 previous = depth < 1.0 ? (pc.frame.reproject * ndc + q * (pc.frame.prevViewProj * vec4(wind, 0.0))) / q
                              : pc.frame.prevViewProj * vec4(p - pc.frame.cameraPos.xyz, 0.0);
  vec2 prevNDC = previous.xy / previous.w + pc.frame.jitter.xy;
  vec2 prevUV = vec2(prevNDC.x * 0.5 + 0.5, 0.5 - prevNDC.y * 0.5);
  bool isValid = previous.w > 0.0 && all(greaterThanEqual(prevUV, vec2(0.0))) && all(lessThanEqual(prevUV, vec2(1.0)));
  vec3 history = isValid ? compress(historyCubic(prevUV)) : current;
  vec2 motion = (prevUV - gl_FragCoord.xy / pc.frame.resolution) * pc.frame.resolution;
  vec3 clamped = fromYCoCg(clamp(toYCoCg(history), lo, hi));
  float expectedDepth = depth < 1.0 ? previous.w : kBackgroundDepth;
  float historyDepth = isValid ? textureBindless2DLod(pc.frame.texHistory, pc.frame.samplerClamp, prevUV, 0.0).a : -1.0;
  bool isSameSurface = isNearHair && abs(historyDepth - expectedDepth) < kHairDepthTolerance * expectedDepth;
  bool isDisoccluded = !isNearHair && abs(historyDepth - expectedDepth) > kDisocclusionTolerance * min(historyDepth, expectedDepth);
  vec4 ahead = pc.frame.prevViewProj * vec4(pc.frame.cameraPos.xyz + normalize(pc.frame.cameraForward.xyz), 1.0);
  float cameraMotion = isNearHair ? 0.0 : length(ahead.xy / ahead.w * 0.5 * pc.frame.resolution);
  history = expand(isSameSurface ? history
                                 : mix(history, clamped, isDisoccluded ? 1.0 : clamp(4.0 * max(length(motion), cameraMotion), 0.0, 1.0)));
  out_FragColor = vec4(mix(history, expand(current), isValid ? (isNearHair ? min(kHairBlend, pc.frame.realtime.z) : pc.frame.realtime.z) : 1.0), viewDepth);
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
  mat4 reprojection;
} pc;

const float kMaxHistory = 32.0;

vec4 previousWalk(vec2 ndc, float viewDepth) {
  vec4 previous = pc.reprojection * vec4(ndc * viewDepth, viewDepth, 1.0);
  if (previous.w <= 0.0 || (pc.walkOffset & 4u) != 0u) {
    return vec4(0.0);
  }
  vec2 src = (previous.xy / previous.w * vec2(0.5, -0.5) + 0.5) * vec2(pc.width, pc.height) * 0.5 - 0.5;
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
  vec2 ndcSum = vec2(0.0);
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
      ndcSum += (vec2(f) + 0.5) / vec2(pc.width, pc.height) * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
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
    vec4 previous = previousWalk(ndcSum / coverage, viewDepth);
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

const char* kCodeHairWindCS = R"(
layout (local_size_x = 64) in;

layout(std430, buffer_reference) buffer Positions {
  float v[];
};

layout(std430, buffer_reference) readonly buffer Rest {
  vec4 v[];
};

layout(push_constant) uniform constants {
  Positions vertices;
  Rest rest;
  vec4 wind;
  float time;
  uint first;
  uint count;
} pc;

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) {
    return;
  }
  vec4 r = pc.rest.v[i];
  vec3 p = r.xyz + windOffset(pc.wind, r.xyz, r.w, pc.time);
  uint base = (pc.first + i) * 8u;
  pc.vertices.v[base + 0u] = p.x;
  pc.vertices.v[base + 1u] = p.y;
  pc.vertices.v[base + 2u] = p.z;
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

const char* kCodePresentFS = R"(
layout(push_constant) uniform constants {
  vec2 clipRotation;
  uint texColor;
  uint sampler0;
  float exposure;
  uint isSRGB;
} pc;

layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;

vec3 tonemapACES(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec3 hdr = textureBindless2D(pc.texColor, pc.sampler0, uv).rgb * pc.exposure;
  vec3 color = pc.exposure > 0.0 ? tonemapACES(hdr) : -hdr;
  if (pc.isSRGB == 0u) {
    color = pow(color, vec3(1.0 / 2.2));
  }
  out_FragColor = vec4(color, 1.0);
}
)";

enum RenderMode {
  RenderMode_Subsurface = 0,
  RenderMode_Diffuse,
};

enum Renderer {
  Renderer_RealTime = 0,
  Renderer_Reference,
};

enum GPUTimestamp {
  GPUTimestamp_Begin = 0,
  GPUTimestamp_Render,
  GPUTimestamp_Resolve,
  GPUTimestamp_Denoise,
  GPUTimestamp_TAA,
  GPUTimestamp_Present,
  GPUTimestamp_AsyncEnd,
  GPUTimestamp_NUM,
};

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
};
static_assert(sizeof(GPUFrame) == 16 * 47 + 8 * 3 + 8 + 4 * (39 + Material_Count));

struct SurfacePushConstants {
  uint64_t frame;
  uint32_t material;
  uint32_t firstPrimitive = 0;
};

float halton(uint32_t index, uint32_t base) {
  float f = 1.0f;
  float r = 0.0f;
  while (index) {
    f /= float(base);
    r += f * float(index % base);
    index /= base;
  }
  return r;
}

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
  mat4 reprojection;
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

struct PresentPushConstants {
  vec2 clipRotation;
  uint32_t texColor;
  uint32_t sampler0;
  float exposure;
  uint32_t isSRGB;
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

struct SkinModel {
  const char* name;
  const char* title;
  const char* folder;
  const char* mesh;
  const char* albedo;
  const char* eyes;
  const char* eyeAlbedo;
  const char* hair;
  const char* hat;
  const char* hatAlbedo;
  const char* hatNormal;
  int numSubdivisions;
  float displacementScale;
  vec3 cameraPos;
  vec3 cameraTarget;
};

const SkinModel kSkinModels[] = {
    {
        .name = "head",
        .title = "Lee Perry-Smith",
        .folder = "src/skin/",
        .mesh = "head.OBJ",
        .albedo = "lambertian.jpg",
        .eyes = nullptr,
        .eyeAlbedo = nullptr,
        .hair = nullptr,
        .hat = nullptr,
        .hatAlbedo = nullptr,
        .hatNormal = nullptr,
        .numSubdivisions = 3,
        .displacementScale = 0.01f,
        .cameraPos = vec3(0.0f, 0.02f, 0.62f),
        .cameraTarget = vec3(0.0f, 0.02f, 0.0f),
    },
    {
        .name = "einar",
        .title = "Einar",
        .folder = "src/einar/",
        .mesh = "head.obj",
        .albedo = "albedo.png",
        .eyes = "eyes.obj",
        .eyeAlbedo = "eyes.png",
        .hair = "hair.bin",
        .hat = "hat.obj",
        .hatAlbedo = "hat_albedo.png",
        .hatNormal = "hat_normal.png",
        .numSubdivisions = 3,
        .displacementScale = 0.02f,
        .cameraPos = vec3(0.0f, 1.67f, 0.75f),
        .cameraTarget = vec3(0.0f, 1.67f, 0.0f),
    },
};

enum Inference {
  Inference_CooperativeMatrix = 0,
  Inference_Compute,
  Inference_DataGraph,
};

VULKAN_APP_MAIN {
  const VulkanAppConfig cfg{
      .width = 0,
      .height = 0,
      .resizable = false,
      .contextConfig =
          {
              .enableValidationGpuAV = false,
              .swapchainUseSurfacePreTransform = true,
              .layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"},
          },
  };
  VULKAN_APP_DECLARE(app, cfg);

  const SkinModel* model = &kSkinModels[1];
  std::string modelFolder;
  for (int i = 1; i + 1 < argc; i++) {
    if (!strcmp(argv[i], "--model-folder")) {
      modelFolder = argv[i + 1];
    }
    if (strcmp(argv[i], "--model")) {
      continue;
    }
    for (const SkinModel& m : kSkinModels) {
      if (!strcmp(argv[i + 1], m.name)) {
        model = &m;
      }
    }
  }
  while (!modelFolder.empty() && (modelFolder.back() == '/' || modelFolder.back() == '\\')) {
    modelFolder.pop_back();
  }
  const std::string modelFolderName = modelFolder.substr(modelFolder.find_last_of("/\\") + 1);
  SkinModel folderModel = {
      .name = modelFolderName.c_str(),
      .title = modelFolderName.c_str(),
      .folder = "",
      .mesh = "head.obj",
      .albedo = "albedo.png",
      .eyes = "eyes.obj",
      .eyeAlbedo = "eyes.png",
      .hair = "hair.bin",
      .hat = nullptr,
      .hatAlbedo = nullptr,
      .hatNormal = nullptr,
      .numSubdivisions = 2,
      .displacementScale = 0.0f,
      .cameraPos = vec3(0.0f, 0.0f, 0.75f),
      .cameraTarget = vec3(0.0f),
  };
  if (!modelFolder.empty()) {
    model = &folderModel;
  }

  int renderMode = RenderMode_Subsurface;
  int renderer = Renderer_RealTime;
  int sssSamples = 32;
  int numWalks = 0;
  bool isDenoising = true;
  float windStrength = 0.0f;
  float windAzimuth = 20.0f;
  bool networkCompute = false;
  bool networkGraph = false;
  std::string networkDump;
  bool hasHairVoxels = true;
  int exitLighting = 0;
  int aoRays = 2;
  float aoRadius = 1.0f;
  bool hasTransmission = true;
  bool hasTAA = true;
  bool measureTime = false;
  int samplesPerFrame = 1;
  int maxWalkSteps = 512;
  float radiusScale = 1.0f;
  vec3 radius = vec3(3.67f, 1.37f, 0.68f);
  float anisotropy = 0.0f;
  float lightElevation = 25.0f;
  float lightAzimuth = 55.0f;
  float lightSize = 4.0f;
  float lightIntensity = 3.0f;
  float environmentIntensity = 0.3f;
  float environmentRotation = 0.0f;
  float background = 1.0f;
  float exposure = 1.0f;
  float fov = 30.0f;
  float nearPlane = 0.01f;
  bool hasSpecular = true;
  bool hasBump = true;
  int numSubdivisions = model->numSubdivisions;
  float displacementScale = model->displacementScale;
  bool hasAlbedoMap = true;
  bool showUI = true;
  bool hasEnvironmentSampling = true;
  bool hasHair = true;
  bool hasHat = true;
  bool isSkinOnly = false;
  std::string dumpFile;
  std::string datasetFolder;
  int datasetViews = 64;
  int datasetFrames = 256;
  int datasetRealtimeFrames = 1;
  bool hasDatasetSkinTint = false;
  bool hasDatasetCloseUps = false;
  float datasetNearPlane = 0.0f;
  vec3 skinTint = vec3(1.0f);
  vec3 cameraPos = model->cameraPos;
  vec3 cameraTarget = model->cameraTarget;

  int maxBounces = 8;
  const float roughness[2] = {0.45f, 0.3f};
  const float lobeMix = 0.15f;
  const float f0 = 0.028f;
  const float displacementMiddle = 0.5f;
  const float corneaIOR = 1.376f;
  const vec3 hairColors[2] = {vec3(0.30f, 0.20f, 0.12f), vec3(0.72f, 0.64f, 0.55f)};
  vec3 datasetHairColors[2] = {};
  bool hasDatasetHairColors = false;
  std::string folder = modelFolder.empty() ? app.folderContentRoot_ + model->folder : modelFolder + "/";

  for (int i = 1; i < argc; i++) {
    const char* arg = argv[i];
    const char* next = i + 1 < argc ? argv[i + 1] : nullptr;
    if (!strcmp(arg, "--no-ui")) {
      showUI = false;
    } else if (!strcmp(arg, "--timings")) {
      measureTime = true;
    } else if (!strcmp(arg, "--lambert")) {
      renderMode = RenderMode_Diffuse;
    } else if (!strcmp(arg, "--no-transmission")) {
      hasTransmission = false;
    } else if (!strcmp(arg, "--no-taa")) {
      hasTAA = false;
    } else if (!strcmp(arg, "--no-specular")) {
      hasSpecular = false;
    } else if (!strcmp(arg, "--no-bump")) {
      hasBump = false;
    } else if (!strcmp(arg, "--no-hat")) {
      hasHat = false;
    } else if (!strcmp(arg, "--no-hair")) {
      hasHair = false;
    } else if (!strcmp(arg, "--no-environment-sampling")) {
      hasEnvironmentSampling = false;
    } else if (!strcmp(arg, "--dataset-close-ups")) {
      hasDatasetCloseUps = true;
    } else if (!strcmp(arg, "--dataset-skin-tint")) {
      hasDatasetSkinTint = true;
    } else if (!strcmp(arg, "--white")) {
      hasAlbedoMap = false;
    } else if (!strcmp(arg, "--model") || !strcmp(arg, "--model-folder")) {
      i++;
    } else if (!strcmp(arg, "--exit-ray")) {
      exitLighting = std::max(exitLighting, 1);
    } else if (!strcmp(arg, "--exit-bounce")) {
      exitLighting = 2;
    } else if (!strcmp(arg, "--hair-rays")) {
      hasHairVoxels = false;
    } else if (!strcmp(arg, "--no-denoise")) {
      isDenoising = false;
    } else if (!next) {
      continue;
    } else if (!strcmp(arg, "--dump")) {
      dumpFile = argv[++i];
    } else if (!strcmp(arg, "--dataset")) {
      datasetFolder = argv[++i];
    } else if (!strcmp(arg, "--dataset-views")) {
      datasetViews = atoi(argv[++i]);
    } else if (!strcmp(arg, "--dataset-frames")) {
      datasetFrames = atoi(argv[++i]);
    } else if (!strcmp(arg, "--dataset-rt-frames")) {
      datasetRealtimeFrames = std::max(atoi(argv[++i]), 1);
    } else if (!strcmp(arg, "--mode")) {
      renderer = !strcmp(argv[++i], "reference") ? Renderer_Reference : Renderer_RealTime;
    } else if (!strcmp(arg, "--max-bounces")) {
      maxBounces = atoi(argv[++i]);
    } else if (!strcmp(arg, "--wind")) {
      windStrength = std::max((float)atof(argv[++i]), 0.0f);
    } else if (!strcmp(arg, "--network")) {
      const char* network = argv[++i];
      networkCompute = !strcmp(network, "compute");
      networkGraph = !strcmp(network, "graph");
    } else if (!strcmp(arg, "--dump-network")) {
      networkDump = argv[++i];
    } else if (!strcmp(arg, "--walks")) {
      numWalks = atoi(argv[++i]);
    } else if (!strcmp(arg, "--sss-samples")) {
      sssSamples = atoi(argv[++i]);
    } else if (!strcmp(arg, "--ao-rays")) {
      aoRays = atoi(argv[++i]);
    } else if (!strcmp(arg, "--ao-radius")) {
      aoRadius = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--spp")) {
      samplesPerFrame = atoi(argv[++i]);
    } else if (!strcmp(arg, "--subdivisions")) {
      numSubdivisions = atoi(argv[++i]);
    } else if (!strcmp(arg, "--displacement")) {
      displacementScale = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--max-walk")) {
      maxWalkSteps = atoi(argv[++i]);
    } else if (!strcmp(arg, "--radius-scale")) {
      radiusScale = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--anisotropy")) {
      anisotropy = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--light-elevation")) {
      lightElevation = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--light-azimuth")) {
      lightAzimuth = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--light-size")) {
      lightSize = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--light-intensity")) {
      lightIntensity = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--environment-rotation")) {
      environmentRotation = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--background")) {
      background = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--environment")) {
      environmentIntensity = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--exposure")) {
      exposure = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--near")) {
      nearPlane = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--fov")) {
      fov = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--radius") && i + 3 < argc) {
      radius = vec3((float)atof(argv[i + 1]), (float)atof(argv[i + 2]), (float)atof(argv[i + 3]));
      i += 3;
    } else if (!strcmp(arg, "--camera") && i + 3 < argc) {
      cameraPos = vec3((float)atof(argv[i + 1]), (float)atof(argv[i + 2]), (float)atof(argv[i + 3]));
      i += 3;
    } else if (!strcmp(arg, "--target") && i + 3 < argc) {
      cameraTarget = vec3((float)atof(argv[i + 1]), (float)atof(argv[i + 2]), (float)atof(argv[i + 3]));
      i += 3;
    }
  }

  lvk::IContext* ctx = app.ctx_.get();

  app.positioner_ = CameraPositioner_FirstPerson(cameraPos, cameraTarget, vec3(0.0f, 1.0f, 0.0f));
  app.positioner_.maxSpeed_ = 0.5f;
  app.positioner_.acceleration_ = 2.0f;

  HeightMap heightMap;
  SCOPE_EXIT {
    stbi_image_free(heightMap.texels);
  };
  SkinMesh mesh;
  lvk::Holder<lvk::TextureHandle> texAlbedo;
  lvk::Holder<lvk::TextureHandle> texEye;
  lvk::Holder<lvk::TextureHandle> texCloth;
  lvk::Holder<lvk::TextureHandle> texClothNormal;
  lvk::Holder<lvk::TextureHandle> texHeight;
  const bool isAlbedoMapRequested = hasAlbedoMap;
  const bool isBumpRequested = hasBump;

  lvk::Holder<lvk::TextureHandle> texEnvironment;
  lvk::Holder<lvk::BufferHandle> bufEnvironmentCdf;
  lvk::Holder<lvk::TextureHandle> texFiltered;
  uint32_t numFilteredMips = 1;
  vec3 environmentSH[9] = {};
  vec3 environmentSun = vec3(0.0f);
  vec3 environmentSunDir = vec3(0.0f, 1.0f, 0.0f);
  float environmentSunCos = 1.0f;
  int environmentWidth = 0;
  int environmentHeight = 0;
  {
    const std::vector<uint8_t> data = app.loadFile((app.folderContentRoot_ + "src/skybox_hdr/immenstadter_horn_2k.hdr").c_str());
    int channels = 0;
    float* texels =
        data.empty() ? nullptr : stbi_loadf_from_memory(data.data(), (int)data.size(), &environmentWidth, &environmentHeight, &channels, 4);
    SCOPE_EXIT {
      stbi_image_free(texels);
    };
    if (!texels) {
      LVK_ASSERT_MSG(false, "Cannot load the environment. Run `deploy_content.py` before running this app.");
      VULKAN_APP_EXIT();
    }
    const size_t w = (size_t)environmentWidth;
    const size_t h = (size_t)environmentHeight;
    std::vector<float> cdf((h + 1) + h * (w + 1), 0.0f);
    std::vector<double> rows(h);
    for (size_t y = 0; y != h; y++) {
      const double sinTheta = sin(M_PI * (double(y) + 0.5) / double(h));
      float* conditional = &cdf[(h + 1) + y * (w + 1)];
      double sum = 0.0;
      for (size_t x = 0; x != w; x++) {
        const float* c = &texels[4 * (y * w + x)];
        sum += (double(0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]) + 1e-4) * sinTheta;
        conditional[x + 1] = (float)sum;
      }
      for (size_t x = 1; x <= w; x++) {
        conditional[x] = x == w ? 1.0f : float(conditional[x] / sum);
      }
      rows[y] = sum;
    }
    double total = 0.0;
    for (size_t y = 0; y != h; y++) {
      total += rows[y];
      cdf[y + 1] = (float)total;
    }
    for (size_t y = 1; y <= h; y++) {
      cdf[y] = y == h ? 1.0f : float(cdf[y] / total);
    }
    texEnvironment = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_RGBA_F32,
        .dimensions = {(uint32_t)environmentWidth, (uint32_t)environmentHeight},
        .usage = lvk::TextureUsageBits_Sampled,
        .data = texels,
        .debugName = "Texture: environment",
    });
    bufEnvironmentCdf = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(float) * cdf.size(),
        .data = cdf.data(),
        .debugName = "Buffer: environment CDF",
    });
    double averageLuminance = 0.0;
    for (size_t y = 0; y != h; y++) {
      const double solidAngle = 2.0 * M_PI * M_PI / double(w * h) * sin(M_PI * (double(y) + 0.5) / double(h));
      for (size_t x = 0; x != w; x++) {
        const float* c = &texels[4 * (y * w + x)];
        averageLuminance += double(0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]) * solidAngle / (4.0 * M_PI);
      }
    }
    const double sunThreshold = 64.0 * averageLuminance;
    std::vector<glm::dvec3> skyTexels(w * h);
    glm::dvec3 sun = glm::dvec3(0.0);
    glm::dvec3 sunDirection = glm::dvec3(0.0);
    double sunSolidAngle = 0.0;
    glm::dvec3 sh[9] = {};
    for (size_t y = 0; y != h; y++) {
      const double theta = M_PI * (double(y) + 0.5) / double(h);
      const double solidAngle = 2.0 * M_PI * M_PI / double(w * h) * sin(theta);
      for (size_t x = 0; x != w; x++) {
        const double phi = (((double(x) + 0.5) / double(w)) - 0.5) * 2.0 * M_PI;
        const glm::dvec3 d = glm::dvec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
        const float* c = &texels[4 * (y * w + x)];
        const glm::dvec3 radiance = glm::dvec3(c[0], c[1], c[2]);
        const double luminance = glm::dot(radiance, glm::dvec3(0.2126, 0.7152, 0.0722));
        const bool isSun = luminance > sunThreshold;
        const glm::dvec3 sky = isSun ? radiance * (sunThreshold / luminance) : radiance;
        if (isSun) {
          sun += (radiance - sky) * solidAngle;
          sunDirection += d * ((luminance - sunThreshold) * solidAngle);
          sunSolidAngle += solidAngle;
        }
        const double basis[9] = {0.282095,
                                 0.488603 * d.y,
                                 0.488603 * d.z,
                                 0.488603 * d.x,
                                 1.092548 * d.x * d.y,
                                 1.092548 * d.y * d.z,
                                 0.315392 * (3.0 * d.z * d.z - 1.0),
                                 1.092548 * d.x * d.z,
                                 0.546274 * (d.x * d.x - d.y * d.y)};
        for (uint32_t i = 0; i != 9; i++) {
          sh[i] += sky * (basis[i] * solidAngle);
        }
        skyTexels[y * w + x] = sky;
      }
    }
    const double band[9] = {
        M_PI, 2.0 * M_PI / 3.0, 2.0 * M_PI / 3.0, 2.0 * M_PI / 3.0, M_PI / 4.0, M_PI / 4.0, M_PI / 4.0, M_PI / 4.0, M_PI / 4.0};
    for (uint32_t i = 0; i != 9; i++) {
      environmentSH[i] = vec3(sh[i] * band[i]);
    }
    environmentSun = vec3(sun);
    environmentSunDir = glm::length(sunDirection) > 0.0 ? vec3(glm::normalize(sunDirection)) : vec3(0.0f, 1.0f, 0.0f);
    environmentSunCos = float(1.0 - std::max(sunSolidAngle, 1e-6) / (2.0 * M_PI));
    LLOGL("Environment: sun (%.3f %.3f %.3f) irradiance (%.3f %.3f %.3f) over %.2e sr, sky irradiance up (%.3f %.3f %.3f)\n",
          environmentSunDir.x,
          environmentSunDir.y,
          environmentSunDir.z,
          environmentSun.x,
          environmentSun.y,
          environmentSun.z,
          sunSolidAngle,
          environmentSH[0].x * 0.282095f + environmentSH[1].x * 0.488603f,
          environmentSH[0].y * 0.282095f + environmentSH[1].y * 0.488603f,
          environmentSH[0].z * 0.282095f + environmentSH[1].z * 0.488603f);
    numFilteredMips = lvk::calcNumMipLevels((uint32_t)w, (uint32_t)h);
    const auto mipWidth = [w](uint32_t m) { return std::max<size_t>(w >> m, 1); };
    const auto mipHeight = [h](uint32_t m) { return std::max<size_t>(h >> m, 1); };
    std::vector<std::vector<glm::dvec3>> boxMips(numFilteredMips);
    boxMips[0] = std::move(skyTexels);
    for (uint32_t m = 1; m != numFilteredMips; m++) {
      const size_t pw = mipWidth(m - 1);
      const size_t ph = mipHeight(m - 1);
      const size_t mw = mipWidth(m);
      const size_t mh = mipHeight(m);
      const std::vector<glm::dvec3>& src = boxMips[m - 1];
      boxMips[m].resize(mw * mh);
      for (size_t y = 0; y != mh; y++) {
        for (size_t x = 0; x != mw; x++) {
          const size_t x0 = std::min(2 * x, pw - 1);
          const size_t x1 = std::min(2 * x + 1, pw - 1);
          const size_t y0 = std::min(2 * y, ph - 1);
          const size_t y1 = std::min(2 * y + 1, ph - 1);
          boxMips[m][y * mw + x] = 0.25 * (src[y0 * pw + x0] + src[y0 * pw + x1] + src[y1 * pw + x0] + src[y1 * pw + x1]);
        }
      }
    }
    const auto sampleBilinear = [&](uint32_t m, const glm::dvec3& d) {
      const size_t mw = mipWidth(m);
      const size_t mh = mipHeight(m);
      const double u = (atan2(d.z, d.x) / (2.0 * M_PI) + 0.5) * double(mw) - 0.5;
      const double v = acos(std::clamp(d.y, -1.0, 1.0)) / M_PI * double(mh) - 0.5;
      const double fu = floor(u);
      const double fv = floor(v);
      const double tx = u - fu;
      const double ty = v - fv;
      const int64_t xs[2] = {((int64_t)fu % (int64_t)mw + (int64_t)mw) % (int64_t)mw, ((int64_t)fu + 1) % (int64_t)mw};
      const int64_t ys[2] = {std::clamp<int64_t>((int64_t)fv, 0, (int64_t)mh - 1),
                             std::clamp<int64_t>((int64_t)fv + 1, 0, (int64_t)mh - 1)};
      const std::vector<glm::dvec3>& t = boxMips[m];
      return glm::mix(
          glm::mix(t[ys[0] * mw + xs[0]], t[ys[0] * mw + xs[1]], tx), glm::mix(t[ys[1] * mw + xs[0]], t[ys[1] * mw + xs[1]], tx), ty);
    };
    const uint32_t kFirstGGXMip = 4;
    const uint32_t kNumGGXSamples = 128;
    const double texelSolidAngle = 4.0 * M_PI / double(w * h);
    std::vector<uint64_t> halfTexels;
    for (uint32_t m = 0; m != numFilteredMips; m++) {
      const size_t mw = mipWidth(m);
      const size_t mh = mipHeight(m);
      const double alpha = std::min(2.0 * M_PI * double(1u << m) / double(w), 1.0);
      const double a2 = alpha * alpha;
      for (size_t y = 0; y != mh; y++) {
        const double theta = M_PI * (double(y) + 0.5) / double(mh);
        for (size_t x = 0; x != mw; x++) {
          if (m < kFirstGGXMip) {
            halfTexels.push_back(glm::packHalf4x16(glm::min(vec4(vec3(boxMips[m][y * mw + x]), 1.0f), vec4(65000.0f))));
            continue;
          }
          const double phi = (((double(x) + 0.5) / double(mw)) - 0.5) * 2.0 * M_PI;
          const glm::dvec3 n = glm::dvec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
          const glm::dvec3 t = glm::normalize(glm::cross(fabs(n.y) < 0.999 ? glm::dvec3(0.0, 1.0, 0.0) : glm::dvec3(1.0, 0.0, 0.0), n));
          const glm::dvec3 b = glm::cross(n, t);
          glm::dvec3 sum = glm::dvec3(0.0);
          double weight = 0.0;
          for (uint32_t i = 0; i != kNumGGXSamples; i++) {
            const double u = (double(i) + 0.5) / double(kNumGGXSamples);
            const double v = double(glm::bitfieldReverse(i)) / 4294967296.0;
            const double cosH = sqrt((1.0 - u) / (1.0 + (a2 - 1.0) * u));
            const double sinH = sqrt(std::max(1.0 - cosH * cosH, 0.0));
            const glm::dvec3 hv = t * (sinH * cos(2.0 * M_PI * v)) + b * (sinH * sin(2.0 * M_PI * v)) + n * cosH;
            const glm::dvec3 l = 2.0 * cosH * hv - n;
            const double NdotL = glm::dot(n, l);
            if (NdotL <= 0.0) {
              continue;
            }
            const double dd = cosH * cosH * (a2 - 1.0) + 1.0;
            const double pdf = a2 / (M_PI * dd * dd) / 4.0;
            const double lod =
                std::clamp(0.5 * log2(1.0 / (double(kNumGGXSamples) * pdf * texelSolidAngle)) + 1.0, 0.0, double(numFilteredMips - 1));
            const uint32_t lod0 = (uint32_t)lod;
            const uint32_t lod1 = std::min(lod0 + 1, numFilteredMips - 1);
            sum += glm::mix(sampleBilinear(lod0, l), sampleBilinear(lod1, l), lod - double(lod0)) * NdotL;
            weight += NdotL;
          }
          halfTexels.push_back(glm::packHalf4x16(glm::min(vec4(vec3(sum / std::max(weight, 1e-9)), 1.0f), vec4(65000.0f))));
        }
      }
    }
    texFiltered = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_RGBA_F16,
        .dimensions = {(uint32_t)w, (uint32_t)h},
        .usage = lvk::TextureUsageBits_Sampled,
        .numMipLevels = numFilteredMips,
        .data = halfTexels.data(),
        .dataNumMipLevels = numFilteredMips,
        .debugName = "Texture: environment (GGX prefiltered)",
    });
  }

  lvk::Holder<lvk::BufferHandle> bufVertices[2];
  lvk::Holder<lvk::BufferHandle> bufIndices;
  lvk::Holder<lvk::AccelStructHandle> blas[Material_Count];
  lvk::AccelStructInstance instances[Material_Count];
  uint32_t numInstances = 0;
  const glm::mat3x4 identity(1.0f);
  const auto createBLAS = [&](uint32_t material, lvk::BufferHandle vertices) {
    return ctx->createAccelerationStructure({
        .type = lvk::AccelStructType_BLAS,
        .geometryType = lvk::AccelStructGeomType_Triangles,
        .geometryFlags = uint8_t(lvk::AccelStructGeometryFlagBits_Opaque | lvk::AccelStructGeometryFlagBits_NoDuplicateAnyHit),
        .vertexFormat = lvk::VertexFormat_Float3,
        .vertexBuffer = vertices,
        .vertexStride = sizeof(SkinVertex),
        .numVertices = (uint32_t)mesh.vertices.size(),
        .indexFormat = lvk::IndexFormat_UI32,
        .indexBuffer = bufIndices,
        .buildRange =
            {
                .primitiveCount = mesh.numTriangles[material],
                .primitiveOffset = mesh.firstTriangle[material] * 3 * (uint32_t)sizeof(uint32_t),
            },
        .buildFlags = material == Material_Hair
                          ? uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace | lvk::AccelStructBuildFlagBits_AllowUpdate)
                          : uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace),
        .debugName = material == Material_Hair ? "BLAS: hair" : "BLAS",
    });
  };
  const auto createInstance = [&](uint32_t material, lvk::AccelStructHandle handle) {
    return lvk::AccelStructInstance{
        .transform = (const lvk::mat3x4&)identity,
        .instanceCustomIndex = material,
        .mask = 1u << material,
        .instanceShaderBindingTableRecordOffset = 0,
        .flags = material == Material_Hair ? 0u : (uint32_t)lvk::AccelStructInstanceFlagBits_TriangleFacingCullDisable,
        .accelerationStructureReference = ctx->gpuAddress(handle),
    };
  };
  lvk::Holder<lvk::BufferHandle> bufInstances;
  lvk::Holder<lvk::AccelStructHandle> tlas;
  lvk::Holder<lvk::AccelStructHandle> blasHair[2];
  lvk::Holder<lvk::BufferHandle> bufInstancesHair[2];
  lvk::Holder<lvk::AccelStructHandle> tlasHair[2];
  const auto createHairAccelStructs = [&]() {
    for (uint32_t slot = 0; slot != 2; slot++) {
      blasHair[slot] = createBLAS(Material_Hair, bufVertices[slot]);
      lvk::AccelStructInstance instancesHair[Material_Count];
      for (uint32_t i = 0; i != numInstances; i++) {
        instancesHair[i] = instances[i];
      }
      instancesHair[numInstances] = createInstance(Material_Hair, blasHair[slot]);
      bufInstancesHair[slot] = ctx->createBuffer({
          .usage = lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
          .storage = lvk::StorageType_HostVisible,
          .size = sizeof(lvk::AccelStructInstance) * (numInstances + 1),
          .data = instancesHair,
          .debugName = "Buffer: TLAS instances with hair",
      });
      tlasHair[slot] = ctx->createAccelerationStructure({
          .type = lvk::AccelStructType_TLAS,
          .geometryType = lvk::AccelStructGeomType_Instances,
          .instancesBuffer = bufInstancesHair[slot],
          .buildRange = {.primitiveCount = numInstances + 1},
          .buildFlags = uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace | lvk::AccelStructBuildFlagBits_AllowUpdate),
          .debugName = "TLAS with hair",
      });
    }
  };

  lvk::Holder<lvk::SamplerHandle> samplerHairGrid = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .wrapW = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: hair grid",
  });
  lvk::Holder<lvk::BufferHandle> bufHairRest;
  uint32_t numHairVoxels = 0;
  uint32_t numHairSegments = 0;
  lvk::Holder<lvk::BufferHandle> bufHairSegments;
  lvk::Holder<lvk::BufferHandle> bufHairDensity[2];
  lvk::Holder<lvk::TextureHandle> texHairGridSlot[2];
  const auto loadModel = [&]() -> bool {
    stbi_image_free(heightMap.texels);
    heightMap = HeightMap{};
    {
      const std::vector<uint8_t> data = app.loadFile((folder + "bump.png").c_str());
      int channels = 0;
      heightMap.texels = data.empty()
                             ? nullptr
                             : stbi_load_16_from_memory(data.data(), (int)data.size(), &heightMap.width, &heightMap.height, &channels, 1);
    }
    mesh = SkinMesh{};
    if (!loadSkinMesh(
            app, folder + model->mesh, std::clamp(numSubdivisions, 0, 5), heightMap, vec2(displacementScale, displacementMiddle), mesh)) {
      return false;
    }
    if (!isSkinOnly && model->eyes) {
      loadParts(app, folder + model->eyes, mesh);
    }
    if (!isSkinOnly && hasHat && model->hat) {
      loadParts(app, folder + model->hat, mesh);
    }
    if (!isSkinOnly && hasHair && model->hair) {
      loadHair(app, folder + model->hair, 1.0f, mesh);
    }
    if (model == &folderModel) {
      folderModel.cameraTarget =
          vec3(0.5f * (mesh.boundsMin.x + mesh.boundsMax.x), mesh.boundsMax.y - 0.12f, 0.5f * (mesh.boundsMin.z + mesh.boundsMax.z));
      folderModel.cameraPos = folderModel.cameraTarget + vec3(0.0f, 0.0f, 0.75f);
      app.positioner_.lookAt(folderModel.cameraPos, folderModel.cameraTarget, vec3(0.0f, 1.0f, 0.0f));
    }
    LLOGL("Triangles: skin %u, eyes %u, corneas %u, hair %u, hat %u\n",
          mesh.numTriangles[Material_Skin],
          mesh.numTriangles[Material_Eye],
          mesh.numTriangles[Material_Cornea],
          mesh.numTriangles[Material_Hair],
          mesh.numTriangles[Material_Cloth]);
    LLOGL("Head: %u vertices, %u triangles, bounds (%.3f %.3f %.3f) - (%.3f %.3f %.3f)\n",
          (uint32_t)mesh.vertices.size(),
          (uint32_t)mesh.indices.size() / 3,
          mesh.boundsMin.x,
          mesh.boundsMin.y,
          mesh.boundsMin.z,
          mesh.boundsMax.x,
          mesh.boundsMax.y,
          mesh.boundsMax.z);

    texAlbedo = loadSkinTexture(app, folder + model->albedo, lvk::Format_RGBA_SRGB8);
    texEye = mesh.numTriangles[Material_Eye] ? loadSkinTexture(app, folder + model->eyeAlbedo, lvk::Format_RGBA_SRGB8)
                                             : lvk::Holder<lvk::TextureHandle>{};
    texCloth = mesh.numTriangles[Material_Cloth] ? loadSkinTexture(app, folder + model->hatAlbedo, lvk::Format_RGBA_SRGB8)
                                                 : lvk::Holder<lvk::TextureHandle>{};
    texClothNormal = mesh.numTriangles[Material_Cloth] ? loadSkinTexture(app, folder + model->hatNormal, lvk::Format_RGBA_UN8)
                                                       : lvk::Holder<lvk::TextureHandle>{};
    texHeight = heightMap.texels ? ctx->createTexture({
                                       .type = lvk::TextureType_2D,
                                       .format = lvk::Format_R_UN16,
                                       .dimensions = {(uint32_t)heightMap.width, (uint32_t)heightMap.height},
                                       .usage = lvk::TextureUsageBits_Sampled,
                                       .data = heightMap.texels,
                                       .debugName = "Texture: height",
                                   })
                                 : lvk::Holder<lvk::TextureHandle>{};
    hasAlbedoMap = isAlbedoMapRequested && texAlbedo.valid();
    hasBump = isBumpRequested && texHeight.valid();
    for (uint32_t slot = 0; slot != 2; slot++) {
      bufVertices[slot] = slot == 0 || mesh.hairNumVertices
                              ? ctx->createBuffer({
                                    .usage = uint8_t(lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly),
                                    .storage = lvk::StorageType_Device,
                                    .size = sizeof(SkinVertex) * mesh.vertices.size(),
                                    .data = mesh.vertices.data(),
                                    .debugName = slot ? "Buffer: vertices (next wind)" : "Buffer: vertices",
                                })
                              : lvk::Holder<lvk::BufferHandle>{};
    }
    bufIndices = ctx->createBuffer({
        .usage = uint8_t(lvk::BufferUsageBits_Index | lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly),
        .storage = lvk::StorageType_Device,
        .size = sizeof(uint32_t) * mesh.indices.size(),
        .data = mesh.indices.data(),
        .debugName = "Buffer: indices",
    });
    numInstances = 0;
    for (uint32_t material = 0; material != Material_Count; material++) {
      blas[material] = {};
      if (!mesh.numTriangles[material] || material == Material_Hair) {
        continue;
      }
      blas[material] = createBLAS(material, bufVertices[0]);
      instances[numInstances++] = createInstance(material, blas[material]);
    }
    bufInstances = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
        .storage = lvk::StorageType_HostVisible,
        .size = sizeof(lvk::AccelStructInstance) * numInstances,
        .data = instances,
        .debugName = "Buffer: TLAS instances",
    });
    tlas = ctx->createAccelerationStructure({
        .type = lvk::AccelStructType_TLAS,
        .geometryType = lvk::AccelStructGeomType_Instances,
        .instancesBuffer = bufInstances,
        .buildRange = {.primitiveCount = numInstances},
        .buildFlags = lvk::AccelStructBuildFlagBits_PreferFastTrace,
        .debugName = "TLAS",
    });
    for (uint32_t slot = 0; slot != 2; slot++) {
      tlasHair[slot] = {};
      bufInstancesHair[slot] = {};
      blasHair[slot] = {};
    }
    std::vector<vec4> hairRest(mesh.hairNumVertices);
    for (uint32_t i = 0; i != mesh.hairNumVertices; i++) {
      const SkinVertex& v = mesh.vertices[mesh.hairFirstVertex + i];
      hairRest[i] = vec4(v.position, v.uv.y);
    }
    bufHairRest = mesh.hairNumVertices ? ctx->createBuffer({
                                             .usage = lvk::BufferUsageBits_Storage,
                                             .storage = lvk::StorageType_Device,
                                             .size = sizeof(vec4) * hairRest.size(),
                                             .data = hairRest.data(),
                                             .debugName = "Buffer: hair at rest",
                                         })
                                       : lvk::Holder<lvk::BufferHandle>{};
    numHairVoxels = mesh.hairGridDim[0] * mesh.hairGridDim[1] * mesh.hairGridDim[2];
    numHairSegments = (uint32_t)mesh.hairSegments.size();
    bufHairSegments = numHairSegments ? ctx->createBuffer({
                                            .usage = lvk::BufferUsageBits_Storage,
                                            .storage = lvk::StorageType_Device,
                                            .size = sizeof(uint32_t) * numHairSegments,
                                            .data = mesh.hairSegments.data(),
                                            .debugName = "Buffer: hair segments",
                                        })
                                      : lvk::Holder<lvk::BufferHandle>{};
    for (uint32_t slot = 0; slot != 2; slot++) {
      bufHairDensity[slot] = numHairSegments ? ctx->createBuffer({
                                                   .usage = lvk::BufferUsageBits_Storage,
                                                   .storage = lvk::StorageType_Device,
                                                   .size = sizeof(uint32_t) * numHairVoxels,
                                                   .debugName = slot ? "Buffer: hair density (next wind)" : "Buffer: hair density",
                                               })
                                             : lvk::Holder<lvk::BufferHandle>{};
      texHairGridSlot[slot] = numHairSegments ? ctx->createTexture({
                                                    .type = lvk::TextureType_3D,
                                                    .format = lvk::Format_R_F16,
                                                    .dimensions = {mesh.hairGridDim[0], mesh.hairGridDim[1], mesh.hairGridDim[2]},
                                                    .usage = uint8_t(lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage),
                                                    .numMipLevels = 5,
                                                    .debugName = "Texture: hair grid",
                                                })
                                              : lvk::Holder<lvk::TextureHandle>{};
    }
    if (numHairSegments) {
      LLOGL("Hair grid: %ux%ux%u, voxel %.2f mm\n",
            mesh.hairGridDim[0],
            mesh.hairGridDim[1],
            mesh.hairGridDim[2],
            mesh.hairGridVoxel * 1000.0f);
    }
    return true;
  };
  if (!loadModel()) {
    LVK_ASSERT_MSG(false, "Cannot load the head. Run `deploy_content.py` before running this app.");
    VULKAN_APP_EXIT();
  }
  lvk::Holder<lvk::BufferHandle> bufFrameSlot[2];
  for (lvk::Holder<lvk::BufferHandle>& buffer : bufFrameSlot) {
    buffer = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(GPUFrame),
        .debugName = "Buffer: frame",
    });
  }

  lvk::Holder<lvk::SamplerHandle> samplerLinear = ctx->createSampler({.debugName = "Sampler: linear"});
  lvk::Holder<lvk::SamplerHandle> samplerEnvironment = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .wrapV = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: environment",
  });
  lvk::Holder<lvk::SamplerHandle> samplerClamp = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .wrapW = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: clamp",
  });

  const lvk::Format formatAccumulation = lvk::Format_RGBA_F32;
  const lvk::Format formatBuffer = lvk::Format_RGBA_F16;
  const lvk::Format formatDepth = lvk::Format_Z_F32;

  const std::string codeTrace = std::string(kCodeDeclarations) + kCodeFullscreenPushConstants + kCodeFunctions + kCodeTraceFS;
  const std::string codeResolve = std::string(kCodeDeclarations) + kCodeFullscreenPushConstants + kCodeFunctions + kCodeResolveFS;
  const std::string codeTAA = std::string(kCodeDeclarations) + kCodeFullscreenPushConstants + kCodeFunctions + kCodeTAAFS;
  const std::string codeSurfaceVert = std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeSurfaceVS;
  const std::string codeSurfaceFrag =
      std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeFunctions + kCodeSurfaceIO + kCodeSurfaceFS + kCodeSurfaceMainFS;
  const std::string codeVisibilityFrag = std::string(kCodeDeclarations) + kCodeSurfacePushConstants + kCodeFunctions + kCodeVisibilityFS;
  const auto rayShader = [](const char* code) {
    std::string out = code;
    const size_t at = out.find("%PAYLOAD%");
    return at == std::string::npos ? out : out.replace(at, 9, kCodeRayPayload);
  };
  const std::string codeRayGen = std::string("#version 460\n") + "#define RT_PIPELINE 1\n" + kCodeRayGenHeader + kCodeRayPayload +
                                 kCodeDeclarations + kCodeRayGenPushConstants + kCodeFunctions + kCodeSurfaceFS + kCodeRayGenMain;
  const std::string codeRayClosestHit = rayShader(kCodeRayClosestHit);
  const std::string codeRayAnyHit = rayShader(kCodeRayAnyHit);
  const std::string codeRayMiss = rayShader(kCodeRayMiss);

  lvk::Holder<lvk::ShaderModuleHandle> smFullscreenVert =
      ctx->createShaderModule({kCodeFullscreenVS, lvk::Stage_Vert, "Shader Module: fullscreen (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> smTraceFrag =
      ctx->createShaderModule({codeTrace.c_str(), lvk::Stage_Frag, "Shader Module: trace (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smResolveFrag =
      ctx->createShaderModule({codeResolve.c_str(), lvk::Stage_Frag, "Shader Module: resolve (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smTAAFrag = ctx->createShaderModule({codeTAA.c_str(), lvk::Stage_Frag, "Shader Module: TAA (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smSurfaceVert =
      ctx->createShaderModule({codeSurfaceVert.c_str(), lvk::Stage_Vert, "Shader Module: surface (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> smSurfaceFrag =
      ctx->createShaderModule({codeSurfaceFrag.c_str(), lvk::Stage_Frag, "Shader Module: surface (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smVisibilityFrag =
      ctx->createShaderModule({codeVisibilityFrag.c_str(), lvk::Stage_Frag, "Shader Module: visibility (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smRayGen =
      ctx->createShaderModule({codeRayGen.c_str(), lvk::Stage_RayGen, "Shader Module: surface (raygen)"});
  lvk::Holder<lvk::ShaderModuleHandle> smRayClosestHit =
      ctx->createShaderModule({codeRayClosestHit.c_str(), lvk::Stage_ClosestHit, "Shader Module: surface (closest hit)"});
  lvk::Holder<lvk::ShaderModuleHandle> smRayAnyHit =
      ctx->createShaderModule({codeRayAnyHit.c_str(), lvk::Stage_AnyHit, "Shader Module: surface (any hit)"});
  lvk::Holder<lvk::ShaderModuleHandle> smRayMiss =
      ctx->createShaderModule({codeRayMiss.c_str(), lvk::Stage_Miss, "Shader Module: surface (miss)"});
  lvk::Holder<lvk::ShaderModuleHandle> smPresentFrag =
      ctx->createShaderModule({kCodePresentFS, lvk::Stage_Frag, "Shader Module: present (frag)"});

  lvk::Holder<lvk::RenderPipelineHandle> pipelineVisibility = ctx->createRenderPipeline({
      .smVert = smSurfaceVert,
      .smFrag = smVisibilityFrag,
      .color = {{.format = lvk::Format_RG_UI32}},
      .depthFormat = formatDepth,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: visibility",
  });
  lvk::Holder<lvk::RayTracingPipelineHandle> pipelineShading = ctx->createRayTracingPipeline({
      .smRayGen = {lvk::ShaderModuleHandle(smRayGen)},
      .smMiss = {lvk::ShaderModuleHandle(smRayMiss)},
      .hitGroups = {{.smClosestHit = smRayClosestHit, .smAnyHit = smRayAnyHit}},
      .maxRecursionDepth = 1,
      .debugName = "Pipeline: surface shading",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineTrace = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smTraceFrag,
      .color = {{.format = formatAccumulation}, {.format = formatAccumulation}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: trace",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineSurface = ctx->createRenderPipeline({
      .smVert = smSurfaceVert,
      .smFrag = smSurfaceFrag,
      .color = {{.format = formatBuffer},
                {.format = formatBuffer},
                {.format = formatBuffer},
                {.format = formatBuffer},
                {.format = formatBuffer},
                {.format = formatBuffer},
                {.format = formatBuffer}},
      .depthFormat = formatDepth,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: surface",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDepth = ctx->createRenderPipeline({
      .smVert = smSurfaceVert,
      .depthFormat = formatDepth,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: depth",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineCornea = ctx->createRenderPipeline({
      .smVert = smSurfaceVert,
      .smFrag = smSurfaceFrag,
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
      .depthFormat = formatDepth,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: meniscus",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineCoat = ctx->createRenderPipeline({
      .smVert = smSurfaceVert,
      .smFrag = smSurfaceFrag,
      .color = {{.format = formatBuffer, .colorWriteMask = 0},
                {.format = formatBuffer, .colorWriteMask = 0},
                {.format = formatBuffer, .colorWriteMask = 0},
                {.format = formatBuffer, .colorWriteMask = 0},
                {.format = formatBuffer, .colorWriteMask = 0},
                {.format = formatBuffer},
                {.format = formatBuffer}},
      .depthFormat = formatDepth,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: clear coat",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineResolve = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smResolveFrag,
      .color = {{.format = formatBuffer}, {.format = formatBuffer}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: resolve",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineTAA = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smTAAFrag,
      .color = {{.format = formatBuffer}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: TAA",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelinePresent = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smPresentFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: present",
  });

  const auto loadConvNet = [&](const char* fileName, uint32_t magic, uint32_t numOutputs, bool hasResidual) -> ConvNet {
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
      net.weights = ctx->createBuffer({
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
        net.modules.push_back(ctx->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: network layer (comp)"}));
        net.pipelines.push_back(ctx->createComputePipeline({.smComp = net.modules.back()}));
      }
      LLOGL("%s: %u inputs, %u levels, %zu layers, %zu weights\n",
            fileName,
            net.numInputs,
            net.numLevels,
            net.layers.size(),
            (data.size() - sizeof(header)) / sizeof(float));
    }
    return net;
  };
  ConvNet skinNet = loadConvNet("skin_denoise.bin", 0x4E444B53u, 3, true);
  const bool hasDenoiser = !skinNet.layers.empty();
  const auto loadGraphNet = [&](const char* fileName, uint32_t magic, uint32_t numInputs, uint32_t numOutputs) -> GraphNet {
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
  };
  const lvk::CooperativeMatrixShape coopTile =
      hasDenoiser ? lvk::getCooperativeMatrixShape(*ctx, lvk::Format_R_F16, lvk::Format_R_F16, lvk::Format_R_F32)
                  : lvk::CooperativeMatrixShape{};
  const uint32_t coopChannels = std::max(coopTile.k, coopTile.n);
  const bool hasCoopTile = coopTile.m && coopChannels % coopTile.k == 0 && coopChannels % coopTile.n == 0;
  const bool hasCooperativeMatrix = hasCoopTile;
  const bool hasDataGraph = ctx->supportsTensorsARM() && ctx->supportsDataGraphARM();
  int32_t inference = networkGraph && hasDataGraph              ? Inference_DataGraph
                      : networkCompute || !hasCooperativeMatrix ? Inference_Compute
                                                                : Inference_CooperativeMatrix;
  int32_t inferenceRequested = inference;
  if (networkGraph && !hasDataGraph) {
    LLOGW("VK_ARM_tensors and VK_ARM_data_graph are not available\n");
  }
  GraphNet skinGraph = hasDataGraph && hasDenoiser && skinNet.numInputs == 20 ? loadGraphNet("skin_denoise_q8.bin", 0x384E4B53u, 24, 3)
                                                                              : GraphNet{};
  bool hasSkinGraph = false;
  bool hasSkinCoop = false;
  bool isSkinAsync = false;
  const auto createGraphNet = [&](GraphNet& net, lvk::Dimensions dim, const char* debugName) {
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
    net.tensorInput = lvk::createTensorWithBuffer(*ctx, descInput, net.bufInput, debugName, &result);
    LVK_ASSERT_MSG(result.isOk(), "%s", result.message);
    net.tensorOutput = lvk::createTensorWithBuffer(*ctx, descOutput, net.bufOutput, debugName, &result);
    LVK_ASSERT_MSG(result.isOk(), "%s", result.message);
    const lvk::TensorDesc boundInputs[] = {ctx->getTensorDesc(net.tensorInput)};
    const lvk::TensorDesc boundOutputs[] = {ctx->getTensorDesc(net.tensorOutput)};
    const lvk::Holder<lvk::ShaderModuleHandle> smGraph =
        ctx->createShaderModule({spirv.data(), spirv.size() * sizeof(uint32_t), lvk::Stage_DataGraph, debugName});
    net.pipeline = ctx->createDataGraphPipeline(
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
  };
  const auto graphDefines = [](const GraphNet& net) {
    char text[128] = {};
    snprintf(text, sizeof(text), "#define GRAPH 1\n#define HWC 0\n#define OUTPUT_SCALE %.9g\n", net.outputScale);
    return std::string(text);
  };
  const auto createConvNetBuffers = [&](ConvNet& net, lvk::Dimensions dim) {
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
      net.buffers.push_back(ctx->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = std::max<size_t>(size, 1) * sizeof(float),
          .debugName = "Buffer: network activations",
      }));
    }
  };
  const auto dispatchConvNet = [&](lvk::ICommandBuffer& buf, const ConvNet& net, lvk::BufferHandle mask) {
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
          .inA = ctx->gpuAddress(bufA),
          .inB = ctx->gpuAddress(bufB),
          .weights = ctx->gpuAddress(net.weights),
          .outputs = ctx->gpuAddress(bufOut),
          .residual = ctx->gpuAddress(bufInputs),
          .mask = mask.valid() ? ctx->gpuAddress(mask) : 0u,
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
  };
  const auto padChannels = [coopChannels](uint32_t channels) -> uint32_t {
    return (channels + coopChannels - 1) / coopChannels * coopChannels;
  };
  const auto buildCoopNet = [&](const ConvNet& net, const char* name) -> CoopNet {
    CoopNet coop;
    if (!hasCoopTile || net.layers.empty()) {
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
      const uint32_t rows = std::clamp(8u / (numOutputsPadded / coopTile.n), 1u, 4u);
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
      for (uint32_t m = 0; m != coopTile.m; m++) {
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
               coopTile.m,
               coopTile.n,
               coopTile.k,
               kCoopBlockRows,
               coopTile.minSubgroupSize,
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
      coop.modules.push_back(ctx->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: network layer (comp)"}));
      coop.pipelines.push_back(ctx->createComputePipeline({.smComp = coop.modules.back()}));
    }
    coop.weights = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = halves.size() * sizeof(uint16_t),
        .data = halves.data(),
        .debugName = "Buffer: network f16 weights",
    });
    coop.biases = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = biases.size() * sizeof(float),
        .data = biases.data(),
        .debugName = "Buffer: network biases",
    });
    LLOGL("%s: f16 cooperative matrices %ux%ux%u, %zu passes, %zu buffers\n",
          name,
          coopTile.m,
          coopTile.n,
          coopTile.k,
          coop.layers.size(),
          coop.bufferDescs.size());
    return coop;
  };
  CoopNet skinCoop = buildCoopNet(skinNet, "Skin denoiser");
  const auto applyInference = [&]() {
    const bool isGraph = inference == Inference_DataGraph;
    const bool isCoop = inference != Inference_Compute;
    hasSkinGraph = isGraph && !skinGraph.convs.empty();
    hasSkinCoop = isCoop && !hasSkinGraph && !skinCoop.layers.empty();
    isSkinAsync = ctx->supportsAsyncCompute() && !hasSkinGraph;
  };
  applyInference();
  const auto releaseNetworks = [&]() {
    for (CoopNet* net : {&skinCoop}) {
      net->buffers.clear();
    }
    for (ConvNet* net : {&skinNet}) {
      net->buffers.clear();
    }
    for (GraphNet* net : {&skinGraph}) {
      net->pipeline = {};
      net->tensorInput = {};
      net->tensorOutput = {};
      net->bufInput = {};
      net->bufOutput = {};
    }
  };
  const auto createCoopBuffers = [&](CoopNet& net, lvk::Dimensions dim) {
    net.buffers.clear();
    if (net.layers.empty()) {
      return;
    }
    const uint32_t alignmentX = coopTile.m << (net.numLevels - 1);
    const uint32_t alignmentY = 1u << (net.numLevels - 1);
    net.width = ((dim.width + 1) / 2 + alignmentX - 1) / alignmentX * alignmentX;
    net.height = ((dim.height + 1) / 2 + alignmentY - 1) / alignmentY * alignmentY;
    for (const CoopBuffer& desc : net.bufferDescs) {
      const size_t numValues = size_t((net.width >> desc.level) + 2) * ((net.height >> desc.level) + 2) * desc.channels;
      const std::vector<uint8_t> zeros(numValues * (desc.isFloat ? 4 : 2), 0);
      net.buffers.push_back(ctx->createBuffer({
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = zeros.size(),
          .data = zeros.data(),
          .debugName = "Buffer: network activations",
      }));
    }
  };
  const auto dispatchCoopNet = [&](lvk::ICommandBuffer& buf, const CoopNet& net, lvk::BufferHandle mask) {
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
          .inA = ctx->gpuAddress(bufA),
          .inB = ctx->gpuAddress(bufB),
          .weights = ctx->gpuAddress(net.weights),
          .biases = ctx->gpuAddress(net.biases),
          .outputs = ctx->gpuAddress(bufOut),
          .mask = mask.valid() ? ctx->gpuAddress(mask) : 0u,
          .widthA = (int32_t)(net.width >> layer.levelA),
          .heightA = (int32_t)(net.height >> layer.levelA),
          .width = (int32_t)width,
          .height = (int32_t)height,
          .maskWidth = mask.valid() ? (int32_t)(net.width / kSkinMaskCell) : 0,
          .maskHeight = mask.valid() ? (int32_t)(net.height / kSkinMaskCell) : 0,
      });
      const uint32_t numGroups = (height + kCoopBlockRows - 1) / kCoopBlockRows * ((width / coopTile.m + layer.rows - 1) / layer.rows);
      buf.cmdDispatch({numGroups, 1, 1}, {.buffers = {layerBuffers, mask.valid() ? 4u : 3u}});
    }
  };
  const std::string codeHairWind = std::string(kCodeDeclarations) + kCodeHairWindCS;
  lvk::Holder<lvk::ShaderModuleHandle> smHairWindComp =
      ctx->createShaderModule({codeHairWind.c_str(), lvk::Stage_Comp, "Shader Module: hair wind (comp)"});
  lvk::Holder<lvk::ComputePipelineHandle> pipelineHairWind = ctx->createComputePipeline({.smComp = smHairWindComp});
  const std::string codeHairVoxelize = std::string(kCodeDeclarations) + kCodeHairVoxelizeCS;
  lvk::Holder<lvk::ShaderModuleHandle> smHairVoxelizeComp =
      ctx->createShaderModule({codeHairVoxelize.c_str(), lvk::Stage_Comp, "Shader Module: hair voxelize (comp)"});
  lvk::Holder<lvk::ComputePipelineHandle> pipelineHairVoxelize = ctx->createComputePipeline({.smComp = smHairVoxelizeComp});
  lvk::Holder<lvk::ShaderModuleHandle> smHairGridComp =
      ctx->createShaderModule({kCodeHairGridCS, lvk::Stage_Comp, "Shader Module: hair grid (comp)"});
  lvk::Holder<lvk::ComputePipelineHandle> pipelineHairGrid = ctx->createComputePipeline({.smComp = smHairGridComp});
  LLOGL("Inference: %s\n",
        inference == Inference_DataGraph ? "data graph"
        : inference == Inference_Compute ? "compute shaders"
                                         : "cooperative matrices");
  lvk::Holder<lvk::ShaderModuleHandle> smDenoiseMaskComp[2];
  lvk::Holder<lvk::ComputePipelineHandle> pipelineDenoiseMask[2];
  for (uint32_t i = 0; i != 2; i++) {
    const std::string code = "#define PASS " + std::to_string(i) + "\n" + kCodeDenoiseMaskCS;
    smDenoiseMaskComp[i] = ctx->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: denoiser mask (comp)"});
    pipelineDenoiseMask[i] = ctx->createComputePipeline({.smComp = smDenoiseMaskComp[i]});
  }
  lvk::Holder<lvk::ShaderModuleHandle> smDenoiseGatherComp;
  lvk::Holder<lvk::ShaderModuleHandle> smDenoiseComposeFrag;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineDenoiseGather;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineDenoiseCompose;
  const auto createSkinPipelines = [&]() {
    const std::string skinDefines =
        (hasSkinGraph  ? graphDefines(skinGraph)
         : hasSkinCoop ? "#define GRAPH 0\n#define HWC " + std::to_string(skinCoop.bufferDescs[0].channels) + "\n#define PREDICTION " +
                             std::to_string(skinCoop.bufferDescs[skinCoop.layers.back().bufferOut].channels) + "\n"
                       : std::string("#define GRAPH 0\n#define HWC 0\n")) +
        "#define INPUTS " + std::to_string(std::max(skinNet.numInputs, 16u)) + "\n";
    const std::string codeDenoiseGather = skinDefines + kCodeDenoiseGatherCS;
    const std::string codeDenoiseCompose = skinDefines + kCodeDenoiseComposeFS;
    smDenoiseGatherComp = ctx->createShaderModule({codeDenoiseGather.c_str(), lvk::Stage_Comp, "Shader Module: denoiser gather (comp)"});
    smDenoiseComposeFrag = ctx->createShaderModule({codeDenoiseCompose.c_str(), lvk::Stage_Frag, "Shader Module: denoiser compose (frag)"});
    pipelineDenoiseGather = ctx->createComputePipeline({.smComp = smDenoiseGatherComp});
    pipelineDenoiseCompose = ctx->createRenderPipeline({
        .smVert = smFullscreenVert,
        .smFrag = smDenoiseComposeFrag,
        .color = {{.format = formatBuffer}, {.format = formatBuffer}},
        .cullMode = lvk::CullMode_None,
        .debugName = "Pipeline: denoiser compose",
    });
  };
  createSkinPipelines();

  GPUStageTimer gpuTimer;
  gpuTimer.create(ctx, GPUTimestamp_NUM);

  lvk::Holder<lvk::TextureHandle> texAccumulation[2];
  lvk::Holder<lvk::TextureHandle> texAccumulationDiffuse[2];
  lvk::Holder<lvk::TextureHandle> texFeatures0Slot[2];
  lvk::Holder<lvk::TextureHandle> texFeatures1Slot[2];
  lvk::Holder<lvk::TextureHandle> texDiffuse;
  lvk::Holder<lvk::TextureHandle> texVisibility;
  lvk::Holder<lvk::TextureHandle> texScatterSlot[2];
  lvk::Holder<lvk::TextureHandle> texSurfaceSlot[2];
  lvk::Holder<lvk::TextureHandle> texGAlbedoSlot[2];
  lvk::Holder<lvk::TextureHandle> texDepthSlot[2];
  lvk::Holder<lvk::TextureHandle> texColor;
  lvk::Holder<lvk::TextureHandle> texHistory[2];
  lvk::Holder<lvk::BufferHandle> bufWalkHistory[2];
  lvk::Holder<lvk::BufferHandle> bufSkinMask[2];
  bool isWalkHistoryValid = false;
  int lastOcclusionRays = 0;
  float lastOcclusionRadius = 0.0f;
  GPUFrame lastLighting = {};
  lvk::Holder<lvk::TextureHandle> texWalkSlot[2];
  lvk::Holder<lvk::TextureHandle> texStrandsSlot[2];
  lvk::Holder<lvk::TextureHandle> texComposed;
  lvk::Holder<lvk::TextureHandle> texComposedDiffuse;
  uint32_t builtWidth = 0;
  uint32_t builtHeight = 0;
  uint32_t sampleIndex = 0;
  uint64_t frameIndex = 0;
  GPUFrame lastFrame = {};
  int lastRenderer = renderer;
  bool isHistoryValid = false;
  mat4 prevViewProj = mat4(1.0f);

  const bool isDataset = !datasetFolder.empty();
  uint32_t datasetView = 0;
  uint32_t datasetFrame = 0;
  uint32_t datasetRealtimeFrame = 0;
  std::vector<float> datasetMean;

  const auto readLayer = [ctx](lvk::TextureHandle texture, lvk::Dimensions dim, std::vector<float>& pixels) {
    const size_t numValues = 4 * size_t(dim.width) * dim.height;
    pixels.resize(numValues);
    if (ctx->getFormat(texture) == lvk::Format_RGBA_F16) {
      std::vector<uint16_t> halves(numValues);
      ctx->download(texture, {.dimensions = {dim.width, dim.height}}, halves.data());
      for (size_t j = 0; j != numValues; j++) {
        pixels[j] = glm::unpackHalf1x16(halves[j]);
      }
    } else {
      ctx->download(texture, {.dimensions = {dim.width, dim.height}}, pixels.data());
    }
  };

  const auto writeLayers = [ctx, &readLayer](
                               const std::string& fileName, const lvk::TextureHandle* textures, uint32_t numTextures, lvk::Dimensions dim) {
    FILE* file = fopen(fileName.c_str(), "wb");
    if (!file) {
      LLOGW("Cannot write %s\n", fileName.c_str());
      return;
    }
    const uint32_t header[3] = {dim.width, dim.height, numTextures};
    fwrite(header, sizeof(header), 1, file);
    std::vector<float> pixels;
    for (uint32_t i = 0; i != numTextures; i++) {
      readLayer(textures[i], dim, pixels);
      fwrite(pixels.data(), sizeof(float), pixels.size(), file);
    }
    fclose(file);
  };

  const lvk::Format formatSwapchain = ctx->getSwapchainFormat();
  const bool isSwapchainSRGB = formatSwapchain == lvk::Format_BGRA_SRGB8 || formatSwapchain == lvk::Format_RGBA_SRGB8;

  struct RealtimeFrame {
    uint64_t index = 0;
    uint32_t slot = 0;
    uint32_t windSlot = 0;
    lvk::Dimensions dim = {};
    GPUFrame frame = {};
    mat4 view = mat4(1.0f);
    mat4 viewProj = mat4(1.0f);
    bool isDenoised = false;
    bool isSkinMasked = false;
    bool isHistoryValid = false;
    lvk::SubmitHandle traceSubmit;
    lvk::SubmitHandle skinSubmit;
  };
  RealtimeFrame pendingFrame;
  bool hasPendingFrame = false;
  lvk::TextureHandle lastView;
  const bool isTraceAsync = ctx->supportsAsyncCompute();
  bool isHairGridValid[2] = {};
  lvk::SubmitHandle windSubmit;
  lvk::SubmitHandle lastFrameSubmit;
  vec3 windClock = vec3(0.0f);
  bool isWindPrimed = false;
  bool wasHairVoxelGrid = false;
  uint32_t windSlot = 0;
  const SkinModel* nextModel = nullptr;
  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    LVK_PROFILER_FUNCTION();

    if (nextModel) {
      ctx->wait(lvk::SubmitHandle{});
      const bool isNewModel = model != nextModel;
      model = nextModel;
      nextModel = nullptr;
      folder = app.folderContentRoot_ + model->folder;
      numSubdivisions = model->numSubdivisions;
      displacementScale = model->displacementScale;
      if (!loadModel()) {
        LVK_ASSERT_MSG(false, "Cannot load the head. Run `deploy_content.py` before running this app.");
        app.requestExit();
        return;
      }
      if (isNewModel) {
        app.positioner_ = CameraPositioner_FirstPerson(model->cameraPos, model->cameraTarget, vec3(0.0f, 1.0f, 0.0f));
        app.positioner_.maxSpeed_ = 0.5f;
        app.positioner_.acceleration_ = 2.0f;
      }
      isHairGridValid[0] = false;
      isHairGridValid[1] = false;
      isWindPrimed = false;
      wasHairVoxelGrid = false;
      windSlot = 0;
      windSubmit = {};
      builtWidth = 0;
    }

    const lvk::Dimensions dimSwapchain = ctx->getDimensions(views[0].colorTexture);
    const lvk::SurfaceTransform surfaceTransform = ctx->getSwapchainSurfaceTransform();
    const lvk::Dimensions dim = lvk::isQuarterTurn(surfaceTransform) ? lvk::Dimensions{dimSwapchain.height, dimSwapchain.width, 1}
                                                                     : dimSwapchain;

    if (inferenceRequested != inference) {
      inference = inferenceRequested;
      ctx->wait(lvk::SubmitHandle{});
      applyInference();
      releaseNetworks();
      createSkinPipelines();
      builtWidth = 0;
    }
    if (builtWidth != dim.width || builtHeight != dim.height) {
      builtWidth = dim.width;
      builtHeight = dim.height;
      const lvk::TextureDesc accumulationDesc = {
          .format = formatAccumulation,
          .dimensions = dim,
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
          .debugName = "Texture: accumulation",
      };
      for (uint32_t i = 0; i != 2; i++) {
        texAccumulation[i] = ctx->createTexture(accumulationDesc, "Texture: accumulation");
        texAccumulationDiffuse[i] = ctx->createTexture(accumulationDesc, "Texture: accumulation (diffuse)");
      }
      texVisibility = ctx->createTexture(
          {
              .format = lvk::Format_RG_UI32,
              .dimensions = dim,
              .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
              .debugName = "Texture: visibility",
          },
          "Texture: visibility");
      const lvk::TextureDesc bufferDesc = {
          .format = formatBuffer,
          .dimensions = dim,
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Storage,
          .debugName = "Texture: real-time",
      };
      for (uint32_t i = 0; i != 2; i++) {
        texScatterSlot[i] = ctx->createTexture(bufferDesc, "Texture: scatter");
        texSurfaceSlot[i] = ctx->createTexture(bufferDesc, "Texture: surface");
        texGAlbedoSlot[i] = ctx->createTexture(bufferDesc, "Texture: albedo");
        texFeatures0Slot[i] = ctx->createTexture(bufferDesc, "Texture: features 0");
        texFeatures1Slot[i] = ctx->createTexture(bufferDesc, "Texture: features 1");
        texWalkSlot[i] = ctx->createTexture(bufferDesc, "Texture: random walks");
        texStrandsSlot[i] = ctx->createTexture(bufferDesc, "Texture: hair strand counts");
        texDepthSlot[i] = ctx->createTexture({
            .format = formatDepth,
            .dimensions = dim,
            .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
            .debugName = "Texture: depth",
        });
        lvk::TextureHandle depthTextures[] = {texDepthSlot[i]};
        lvk::ICommandBuffer& transition = ctx->acquireCommandBuffer();
        transition.cmdTransitionToShaderReadOnly({depthTextures, 1}, lvk::Stage_Frag);
        ctx->wait(ctx->submit(transition));
      }
      texColor = ctx->createTexture(bufferDesc, "Texture: color");
      texDiffuse = ctx->createTexture(bufferDesc, "Texture: diffuse");
      const lvk::TextureDesc historyDesc = {
          .format = formatBuffer,
          .dimensions = dim,
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Storage,
          .debugName = "Texture: history",
      };
      texHistory[0] = ctx->createTexture(historyDesc, "Texture: history 0");
      texHistory[1] = ctx->createTexture(historyDesc, "Texture: history 1");
      texComposed = ctx->createTexture(bufferDesc, "Texture: denoised color");
      texComposedDiffuse = ctx->createTexture(bufferDesc, "Texture: denoised diffuse");
      if (hasSkinGraph) {
        createGraphNet(skinGraph, dim, "Skin denoiser");
      } else if (hasSkinCoop) {
        createCoopBuffers(skinCoop, dim);
      } else {
        createConvNetBuffers(skinNet, dim);
      }
      for (lvk::Holder<lvk::BufferHandle>& history : bufWalkHistory) {
        if (hasDenoiser) {
          history = ctx->createBuffer({
              .usage = lvk::BufferUsageBits_Storage,
              .storage = lvk::StorageType_Device,
              .size = size_t(hasSkinGraph  ? skinGraph.width * skinGraph.height
                             : hasSkinCoop ? skinCoop.width * skinCoop.height
                                           : skinNet.width * skinNet.height) *
                      32,
              .debugName = "Buffer: walk history",
          });
        }
      }
      for (lvk::Holder<lvk::BufferHandle>& mask : bufSkinMask) {
        mask = {};
        if (hasDenoiser && !hasSkinGraph) {
          const uint32_t width = hasSkinCoop ? skinCoop.width : skinNet.width;
          const uint32_t height = hasSkinCoop ? skinCoop.height : skinNet.height;
          mask = ctx->createBuffer({
              .usage = lvk::BufferUsageBits_Storage,
              .storage = lvk::StorageType_Device,
              .size = size_t(width / kSkinMaskCell) * (height / kSkinMaskCell) * sizeof(uint32_t),
              .debugName = "Buffer: skin mask",
          });
        }
      }
      isWalkHistoryValid = false;
      lastFrame = {};
      isHistoryValid = false;
      hasPendingFrame = false;
      lastView = {};
    }

    const uint32_t slot = uint32_t(frameIndex % 2);
    const lvk::TextureHandle texScatter = texScatterSlot[slot];
    const lvk::TextureHandle texSurface = texSurfaceSlot[slot];
    const lvk::TextureHandle texGAlbedo = texGAlbedoSlot[slot];
    const lvk::TextureHandle texFeatures0 = texFeatures0Slot[slot];
    const lvk::TextureHandle texFeatures1 = texFeatures1Slot[slot];
    const lvk::TextureHandle texWalk = texWalkSlot[slot];
    const lvk::TextureHandle texStrands = texStrandsSlot[slot];
    const lvk::TextureHandle texDepth = texDepthSlot[slot];
    const lvk::TextureHandle texHairGrid = texHairGridSlot[slot];
    const lvk::BufferHandle bufFrame = bufFrameSlot[slot];

    samplesPerFrame = std::clamp(samplesPerFrame, 1, 64);

    if (isDataset && !datasetFrame && datasetView < (uint32_t)datasetViews) {
      uint32_t state = datasetView * 2654435761u + 12345u;
      const auto random = [&state](float lo, float hi) -> float {
        state = state * 747796405u + 2891336453u;
        const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return lo + (hi - lo) * float((word >> 22u) ^ word) * (1.0f / 4294967296.0f);
      };
      const float targetX = random(-0.04f, 0.04f);
      const float targetY = random(-0.04f, 0.04f);
      const float targetZ = random(-0.04f, 0.04f);
      const float distance = random(0.3f, 0.9f);
      const float cameraAzimuth = glm::radians(random(-150.0f, 150.0f));
      const float cameraElevation = glm::radians(random(-25.0f, 35.0f));
      lightElevation = random(-10.0f, 75.0f);
      lightAzimuth = random(-180.0f, 180.0f);
      lightSize = random(2.0f, 12.0f);
      lightIntensity = random(1.5f, 5.0f);
      environmentRotation = random(-180.0f, 180.0f);
      environmentIntensity = random(0.15f, 0.6f);
      const float hairKind = random(0.0f, 1.0f);
      const float hairShade = random(0.0f, 1.0f);
      const float hairVariation = random(0.85f, 1.15f);
      const vec3 hairBase = hairKind < 0.35f   ? glm::mix(vec3(0.05f, 0.03f, 0.02f), vec3(0.45f, 0.30f, 0.18f), hairShade)
                            : hairKind < 0.65f ? glm::mix(vec3(0.55f, 0.40f, 0.25f), vec3(0.85f, 0.70f, 0.50f), hairShade)
                                               : vec3(0.5f + 0.45f * hairShade) * vec3(1.0f, 0.97f, 0.92f);
      datasetHairColors[0] = hairBase;
      datasetHairColors[1] = glm::min(hairBase * hairVariation, vec3(0.99f));
      hasDatasetHairColors = true;
      const float skinBrightness = random(0.45f, 1.3f);
      const float skinRedness = random(0.82f, 1.25f);
      skinTint = hasDatasetSkinTint ? skinBrightness * vec3(skinRedness, 1.0f, 2.0f - skinRedness) : vec3(1.0f);
      const uint32_t numSkinTriangles = mesh.numTriangles[Material_Skin];
      const uint32_t closeTriangle =
          mesh.firstTriangle[Material_Skin] + std::min((uint32_t)(random(0.0f, 1.0f) * float(numSkinTriangles)), numSkinTriangles - 1);
      const SkinVertex& closeVertex = mesh.vertices[mesh.indices[3 * closeTriangle]];
      const vec3 closeDir = glm::normalize(closeVertex.normal + vec3(random(-0.8f, 0.8f), random(-0.8f, 0.8f), random(-0.8f, 0.8f)));
      const float closeDistance = random(0.04f, 0.3f);
      const bool isBacklit = random(0.0f, 1.0f) < 0.6f;
      const float backlightAzimuth = glm::degrees(atan2f(closeDir.x, closeDir.z)) + 180.0f + random(-70.0f, 70.0f);
      const float backlightElevation = random(-15.0f, 45.0f);
      windStrength = 0.0f;
      const vec3 target = hasDatasetCloseUps ? closeVertex.position : model->cameraTarget + vec3(targetX, targetY, targetZ);
      const vec3 eye = hasDatasetCloseUps ? target + closeDir * closeDistance
                                          : target + distance * vec3(cosf(cameraElevation) * sinf(cameraAzimuth),
                                                                     sinf(cameraElevation),
                                                                     cosf(cameraElevation) * cosf(cameraAzimuth));
      const bool isVertical = std::abs(glm::normalize(eye - target).y) > 0.95f;
      lightAzimuth = hasDatasetCloseUps && isBacklit ? backlightAzimuth : lightAzimuth;
      lightElevation = hasDatasetCloseUps && isBacklit ? backlightElevation : lightElevation;
      datasetNearPlane = hasDatasetCloseUps ? 0.05f * closeDistance : 0.0f;
      app.positioner_.lookAt(eye, target, isVertical ? vec3(0.0f, 0.0f, 1.0f) : vec3(0.0f, 1.0f, 0.0f));
      renderer = Renderer_Reference;
      FILE* file = fopen((datasetFolder + "/" + model->name + "_views.txt").c_str(), datasetView ? "a" : "w");
      if (file) {
        fprintf(file,
                "%s %u eye %.4f %.4f %.4f target %.4f %.4f %.4f light %.2f %.2f %.2f %.3f environment %.2f %.3f hair %.3f %.3f %.3f\n",
                model->name,
                datasetView,
                eye.x,
                eye.y,
                eye.z,
                target.x,
                target.y,
                target.z,
                lightElevation,
                lightAzimuth,
                lightSize,
                lightIntensity,
                environmentRotation,
                environmentIntensity,
                datasetHairColors[0].x,
                datasetHairColors[0].y,
                datasetHairColors[0].z);
        fclose(file);
      }
    }
    sssSamples = std::clamp(sssSamples, 0, 256);

    if (renderer != lastRenderer) {
      lastRenderer = renderer;
      lastFrame = {};
      isHistoryValid = false;
      isWalkHistoryValid = false;
    }

    const float elevation = glm::radians(lightElevation);
    const float azimuth = glm::radians(lightAzimuth);
    const vec3 lightDir = vec3(cosf(elevation) * sinf(azimuth), sinf(elevation), cosf(elevation) * cosf(azimuth));
    const float cosLight = cosf(glm::radians(std::max(lightSize, 0.01f) * 0.5f));
    const float lightSolidAngle = 2.0f * float(M_PI) * (1.0f - cosLight);

    const mat4 view = app.camera_.getViewMatrix();
    const mat4 invView = glm::inverse(view);
    const float tanHalfFov = tanf(glm::radians(fov) * 0.5f);
    const float aspect = float(dim.width) / float(dim.height);
    const vec3 extent = mesh.boundsMax - mesh.boundsMin;

    const bool isDenoised = isDenoising && hasDenoiser && !isDataset;
    const lvk::TextureHandle texSourceColor = isDenoised ? texComposed : texColor;
    const lvk::TextureHandle texSourceDiffuse = isDenoised ? texComposedDiffuse : texDiffuse;
    const lvk::TextureHandle texFinalColor = texSourceColor;
    const lvk::TextureHandle texFinalDiffuse = texSourceDiffuse;
    const int walksPerPixel = isDenoised ? std::max(numWalks, 1) : numWalks;
    const int exitLightingMode = isDenoised ? 2 : exitLighting;
    GPUFrame frame = {
        .cameraPos = invView[3],
        .cameraRight = invView[0] * (tanHalfFov * aspect),
        .cameraUp = invView[1] * tanHalfFov,
        .cameraForward = -invView[2],
        .lightDir = vec4(lightDir, cosLight),
        .lightRadiance = vec4(vec3(lightIntensity / lightSolidAngle), lightSolidAngle),
        .meanFreePath = vec4(radius * (radiusScale * 0.001f), anisotropy),
        .specular = vec4(roughness[0], roughness[1], lobeMix, f0),
        .environment =
            vec4(environmentIntensity, cosf(glm::radians(environmentRotation)), sinf(glm::radians(environmentRotation)), background),
        .bump = vec4(displacementScale, 1.0f / float(std::max(heightMap.width, 1)), 1.0f / float(std::max(heightMap.height, 1)), 0.0f),
        .hairColors = {vec4(hasDatasetHairColors ? datasetHairColors[0]
                            : mesh.hasHairColors ? mesh.hairColors[0]
                                                 : hairColors[0],
                            0.0f),
                       vec4(hasDatasetHairColors ? datasetHairColors[1]
                            : mesh.hasHairColors ? mesh.hairColors[1]
                                                 : hairColors[1],
                            0.0f)},
        .cornea = vec4(corneaIOR, mesh.numCoatTriangles ? 1.0f : 0.0f, 0.0f, 0.0f),
        .skinTint = vec4(skinTint, 0.0f),
        .vertices = ctx->gpuAddress(bufVertices[0]),
        .indices = ctx->gpuAddress(bufIndices),
        .environmentCdf = ctx->gpuAddress(bufEnvironmentCdf),
        .resolution = vec2(dim.width, dim.height),
        .environmentWidth = (uint32_t)environmentWidth,
        .environmentHeight = (uint32_t)environmentHeight,
        .tlas = tlas.index(),
        .texAlbedo = texAlbedo.index(),
        .texHeight = texHeight.index(),
        .texEnvironment = texEnvironment.index(),
        .samplerLinear = samplerLinear.index(),
        .samplerEnvironment = samplerEnvironment.index(),
        .samplesPerFrame = (uint32_t)samplesPerFrame,
        .maxWalkSteps = (uint32_t)std::max(maxWalkSteps, 1),
        .maxBounces = (uint32_t)maxBounces,
        .mode = (uint32_t)renderMode,
        .flags = (hasSpecular ? Flag_Specular : 0u) | (hasBump ? Flag_Bump : 0u) | (hasAlbedoMap ? Flag_AlbedoMap : 0u) |
                 (hasEnvironmentSampling ? Flag_EnvironmentSampling : 0u) | (mesh.hasHairAlbedo ? Flag_HairAlbedo : 0u),
        .rayOffset = 2e-6f * std::max(extent.x, std::max(extent.y, extent.z)),
        .texEye = texEye.index(),
        .texCloth = texCloth.index(),
        .texClothNormal = texClothNormal.index(),
        .firstTriangle =
            {mesh.firstTriangle[0], mesh.firstTriangle[1], mesh.firstTriangle[2], mesh.firstTriangle[3], mesh.firstTriangle[4]},
        .texFiltered = texFiltered.index(),
        .numFilteredMips = numFilteredMips,
        .texScatter = texScatter.index(),
        .texSurface = texSurface.index(),
        .texGAlbedo = texGAlbedo.index(),
        .texDepth = texDepth.index(),
        .texColor = texFinalColor.index(),
        .samplerClamp = samplerClamp.index(),
        .realtimeFlags =
            (hasTransmission ? (uint32_t)RealtimeFlag_Transmission : 0u) | (exitLightingMode >= 1 ? (uint32_t)RealtimeFlag_ExitRay : 0u) |
            (exitLightingMode >= 2 ? (uint32_t)RealtimeFlag_ExitBounce : 0u) | (isDenoised ? (uint32_t)RealtimeFlag_Denoise : 0u) |
            (hasHairVoxels && texHairGrid.valid() ? (uint32_t)RealtimeFlag_HairVoxels : 0u) |
            ((uint32_t)std::clamp(walksPerPixel, 0, 64) << 8),
        .texStrands = texStrands.index(),
        .texHairGrid = texHairGrid.index(),
        .samplerHairGrid = samplerHairGrid.index(),
        .texFeatures1 = texFeatures1.index(),
        .texWalk = texWalk.index(),
        .texFeatures0 = texFeatures0.index(),
    };
    GPUFrame frameKey = frame;
    frameKey.texScatter = 0;
    frameKey.texSurface = 0;
    frameKey.texGAlbedo = 0;
    frameKey.texDepth = 0;
    frameKey.texStrands = 0;
    frameKey.texHairGrid = 0;
    frameKey.texFeatures0 = 0;
    frameKey.texFeatures1 = 0;
    frameKey.texWalk = 0;
    if (memcmp(&frameKey, &lastFrame, sizeof(frameKey))) {
      lastFrame = frameKey;
      sampleIndex = 0;
    }
    const GPUFrame lighting = {
        .lightDir = frame.lightDir,
        .lightRadiance = frame.lightRadiance,
        .meanFreePath = frame.meanFreePath,
        .specular = frame.specular,
        .environment = frame.environment,
        .bump = frame.bump,
        .hairColors = {frame.hairColors[0], frame.hairColors[1]},
        .skinTint = frame.skinTint,
        .mode = frame.mode,
        .flags = frame.flags,
        .realtimeFlags = frame.realtimeFlags,
    };
    const bool isOcclusionChanged = aoRays != lastOcclusionRays || aoRadius != lastOcclusionRadius;
    if (memcmp(&lighting, &lastLighting, sizeof(lighting)) || isOcclusionChanged) {
      lastLighting = lighting;
      lastOcclusionRays = aoRays;
      lastOcclusionRadius = aoRadius;
      isWalkHistoryValid = false;
    }

    const bool isRealTime = renderer == Renderer_RealTime;
    const mat4 viewProj =
        glm::perspective(glm::radians(fov), aspect, datasetNearPlane > 0.0f ? datasetNearPlane : nearPlane, 100.0f) * view;
    const uint32_t haltonIndex = uint32_t(frameIndex % 256) + 1;
    const vec2 jitter = hasTAA ? (vec2(halton(haltonIndex, 2), halton(haltonIndex, 3)) - 0.5f) * 2.0f / vec2(dim.width, dim.height)
                               : vec2(0.0f);
    const lvk::TextureHandle texCurrent = texAccumulation[frameIndex % 2];
    const lvk::TextureHandle texPrevious = texAccumulation[(frameIndex + 1) % 2];
    const lvk::TextureHandle texCurrentDiffuse = texAccumulationDiffuse[frameIndex % 2];
    const lvk::TextureHandle texPreviousDiffuse = texAccumulationDiffuse[(frameIndex + 1) % 2];
    const lvk::TextureHandle texHistoryCurrent = texHistory[frameIndex % 2];
    const lvk::TextureHandle texHistoryPrevious = texHistory[(frameIndex + 1) % 2];
    frame.texPrevious = texPrevious.index();
    frame.texPreviousDiffuse = texPreviousDiffuse.index();
    frame.sampleIndex = sampleIndex;
    frame.frameSeed = (uint32_t)frameIndex;
    frame.viewProj = viewProj;
    frame.invViewProj = glm::inverse(viewProj);
    frame.prevViewProj = isHistoryValid ? prevViewProj : viewProj;
    frame.reproject = mat4(glm::dmat4(frame.prevViewProj) * glm::inverse(glm::dmat4(viewProj)));
    frame.jitter = vec4(jitter, 0.0f, 0.0f);
    frame.realtime = vec4(float(sssSamples), 0.5f * float(dim.height) / tanHalfFov, isHistoryValid && hasTAA ? 0.1f : 1.0f, 0.0f);
    frame.texHistory = texHistoryPrevious.index();
    frame.realtime.w = float(std::clamp(aoRays, 0, 64));
    for (uint32_t i = 0; i != 9; i++) {
      frame.sh[i] = vec4(environmentSH[i], 0.0f);
    }
    const float rotationCos = cosf(glm::radians(environmentRotation));
    const float rotationSin = sinf(glm::radians(environmentRotation));
    frame.sunDir = vec4(rotationCos * environmentSunDir.x + rotationSin * environmentSunDir.z,
                        environmentSunDir.y,
                        -rotationSin * environmentSunDir.x + rotationCos * environmentSunDir.z,
                        environmentSunCos);
    frame.sunIrradiance = vec4(environmentSun, aoRadius);
    frame.hairGridMin = vec4(mesh.hairGridMin, mesh.hairGridVoxel);
    const bool isWindy = windStrength > 0.0f && mesh.hairNumVertices && !isDataset;
    const vec3 windDirection = glm::normalize(vec3(cosf(glm::radians(windAzimuth)), 0.15f, sinf(glm::radians(windAzimuth))));
    frame.wind = vec4(windDirection, isWindy ? windStrength * 0.001f : 0.0f);
    windClock = vec3(windClock.y, windClock.z, windClock.z + std::clamp(deltaSeconds, 0.0f, 0.1f));
    frame.windTime = vec4(windClock.y, windClock.x, 0.0f, 0.0f);
    frame.hairGridSize = vec4(vec3((float)mesh.hairGridDim[0], (float)mesh.hairGridDim[1], (float)mesh.hairGridDim[2]) * mesh.hairGridVoxel,
                              0.25f * glm::pi<float>() / mesh.hairGridVoxel);

    const bool isHairVoxelGrid = texHairGrid.valid() && isRealTime && (frame.realtimeFlags & RealtimeFlag_HairVoxels) != 0;
    const bool isWindModeChanged = isHairVoxelGrid != wasHairVoxelGrid;
    wasHairVoxelGrid = isHairVoxelGrid;
    const bool isWindRunning = isWindy && isWindPrimed && !isWindModeChanged;
    windSlot = isWindRunning ? windSlot ^ 1u : windSlot;
    frame.vertices = ctx->gpuAddress(bufVertices[windSlot]);
    const bool hasHairRays = mesh.numTriangles[Material_Hair] && !isHairVoxelGrid;
    if (hasHairRays && !tlasHair[0].valid()) {
      ctx->wait({});
      createHairAccelStructs();
    }
    frame.tlas = hasHairRays ? tlasHair[windSlot].index() : tlas.index();
    const float windTimeNext = windClock.z;

    const auto dispatchWind = [&](lvk::ICommandBuffer& cb,
                                  uint32_t slot,
                                  float strength,
                                  float time,
                                  lvk::SubmitHandle waitGraphics,
                                  lvk::SubmitHandle waitCompute = {}) {
      lvk::BufferHandle windBuffers[] = {bufVertices[slot], bufHairRest};
      cb.cmdBindComputePipeline(pipelineHairWind);
      cb.cmdPushConstants(HairWindPushConstants{
          .vertices = ctx->gpuAddress(bufVertices[slot]),
          .rest = ctx->gpuAddress(bufHairRest),
          .wind = vec4(windDirection, strength),
          .time = time,
          .first = mesh.hairFirstVertex,
          .count = mesh.hairNumVertices,
      });
      cb.cmdDispatch({(mesh.hairNumVertices + 63) / 64, 1, 1},
                     {.buffers = {windBuffers, 2},
                      .waitCompute = {&waitCompute, waitCompute.empty() ? 0u : 1u},
                      .waitGraphics = {&waitGraphics, waitGraphics.empty() ? 0u : 1u}});
    };
    const auto updateAccelStructs = [&](lvk::ICommandBuffer& cb, uint32_t slot) {
      lvk::AccelStructHandle hairBLAS[] = {blasHair[slot]};
      cb.cmdUpdateBLAS({hairBLAS, 1});
      cb.cmdUpdateTLAS(tlasHair[slot], bufInstancesHair[slot]);
    };
    const auto splatHair = [&](lvk::ICommandBuffer& cb, uint32_t slot) {
      lvk::BufferHandle splatBuffers[] = {bufHairDensity[slot], bufVertices[slot], bufHairSegments};
      cb.cmdFillBuffer(bufHairDensity[slot], 0, sizeof(uint32_t) * numHairVoxels, 0);
      cb.cmdBindComputePipeline(pipelineHairVoxelize);
      cb.cmdPushConstants(HairVoxelizePushConstants{
          .gridMin = vec4(mesh.hairGridMin, mesh.hairGridVoxel),
          .vertices = ctx->gpuAddress(bufVertices[slot]),
          .segments = ctx->gpuAddress(bufHairSegments),
          .density = ctx->gpuAddress(bufHairDensity[slot]),
          .dimX = mesh.hairGridDim[0],
          .dimY = mesh.hairGridDim[1],
          .dimZ = mesh.hairGridDim[2],
          .count = numHairSegments,
      });
      cb.cmdDispatch({(numHairSegments + 63) / 64, 1, 1}, {.buffers = {splatBuffers, 3}});
    };
    const auto resolveHairGrid = [&](lvk::ICommandBuffer& cb, uint32_t densitySlot, lvk::SubmitHandle waitCompute) {
      lvk::TextureHandle gridImages[] = {texHairGrid};
      lvk::BufferHandle gridBuffers[] = {bufHairDensity[densitySlot]};
      cb.cmdBindComputePipeline(pipelineHairGrid);
      cb.cmdPushConstants(HairGridPushConstants{
          .density = ctx->gpuAddress(bufHairDensity[densitySlot]),
          .dimX = mesh.hairGridDim[0],
          .dimY = mesh.hairGridDim[1],
          .dimZ = mesh.hairGridDim[2],
          .image = texHairGrid.index(),
      });
      cb.cmdDispatch(
          {mesh.hairGridDim[0] / 4, mesh.hairGridDim[1] / 4, mesh.hairGridDim[2] / 4},
          {.storageImages = {gridImages, 1}, .buffers = {gridBuffers, 1}, .waitCompute = {&waitCompute, waitCompute.empty() ? 0u : 1u}});
      cb.cmdGenerateMipmap(texHairGrid);
    };

    lvk::SubmitHandle hairSubmit = windSubmit;
    windSubmit = {};
    const auto moveHairNext = [&](lvk::ICommandBuffer& cb, lvk::SubmitHandle waitGraphics) {
      const uint32_t nextSlot = windSlot ^ 1u;
      dispatchWind(cb, nextSlot, frame.wind.w, windTimeNext, waitGraphics);
      if (isHairVoxelGrid) {
        splatHair(cb, nextSlot);
      } else {
        updateAccelStructs(cb, nextSlot);
      }
    };

    lvk::ICommandBuffer* buf = &ctx->acquireCommandBuffer();
    bool hasAsyncEnd = false;

    gpuTimer.beginFrame(*buf, frameIndex);
    buf->cmdPushDebugGroupLabel("Frame");
    buf->cmdUpdateBuffer(bufFrame, frame);
    if (isWindy && !isWindRunning) {
      dispatchWind(*buf, windSlot, frame.wind.w, frame.windTime.x, {}, hairSubmit);
      if (isHairVoxelGrid) {
        splatHair(*buf, windSlot);
        resolveHairGrid(*buf, windSlot, hairSubmit);
      } else {
        updateAccelStructs(*buf, windSlot);
      }
      isWindPrimed = true;
      isHairGridValid[0] = false;
      isHairGridValid[1] = false;
    } else if (!isWindy && (isWindPrimed || !isHairGridValid[slot]) && texHairGrid.valid()) {
      for (uint32_t i = 0; i != (isWindPrimed ? 2u : 0u); i++) {
        dispatchWind(*buf, i, 0.0f, 0.0f, {}, hairSubmit);
        if (tlasHair[i].valid()) {
          updateAccelStructs(*buf, i);
        }
      }
      isHairGridValid[0] = isHairGridValid[0] && !isWindPrimed;
      isHairGridValid[1] = isHairGridValid[1] && !isWindPrimed;
      splatHair(*buf, 0);
      resolveHairGrid(*buf, 0, hairSubmit);
      isWindPrimed = false;
      isHairGridValid[slot] = true;
    } else if (isWindRunning && isHairVoxelGrid) {
      resolveHairGrid(*buf, windSlot, hairSubmit);
    }

    const bool isShadingAsync = isTraceAsync;
    const auto flushGraphics = [&](lvk::TextureHandle* release, uint32_t numRelease) {
      buf->cmdPopDebugGroupLabel();
      const lvk::SubmitHandle handle = ctx->submit(*buf, {}, {release, numRelease});
      buf = &ctx->acquireCommandBuffer();
      buf->cmdPushDebugGroupLabel("Frame");
      return handle;
    };
    const auto surfaceTexturesOf = [&](const RealtimeFrame& f, lvk::TextureHandle* out) {
      uint32_t count = 0;
      out[count++] = texEnvironment;
      out[count++] = texFiltered;
      for (const lvk::TextureHandle texture : {lvk::TextureHandle(texHairGridSlot[f.slot]),
                                               lvk::TextureHandle(texAlbedo),
                                               lvk::TextureHandle(texHeight),
                                               lvk::TextureHandle(texEye),
                                               lvk::TextureHandle(texCloth),
                                               lvk::TextureHandle(texClothNormal)}) {
        if (texture.valid()) {
          out[count++] = texture;
        }
      }
      return count;
    };
    const auto rasterVisibility = [&](const RealtimeFrame& f) {
      buf->cmdPushDebugGroupLabel("Visibility");
      lvk::BufferHandle rasterBuffers[] = {bufFrameSlot[f.slot], bufVertices[f.windSlot], bufIndices};
      buf->cmdBeginRendering(
          lvk::RenderPass{
              .color = {{.loadOp = lvk::LoadOp_Clear,
                         .storeOp = lvk::StoreOp_Store,
                         .clearColor = {.uint32 = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}}}},
              .depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0f},
          },
          lvk::Framebuffer{.color = {{.texture = texVisibility}}, .depthStencil = {.texture = texDepthSlot[f.slot]}},
          {.buffers = {rasterBuffers, 3}, .waitCompute = {&hairSubmit, hairSubmit.empty() ? 0u : 1u}});
      buf->cmdBindRenderPipeline(pipelineVisibility);
      buf->cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
      buf->cmdBindIndexBuffer(bufIndices, lvk::IndexFormat_UI32);
      for (const Material material : {Material_Skin, Material_Eye, Material_Hair, Material_Cloth}) {
        if (mesh.numTriangles[material]) {
          buf->cmdPushConstants(SurfacePushConstants{.frame = ctx->gpuAddress(bufFrameSlot[f.slot]), .material = (uint32_t)material});
          buf->cmdDrawIndexed(mesh.numTriangles[material] * 3, 1, mesh.firstTriangle[material] * 3);
        }
      }
      buf->cmdEndRendering();
      lvk::TextureHandle depthTextures[] = {texDepthSlot[f.slot]};
      buf->cmdTransitionToShaderReadOnly({depthTextures, 1}, lvk::Stage_Frag);
      buf->cmdPopDebugGroupLabel();
    };
    const auto traceShading = [&](RealtimeFrame& f) {
      lvk::TextureHandle shadingTextures[9] = {texVisibility};
      const uint32_t numShadingTextures = 1 + surfaceTexturesOf(f, shadingTextures + 1);
      lvk::TextureHandle shadingOutputs[] = {texScatterSlot[f.slot],
                                             texSurfaceSlot[f.slot],
                                             texGAlbedoSlot[f.slot],
                                             texFeatures0Slot[f.slot],
                                             texFeatures1Slot[f.slot],
                                             texWalkSlot[f.slot],
                                             texStrandsSlot[f.slot]};
      lvk::BufferHandle shadingBuffers[] = {bufFrameSlot[f.slot], bufVertices[f.windSlot], bufIndices, bufEnvironmentCdf};
      lvk::TextureHandle visibility[] = {texVisibility};
      lvk::ICommandBuffer* cb = buf;
      if (isShadingAsync) {
        flushGraphics(visibility, 1);
        cb = &ctx->acquireCommandBuffer(true);
      }
      cb->cmdPushDebugGroupLabel(isShadingAsync ? "Surface shading (async)" : "Surface shading");
      cb->cmdBindRayTracingPipeline(pipelineShading);
      cb->cmdPushConstants(ShadingPushConstants{
          .frame = ctx->gpuAddress(bufFrameSlot[f.slot]),
          .texVisibility = texVisibility.index(),
          .texScatter = shadingOutputs[0].index(),
          .texSurface = shadingOutputs[1].index(),
          .texAlbedo = shadingOutputs[2].index(),
          .texFeatures0 = shadingOutputs[3].index(),
          .texFeatures1 = shadingOutputs[4].index(),
          .texWalk = shadingOutputs[5].index(),
          .texStrands = shadingOutputs[6].index(),
      });
      cb->cmdTraceRays(
          f.dim.width,
          f.dim.height,
          1,
          {.sampledImages = {shadingTextures, numShadingTextures}, .storageImages = {shadingOutputs, 7}, .buffers = {shadingBuffers, 4}});
      cb->cmdPopDebugGroupLabel();
      if (isShadingAsync) {
        gpuTimer.timestamp(*cb, GPUTimestamp_AsyncEnd);
        hasAsyncEnd = true;
        f.traceSubmit = ctx->submit(*cb, {}, {shadingOutputs, 7});
      }
    };
    const auto backResolve = [&](RealtimeFrame& f) {
      const uint32_t s = f.slot;
      lvk::TextureHandle outputs[] = {texScatterSlot[s],
                                      texSurfaceSlot[s],
                                      texGAlbedoSlot[s],
                                      texFeatures0Slot[s],
                                      texFeatures1Slot[s],
                                      texWalkSlot[s],
                                      texStrandsSlot[s]};
      buf->cmdPushDebugGroupLabel("Cornea and resolve");
      buf->cmdTransitionToShaderReadOnly({outputs, 7}, lvk::Stage_Frag);
      lvk::TextureHandle surfaceTextures[8];
      const uint32_t numSurfaceTextures = surfaceTexturesOf(f, surfaceTextures);
      lvk::BufferHandle surfaceBuffers[] = {bufFrameSlot[s], bufVertices[f.windSlot], bufIndices, bufEnvironmentCdf};
      buf->cmdBeginRendering(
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
              .depthStencil = {.texture = texDepthSlot[s]},
          },
          {.sampledImages = {surfaceTextures, numSurfaceTextures},
           .buffers = {surfaceBuffers, 4},
           .waitCompute = {&f.traceSubmit, f.traceSubmit.empty() ? 0u : 1u}});
      buf->cmdBindIndexBuffer(bufIndices, lvk::IndexFormat_UI32);
      const uint32_t numMeniscusTriangles = mesh.numTriangles[Material_Cornea] - mesh.numCoatTriangles;
      buf->cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = false});
      if (mesh.numCoatTriangles) {
        buf->cmdBindRenderPipeline(pipelineCoat);
        buf->cmdPushConstants(SurfacePushConstants{
            .frame = ctx->gpuAddress(bufFrameSlot[s]),
            .material = (uint32_t)Material_Cornea,
            .firstPrimitive = 0x80000000u,
        });
        buf->cmdDrawIndexed(mesh.numCoatTriangles * 3, 1, mesh.firstTriangle[Material_Cornea] * 3);
      }
      if (numMeniscusTriangles) {
        buf->cmdBindRenderPipeline(pipelineCornea);
        buf->cmdPushConstants(SurfacePushConstants{
            .frame = ctx->gpuAddress(bufFrameSlot[s]),
            .material = (uint32_t)Material_Cornea,
            .firstPrimitive = mesh.numCoatTriangles,
        });
        buf->cmdDrawIndexed(numMeniscusTriangles * 3, 1, (mesh.firstTriangle[Material_Cornea] + mesh.numCoatTriangles) * 3);
      }
      buf->cmdEndRendering();

      const bool hasGrid = texHairGridSlot[s].valid();
      lvk::TextureHandle resolveTextures[] = {outputs[0],
                                              outputs[1],
                                              outputs[2],
                                              texDepthSlot[s],
                                              texEnvironment,
                                              texFiltered,
                                              outputs[6],
                                              outputs[4],
                                              outputs[5],
                                              texHairGridSlot[s]};
      lvk::BufferHandle frameBuffers[] = {bufFrameSlot[s]};
      buf->cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store},
                                                       {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                             lvk::Framebuffer{.color = {{.texture = texColor}, {.texture = texDiffuse}}},
                             {.sampledImages = {resolveTextures, hasGrid ? 10u : 9u}, .buffers = {frameBuffers, 1}});
      buf->cmdBindRenderPipeline(pipelineResolve);
      buf->cmdPushConstants(TracePushConstants{.clipRotation = vec2(1.0f, 0.0f), .frame = ctx->gpuAddress(bufFrameSlot[s])});
      buf->cmdDraw(3);
      buf->cmdEndRendering();

      isWalkHistoryValid = isWalkHistoryValid && f.isDenoised;
      if (f.isDenoised) {
        const mat4 projection = f.viewProj * glm::inverse(f.view);
        const lvk::BufferHandle bufInputs = hasSkinGraph  ? skinGraph.bufInput
                                            : hasSkinCoop ? skinCoop.buffers[0]
                                                          : skinNet.buffers[DenoiseBuffer_Inputs];
        const uint32_t skinWidth = hasSkinGraph ? skinGraph.width : hasSkinCoop ? skinCoop.width : skinNet.width;
        const uint32_t skinHeight = hasSkinGraph ? skinGraph.height : hasSkinCoop ? skinCoop.height : skinNet.height;
        lvk::TextureHandle gatherTextures[] = {outputs[5], texDiffuse, outputs[2], outputs[3], outputs[4]};
        lvk::BufferHandle gatherBuffers[] = {bufInputs};
        buf->cmdBindComputePipeline(pipelineDenoiseGather);
        buf->cmdPushConstants(DenoiseGatherPushConstants{
            .inputs = ctx->gpuAddress(bufInputs),
            .texWalk = outputs[5].index(),
            .texDiffuse = texDiffuse.index(),
            .texAlbedo = outputs[2].index(),
            .texFeatures0 = outputs[3].index(),
            .texFeatures1 = outputs[4].index(),
            .width = (int32_t)f.dim.width,
            .height = (int32_t)f.dim.height,
            .widthHalf = (int32_t)skinWidth,
            .heightHalf = (int32_t)skinHeight,
            .walkOffset = (f.frame.frameSeed & 3u) | (isWalkHistoryValid ? 0u : 4u),
            .historyIn = ctx->gpuAddress(bufWalkHistory[(f.index + 1) % 2]),
            .historyOut = ctx->gpuAddress(bufWalkHistory[f.index % 2]),
            .reprojection = f.frame.prevViewProj * glm::inverse(f.view) *
                            glm::scale(mat4(1.0f), vec3(1.0f / projection[0][0], 1.0f / projection[1][1], -1.0f)),
        });
        isWalkHistoryValid = true;
        buf->cmdDispatch({(skinWidth + 7) / 8, (skinHeight + 7) / 8, 1},
                         {.sampledImages = {gatherTextures, 5}, .buffers = {gatherBuffers, 1}});
        if (f.isSkinMasked) {
          const uint32_t maskWidth = skinWidth / kSkinMaskCell;
          const uint32_t maskHeight = skinHeight / kSkinMaskCell;
          lvk::BufferHandle maskBuffers[] = {bufWalkHistory[f.index % 2], bufSkinMask[0], bufSkinMask[1]};
          for (uint32_t i = 0; i != 2; i++) {
            buf->cmdBindComputePipeline(pipelineDenoiseMask[i]);
            buf->cmdPushConstants(DenoiseMaskPushConstants{
                .history = ctx->gpuAddress(bufWalkHistory[f.index % 2]),
                .cells = ctx->gpuAddress(bufSkinMask[0]),
                .mask = ctx->gpuAddress(bufSkinMask[1]),
                .width = (int32_t)skinWidth,
                .height = (int32_t)skinHeight,
                .maskWidth = (int32_t)maskWidth,
                .maskHeight = (int32_t)maskHeight,
                .radius = (int32_t)skinNet.maskRadius,
            });
            buf->cmdDispatch({(maskWidth + 7) / 8, (maskHeight + 7) / 8, 1}, {.buffers = {maskBuffers, 3}});
          }
        }
      }
      buf->cmdPopDebugGroupLabel();
    };
    const auto runNets = [&](RealtimeFrame& f) {
      const bool hasSkinAsync = f.isDenoised && isSkinAsync;
      lvk::ICommandBuffer* compute = nullptr;
      if (hasSkinAsync) {
        flushGraphics(nullptr, 0);
        compute = &ctx->acquireCommandBuffer(true);
      }
      if (f.isDenoised) {
        lvk::ICommandBuffer& cb = hasSkinAsync ? *compute : *buf;
        cb.cmdPushDebugGroupLabel(hasSkinAsync ? "Skin network (async)" : "Skin network");
        if (hasSkinGraph) {
          const lvk::TensorHandle graphInputs[] = {skinGraph.tensorInput};
          const lvk::TensorHandle graphOutputs[] = {skinGraph.tensorOutput};
          cb.cmdDispatchDataGraph(skinGraph.pipeline, graphInputs, graphOutputs);
        } else if (hasSkinCoop) {
          dispatchCoopNet(cb, skinCoop, f.isSkinMasked ? bufSkinMask[1] : lvk::BufferHandle{});
        } else {
          dispatchConvNet(cb, skinNet, f.isSkinMasked ? bufSkinMask[1] : lvk::BufferHandle{});
        }
        cb.cmdPopDebugGroupLabel();
      }
      if (compute) {
        f.skinSubmit = ctx->submit(*compute);
      }
    };
    const auto backCompose = [&](RealtimeFrame& f) {
      const uint32_t s = f.slot;
      if (f.isDenoised) {
        const lvk::BufferHandle bufPrediction = hasSkinGraph  ? skinGraph.bufOutput
                                                : hasSkinCoop ? skinCoop.buffers[skinCoop.layers.back().bufferOut]
                                                              : skinNet.buffers[DenoiseBuffer_Prediction];
        const lvk::BufferHandle bufInputs = hasSkinGraph  ? skinGraph.bufInput
                                            : hasSkinCoop ? skinCoop.buffers[0]
                                                          : skinNet.buffers[DenoiseBuffer_Inputs];
        const uint32_t skinWidth = hasSkinGraph ? skinGraph.width : hasSkinCoop ? skinCoop.width : skinNet.width;
        const uint32_t skinHeight = hasSkinGraph ? skinGraph.height : hasSkinCoop ? skinCoop.height : skinNet.height;
        buf->cmdPushDebugGroupLabel("Skin compose");
        lvk::TextureHandle composeTextures[] = {texColor, texDiffuse, texGAlbedoSlot[s], texFeatures1Slot[s]};
        lvk::BufferHandle composeBuffers[] = {bufPrediction, bufInputs, bufWalkHistory[f.index % 2]};
        buf->cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store},
                                                         {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                               lvk::Framebuffer{.color = {{.texture = texComposed}, {.texture = texComposedDiffuse}}},
                               {.sampledImages = {composeTextures, 4},
                                .buffers = {composeBuffers, 3},
                                .waitCompute = {&f.skinSubmit, f.skinSubmit.empty() ? 0u : 1u}});
        buf->cmdBindRenderPipeline(pipelineDenoiseCompose);
        buf->cmdPushConstants(DenoiseComposePushConstants{
            .clipRotation = vec2(1.0f, 0.0f),
            .prediction = ctx->gpuAddress(bufPrediction),
            .inputs = ctx->gpuAddress(bufInputs),
            .texColor = texColor.index(),
            .texDiffuse = texDiffuse.index(),
            .texAlbedo = texGAlbedoSlot[s].index(),
            .texFeatures1 = texFeatures1Slot[s].index(),
            .widthHalf = (int32_t)skinWidth,
            .heightHalf = (int32_t)skinHeight,
            .aux = ctx->gpuAddress(bufWalkHistory[f.index % 2]),
        });
        buf->cmdDraw(3);
        buf->cmdEndRendering();
        buf->cmdPopDebugGroupLabel();
      }
    };
    const auto backFinish = [&](RealtimeFrame& f) {
      const uint32_t s = f.slot;
      const lvk::TextureHandle texSourceColorOf = f.isDenoised ? texComposed : texColor;
      const lvk::TextureHandle texHistoryCurrentOf = texHistory[f.index % 2];
      const lvk::TextureHandle texHistoryPreviousOf = texHistory[(f.index + 1) % 2];
      buf->cmdPushDebugGroupLabel("TAA");
      lvk::TextureHandle taaTextures[] = {texSourceColorOf, texDepthSlot[s], texHistoryPreviousOf, texFeatures1Slot[s]};
      lvk::BufferHandle frameBuffers[] = {bufFrameSlot[s]};
      buf->cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                             lvk::Framebuffer{.color = {{.texture = texHistoryCurrentOf}}},
                             {.sampledImages = {taaTextures, 4}, .buffers = {frameBuffers, 1}});
      buf->cmdBindRenderPipeline(pipelineTAA);
      buf->cmdPushConstants(TracePushConstants{.clipRotation = vec2(1.0f, 0.0f), .frame = ctx->gpuAddress(bufFrameSlot[s])});
      buf->cmdDraw(3);
      buf->cmdEndRendering();
      buf->cmdPopDebugGroupLabel();
      return texHistoryCurrentOf;
    };

    const bool isPipelined = isRealTime && !isDataset && dumpFile.empty() && networkDump.empty() && ctx->supportsAsyncCompute();
    lvk::TextureHandle texView = texCurrent;
    if (isRealTime) {
      RealtimeFrame currentFrame = {
          .index = frameIndex,
          .slot = slot,
          .windSlot = windSlot,
          .dim = dim,
          .frame = frame,
          .view = view,
          .viewProj = viewProj,
          .isDenoised = isDenoised,
          .isSkinMasked = isDenoised && !hasSkinGraph,
          .isHistoryValid = isHistoryValid,
      };
      const bool hasFinished = !isPipelined || hasPendingFrame;
      if (isPipelined && hasPendingFrame) {
        backResolve(pendingFrame);
        runNets(pendingFrame);
      }
      rasterVisibility(currentFrame);
      gpuTimer.timestamp(*buf, GPUTimestamp_Render);
      traceShading(currentFrame);
      if (!isPipelined) {
        backResolve(currentFrame);
        runNets(currentFrame);
      }
      gpuTimer.timestamp(*buf, GPUTimestamp_Resolve);
      RealtimeFrame& finished = isPipelined ? pendingFrame : currentFrame;
      if (hasFinished) {
        backCompose(finished);
      }
      gpuTimer.timestamp(*buf, GPUTimestamp_Denoise);
      texView = hasFinished ? backFinish(finished) : lastView.valid() ? lastView : lvk::TextureHandle(texHistory[frameIndex % 2]);
      gpuTimer.timestamp(*buf, GPUTimestamp_TAA);
      pendingFrame = currentFrame;
      hasPendingFrame = isPipelined;
      buf->cmdPopDebugGroupLabel();
      buf->cmdPushDebugGroupLabel("Present");
      isHistoryValid = true;
      prevViewProj = viewProj;
    } else {
      lvk::TextureHandle sampledTextures[8] = {texPrevious, texPreviousDiffuse, texEnvironment};
      size_t numSampledTextures = 3;
      for (const lvk::TextureHandle texture : {lvk::TextureHandle(texAlbedo),
                                               lvk::TextureHandle(texHeight),
                                               lvk::TextureHandle(texEye),
                                               lvk::TextureHandle(texCloth),
                                               lvk::TextureHandle(texClothNormal)}) {
        if (texture.valid()) {
          sampledTextures[numSampledTextures++] = texture;
        }
      }
      lvk::BufferHandle buffers[] = {bufFrame, bufVertices[windSlot], bufIndices, bufEnvironmentCdf};
      buf->cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store},
                                                       {.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                             lvk::Framebuffer{.color = {{.texture = texCurrent}, {.texture = texCurrentDiffuse}}},
                             {.sampledImages = {sampledTextures, numSampledTextures},
                              .buffers = {buffers, 4},
                              .waitCompute = {&hairSubmit, hairSubmit.empty() ? 0u : 1u}});
      buf->cmdBindRenderPipeline(pipelineTrace);
      buf->cmdPushConstants(TracePushConstants{
          .clipRotation = vec2(1.0f, 0.0f),
          .frame = ctx->gpuAddress(bufFrame),
      });
      buf->cmdDraw(3);
      buf->cmdEndRendering();
      gpuTimer.timestamp(*buf, GPUTimestamp_Render);
      gpuTimer.timestamp(*buf, GPUTimestamp_Resolve);
      gpuTimer.timestamp(*buf, GPUTimestamp_Denoise);
      gpuTimer.timestamp(*buf, GPUTimestamp_TAA);
      buf->cmdPopDebugGroupLabel();
      buf->cmdPushDebugGroupLabel("Present");
      isHistoryValid = false;
      hasPendingFrame = false;
    }

    const lvk::Framebuffer framebuffer = {.color = {{.texture = views[0].colorTexture}}};

    buf->cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                           framebuffer,
                           {.sampledImages = {texView}});
    buf->cmdBindRenderPipeline(pipelinePresent);
    buf->cmdPushConstants(PresentPushConstants{
        .clipRotation = getClipRotation(ctx),
        .texColor = texView.index(),
        .sampler0 = samplerClamp.index(),
        .exposure = exposure,
        .isSRGB = isSwapchainSRGB ? 1u : 0u,
    });
    buf->cmdDraw(3);

    app.imgui_->beginFrame(framebuffer);
    if (showUI) {
      ImGui::Begin("Neural Skin", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
      ImGui::RadioButton("Real-time", &renderer, Renderer_RealTime);
      ImGui::SameLine();
      ImGui::RadioButton("Reference (path tracing)", &renderer, Renderer_Reference);
      ImGui::SeparatorText("Head");
      for (const SkinModel& m : kSkinModels) {
        if (ImGui::RadioButton(m.title, model == &m) && model != &m) {
          nextModel = &m;
        }
        ImGui::SameLine();
      }
      ImGui::NewLine();
      if (ImGui::Checkbox("Skin only", &isSkinOnly)) {
        nextModel = nextModel ? nextModel : model;
      }
      if (isRealTime) {
        ImGui::SeparatorText("Hair shadows");
        ImGui::BeginDisabled(!texHairGrid.valid());
        if (ImGui::RadioButton("Ray tracing", !hasHairVoxels)) {
          hasHairVoxels = false;
        }
        ImGui::SameLine();
        if (ImGui::RadioButton("Voxels", hasHairVoxels)) {
          hasHairVoxels = true;
        }
        ImGui::EndDisabled();
        ImGui::SeparatorText("Neural networks");
        ImGui::BeginDisabled(!hasDenoiser);
        ImGui::Checkbox("Skin denoiser", &isDenoising);
        ImGui::EndDisabled();
        ImGui::SeparatorText("Inference");
        ImGui::BeginDisabled(!hasCooperativeMatrix);
        ImGui::RadioButton("Cooperative matrices", &inferenceRequested, Inference_CooperativeMatrix);
        ImGui::EndDisabled();
        ImGui::RadioButton("Compute shaders", &inferenceRequested, Inference_Compute);
        ImGui::BeginDisabled(!hasDataGraph);
        ImGui::RadioButton("Data graph", &inferenceRequested, Inference_DataGraph);
        ImGui::EndDisabled();
      } else {
        ImGui::Text("Samples per pixel: %u", sampleIndex * samplesPerFrame);
        ImGui::SliderInt("Paths per frame", &samplesPerFrame, 1, 16);
      }
      if (mesh.hairNumVertices) {
        ImGui::SeparatorText("Wind");
        ImGui::SliderFloat("Strength", &windStrength, 0.0f, 20.0f, "%.1f mm");
        ImGui::SliderFloat("Direction", &windAzimuth, -180.0f, 180.0f, "%.0f deg");
      }
      ImGui::SeparatorText("Lighting");
      ImGui::SliderFloat("Light elevation", &lightElevation, -90.0f, 90.0f, "%.0f deg");
      ImGui::SliderFloat("Light azimuth", &lightAzimuth, -180.0f, 180.0f, "%.0f deg");
      ImGui::SliderFloat("Environment rotation", &environmentRotation, -180.0f, 180.0f, "%.0f deg");
      ImGui::SliderFloat("Exposure", &exposure, 0.01f, 8.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
      ImGui::End();
      const GPUStageTimer::Row rowsRealTime[] = {
          {"Frame", GPUTimestamp_Begin, ImVec4(1.0f, 1.0f, 1.0f, 1.0f)},
          {"Surface", GPUTimestamp_Render, ImVec4(1.0f, 0.85f, 0.3f, 1.0f)},
          {"SSS", GPUTimestamp_Resolve, ImVec4(1.0f, 0.45f, 0.45f, 1.0f)},
          {"Denoiser", GPUTimestamp_Denoise, ImVec4(0.45f, 1.0f, 0.55f, 1.0f)},
          {"TAA", GPUTimestamp_TAA, ImVec4(0.4f, 0.7f, 1.0f, 1.0f)},
          {"Present", GPUTimestamp_Present, ImVec4(0.75f, 0.6f, 1.0f, 1.0f)},
      };
      const GPUStageTimer::Row rowsReference[] = {
          {"Frame", GPUTimestamp_Begin, ImVec4(1.0f, 1.0f, 1.0f, 1.0f)},
          {"Path tracing", GPUTimestamp_Render, ImVec4(1.0f, 0.85f, 0.3f, 1.0f)},
          {"Present", GPUTimestamp_Present, ImVec4(0.75f, 0.6f, 1.0f, 1.0f)},
      };
      if (isRealTime) {
        gpuTimer.drawWindow(rowsRealTime);
      } else {
        gpuTimer.drawWindow(rowsReference);
      }
      app.drawFPS();
    }
    app.imgui_->endFrame(*buf);

    buf->cmdEndRendering();

    if (!hasAsyncEnd) {
      gpuTimer.timestamp(*buf, GPUTimestamp_AsyncEnd);
    }
    gpuTimer.timestamp(*buf, GPUTimestamp_Present);
    buf->cmdPopDebugGroupLabel();

    lastFrameSubmit = ctx->submit(*buf, views[0].colorTexture);
    if (isWindy) {
      lvk::ICommandBuffer& windBuf = ctx->acquireCommandBuffer(true);
      windBuf.cmdPushDebugGroupLabel("Wind (async)");
      moveHairNext(windBuf, lastFrameSubmit);
      windBuf.cmdPopDebugGroupLabel();
      const lvk::SubmitHandle submitted = ctx->submit(windBuf);
      windSubmit = ctx->supportsAsyncCompute() ? submitted : lvk::SubmitHandle{};
    }

    lastView = texView;
    gpuTimer.endFrame(ctx);
    if (measureTime && gpuTimer.isMeasuring && frameIndex % 100 == 0) {
      LLOGL("GPU time, ms: frame %.2f | surface %.2f, SSS %.2f, denoiser %.2f, TAA %.2f, present %.2f\n",
            std::max(gpuTimer.frameTime,
                     gpuTimer.stageTime[GPUTimestamp_Render] + gpuTimer.stageTime[GPUTimestamp_Resolve] +
                         gpuTimer.stageTime[GPUTimestamp_Denoise] + gpuTimer.stageTime[GPUTimestamp_TAA] +
                         gpuTimer.stageTime[GPUTimestamp_Present]),
            gpuTimer.stageTime[GPUTimestamp_Render],
            gpuTimer.stageTime[GPUTimestamp_Resolve],
            gpuTimer.stageTime[GPUTimestamp_Denoise],
            gpuTimer.stageTime[GPUTimestamp_TAA],
            gpuTimer.stageTime[GPUTimestamp_Present]);
    }

    const lvk::TextureHandle referenceLayers[] = {texCurrent, texCurrentDiffuse};
    const lvk::TextureHandle realtimeLayers[] = {
        texView, texFinalColor, texFinalDiffuse, texGAlbedo, texFeatures0, texFeatures1, texScatter, texSurface, texWalk, texStrands};
    if (!networkDump.empty() && app.cfg_.screenshotFrameNumber == frameIndex + 1) {
      const auto dumpGraphNet = [ctx, &networkDump](const GraphNet& net, const char* name) {
        if (net.convs.empty()) {
          return;
        }
        const size_t numPixels = size_t(net.width) * net.height;
        std::vector<uint8_t> data(numPixels * (net.numInputs + 2 * net.numOutputs));
        const auto downloadBuffer = [ctx](lvk::BufferHandle buffer, void* out, size_t size) {
          lvk::Holder<lvk::BufferHandle> staging = ctx->createBuffer({
              .usage = lvk::BufferUsageBits_Storage,
              .storage = lvk::StorageType_HostVisible,
              .size = size,
              .debugName = "Buffer: download staging",
          });
          lvk::ICommandBuffer& cmd = ctx->acquireCommandBuffer();
          cmd.cmdBarrier({
              .srcStages = lvk::PipelineStageBits_AllCommands,
              .srcAccess = lvk::AccessBits_ShaderWrite | lvk::AccessBits_TransferWrite,
              .dstStages = lvk::PipelineStageBits_Transfer,
              .dstAccess = lvk::AccessBits_TransferRead,
          });
          cmd.cmdCopyBuffer(buffer, staging, 0, 0, size);
          cmd.cmdBarrier({
              .srcStages = lvk::PipelineStageBits_Transfer,
              .srcAccess = lvk::AccessBits_TransferWrite,
              .dstStages = lvk::PipelineStageBits_Host,
              .dstAccess = lvk::AccessBits_HostRead,
          });
          ctx->wait(ctx->submit(cmd));
          ctx->download(staging, out, size, 0);
        };
        ctx->wait({});
        downloadBuffer(net.bufInput, data.data(), numPixels * net.numInputs);
        downloadBuffer(net.bufOutput, data.data() + numPixels * net.numInputs, numPixels * 2 * net.numOutputs);
        FILE* file = fopen((networkDump + "_" + name + ".bin").c_str(), "wb");
        if (file) {
          const uint32_t header[4] = {net.width, net.height, net.numInputs, net.numOutputs};
          fwrite(header, sizeof(header), 1, file);
          fwrite(data.data(), 1, data.size(), file);
          fclose(file);
        }
      };
      dumpGraphNet(skinGraph, "skin");
    }
    if (!dumpFile.empty() && app.cfg_.screenshotFrameNumber == frameIndex + 1) {
      if (isRealTime) {
        writeLayers(dumpFile, realtimeLayers, 10, dim);
      } else {
        writeLayers(dumpFile, referenceLayers, 2, dim);
      }
    }
    if (isDataset) {
      char prefix[256] = {};
      snprintf(prefix, sizeof(prefix), "%s/%s_%04u", datasetFolder.c_str(), model->name, datasetView);
      if (!isRealTime && datasetFrame + 1 >= (uint32_t)std::max(datasetFrames, 1)) {
        if (datasetFrames) {
          writeLayers(std::string(prefix) + "_ref.bin", referenceLayers, 2, dim);
        }
        renderer = Renderer_RealTime;
        datasetFrame++;
      } else if (isRealTime && datasetRealtimeFrame + 1 < (uint32_t)datasetRealtimeFrames) {
        std::vector<float> pixels;
        readLayer(texDiffuse, dim, pixels);
        datasetMean.resize(pixels.size());
        for (size_t j = 0; j != pixels.size(); j++) {
          datasetMean[j] = datasetRealtimeFrame ? datasetMean[j] + pixels[j] : pixels[j];
        }
        datasetRealtimeFrame++;
      } else if (isRealTime) {
        std::vector<float> pixels;
        readLayer(texDiffuse, dim, pixels);
        datasetMean.resize(pixels.size());
        for (size_t j = 0; j != pixels.size(); j++) {
          datasetMean[j] = ((datasetRealtimeFrame ? datasetMean[j] : 0.0f) + pixels[j]) / float(datasetRealtimeFrame + 1);
        }
        datasetRealtimeFrame = 0;
        FILE* meanFile = fopen((std::string(prefix) + "_mean.bin").c_str(), "wb");
        if (meanFile) {
          const uint32_t header[3] = {dim.width, dim.height, 1};
          fwrite(header, sizeof(header), 1, meanFile);
          fwrite(datasetMean.data(), sizeof(float), datasetMean.size(), meanFile);
          fclose(meanFile);
        }
        writeLayers(std::string(prefix) + "_rt.bin", realtimeLayers, 10, dim);
        FILE* frameFile = fopen((std::string(prefix) + "_frame.txt").c_str(), "w");
        if (frameFile) {
          const vec3 luminance = vec3(0.2126f, 0.7152f, 0.0722f);
          const vec3 lightView = vec3(view * vec4(lightDir, 0.0f));
          const vec3 sunView = vec3(view * vec4(vec3(frame.sunDir), 0.0f));
          fprintf(frameFile,
                  "%f %f %f %f %f %f %f %f %f\n",
                  lightView.x,
                  lightView.y,
                  lightView.z,
                  lightIntensity,
                  sunView.x,
                  sunView.y,
                  sunView.z,
                  glm::dot(environmentSun, luminance) * environmentIntensity,
                  glm::dot(environmentSH[0], luminance) * 0.282095f * environmentIntensity);
          fclose(frameFile);
        }
        LLOGL("Dataset: view %u of %d\n", datasetView + 1, datasetViews);
        datasetFrame = 0;
        if (++datasetView == (uint32_t)datasetViews) {
          app.cfg_.screenshotFrameNumber = frameIndex + 2;
        }
      } else {
        datasetFrame++;
      }
    }

    sampleIndex++;
    frameIndex++;
  });

  ctx->wait({});

  VULKAN_APP_EXIT();
}
