#ifndef RESTIR_WAVEFRONT_GLSL
#define RESTIR_WAVEFRONT_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "env.glsl"
#include "camera.glsl"
#include "sky.glsl"
#include "restir_types.glsl"
#include "lighttree.glsl"

const uint kModePathTraced = 0u;
const uint kModeAlbedo = 1u;
const uint kModeNormals = 2u;
const uint kModeEmission = 3u;
const uint kModeLightDensity = 4u;
const uint kModePreview = 5u;

const uint kMaterialGlass = 2u;
const uint kMaterialSolidGlass = 4u;
const uint kMaterialFoliage = 8u;
const uint kMaterialFrosted = 16u;

const uint kCameraPinhole = 0u;
const uint kCameraLens = 1u;

const uint kFlagDirectCovered = 1u;
const uint kFlagReconnectable = 2u;
const uint kFlagFromPrimary = 4u;
const uint kFlagInsideDielectric = 8u;
const uint kFlagSpecularPath = 16u;
const uint kFlagDeltaTransmit = 32u;
const uint kFlagNonDeltaBounce = 64u;
const uint kFlagCacheUpdate = 128u;
const uint kCacheNone = 0x3FFFFFFFu;
const uint kCacheUpdateOnly = 0x80000000u;
const uint kSplitPixel = 0x80000000u;
const uint kProbePixel = 0x40000000u;
const uint kProbeIndexMask = 0x3FFFFFFFu;
const uint kMapDirections = 8u;
const uint kMapBins = kMapDirections * kMapDirections;

uint pixelOf(uint pixel) {
  return pixel & ~kSplitPixel;
}

bool isProbe(uint pixel) {
  return (pixel & kProbePixel) != 0u;
}
const float kReconnectionMinDistance = 0.05;

struct PathState {
  vec4 F;
  vec4 SF;
  vec3 rcDir;
  uint rcTri;
  vec2 rcBary;
  uint pad0;
  uint pad1;
};

struct RayItem {
  vec3 origin;
  uint pixel;
  vec3 dir;
  uint depth;
  vec4 beta;
  float pdf;
  float dist;
  uint flags;
  float pathLength;
  PathState path;
  vec4 cacheWeight;
  uint cacheCell;
};

struct HitItem {
  vec3 dir;
  uint pixel;
  vec2 bary;
  uint triangle;
  float t;
  vec4 beta;
  uint depth;
  float pdf;
  float dist;
  uint flags;
  PathState path;
  float pathLength;
  vec4 cacheWeight;
  uint cacheCell;
};

struct MissItem {
  vec3 dir;
  uint pixel;
  vec4 beta;
  uint depth;
  float pdf;
  uint flags;
  uint pad1;
  PathState path;
  vec3 origin;
  uint pad2;
  vec4 cacheWeight;
  uint cacheCell;
};

struct HitRecord {
  vec2 bary;
  uint triangle;
  float t;
  uint ray;
};

struct Portal {
  vec3 p0;
  float area;
  vec3 e1;
  float cdf;
  vec3 e2;
  float pad;
};

layout(scalar, buffer_reference) readonly buffer PortalBuffer { Portal p[]; };

struct PortalGroup {
  vec3 normal;
  float offset;
  vec3 lo;
  uint first;
  vec3 hi;
  uint count;
  float halfThickness;
  vec3 pad;
};

layout(scalar, buffer_reference) readonly buffer PortalGroupBuffer { PortalGroup g[]; };

struct PortalMapGroup {
  vec3 origin;
  uint gridBase;
  vec3 u;
  uint nu;
  vec3 v;
  uint nv;
  vec3 outward;
  float texel;
};

layout(scalar, buffer_reference) readonly buffer PortalMapGroupBuffer { PortalMapGroup g[]; };

struct PortalTexel {
  vec3 corner;
  uint group;
};

layout(scalar, buffer_reference) readonly buffer PortalTexelBuffer { PortalTexel t[]; };

struct ShadowItem {
  vec3 origin;
  uint pixel;
  vec3 dir;
  float tMax;
  vec3 radiance;
  float target;
  vec4 suffix;
  vec3 rcDir;
  uint rcTri;
  vec2 rcBary;
  uint isPathEvent;
  uint uLambdaBits;
  vec3 cacheRadiance;
  uint cacheCell;
};

struct QueueCounters {
  uint rays[2];
  uint hits;
  uint misses;
  uint shadows;
  uint traceArgs[3];
  uint hitArgs[3];
  uint missArgs[3];
  uint shadowArgs[3];
  uint pad[3];
};

layout(scalar, buffer_reference) buffer RayQueue { RayItem r[]; };
layout(scalar, buffer_reference) buffer HitQueue { HitRecord h[]; };
layout(scalar, buffer_reference) buffer MissQueue { uint m[]; };
layout(scalar, buffer_reference) buffer ShadowQueue { ShadowItem s[]; };
layout(scalar, buffer_reference) buffer Counters { QueueCounters c; };
layout(scalar, buffer_reference) buffer Vec4Buffer { vec4 v[]; };

#include "denoise_types.glsl"

struct FrameConstants {
  Vertices vertices;
  Indices indices;
  Materials materials;
  MaterialParamsBuffer params;
  FloatBuffer cdf;
  LightStatsBuffer stats;
  RayQueue rays0;
  RayQueue rays1;
  HitQueue hits;
  MissQueue misses;
  ShadowQueue shadows;
  Counters counters;
  Vec4Buffer radiance;
  Vec4Buffer accum;
  FloatBuffer cie;
  FloatBuffer rgbToSpectrum;
  EnvPyramid envPyramid;
  EnvPyramid envPyramidFull;
  CameraStateBuffer cameraState;
  FloatBuffer envInfo;
  SkyStateBuffer skyState;
  RestirConstantsBuffer restir;
  LightNodes lightNodes;
  UintBuffer lightLeafOf;
  DenoiseConstantsBuffer denoise;
  vec4 camPos;
  vec4 camForward;
  vec4 camRight;
  vec4 camUp;
  uvec2 size;
  uvec2 envBase;
  uint outImage;
  uint tlas;
  uint envTexture;
  uint mode;
  float envScale;
  float emissionScale;
  float sceneScale;
  uint linearSampler;
  uint sampleIndex;
  uint numTriangles;
  uint maxDepth;
  uint accumulated;
  float d65Norm;
  uint cameraModel;
  float imagingRatio;
  float pinholeWeight;
  float filmDiagonal;
  uint autofocus;
  uint autoExposure;
  float exposureCompensation;
  float shutter;
  float deltaSeconds;
  uint skyModel;
  uint meterMode;
  uint frameSeed;
  uint noJitter;
  uint lightLeaves;
  uint lightCount;
  uint lensRetries;
  uint upscale;
  uint depthImage;
  uint motionImage;
  vec2 jitter;
  float upscaleNear;
  float upscaleFar;
  uint frameJitter;
  float coneScale;
  vec4 portalLo;
  vec4 portalHi;
  uint portalCount;
  uint portalGroupCount;
  PortalBuffer portals;
  PortalGroupBuffer portalGroups;
  uint diffuseAlbedoImage;
  uint specularAlbedoImage;
  uint normalRoughnessImage;
  uint denoiseGuides;
  uint cacheEnabled;
  uint cacheFrame;
  uint cacheCapacity;
  uint fireflyLimit;
  UintBuffer cacheKeys;
  UintBuffer cacheFrames;
  uint64_t cacheAccum;
  Vec4Buffer cacheResolved;
  uint rayCapacity;
  uint pixelFilter;
  Vec4Buffer splitRadiance;
  uint mapEnabled;
  uint mapTexelCount;
  uint mapProbeCount;
  uint mapProbeBase;
  PortalMapGroupBuffer mapGroups;
  UintBuffer mapGrid;
  PortalTexelBuffer mapTexels;
  Vec4Buffer map;
  FloatBuffer mapCdf;
  Vec4Buffer mapProbes;
};

layout(scalar, buffer_reference) buffer FrameBuffer { FrameConstants f; };

layout(push_constant) uniform Push {
  FrameBuffer frame;
  uint wave;
  uint stage;
  uint pathPass;
  uint pathPasses;
} pc;

uint pathSampleIndex() {
  return pc.frame.f.sampleIndex * max(pc.pathPasses, 1u) + pc.pathPass;
}

RayQueue currentRays() {
  return (pc.wave & 1u) == 0u ? pc.frame.f.rays0 : pc.frame.f.rays1;
}

HitItem loadHit(uint index) {
  HitRecord h = pc.frame.f.hits.h[index];
  RayItem ray = currentRays().r[h.ray];
  return HitItem(ray.dir, ray.pixel, h.bary, h.triangle, h.t, ray.beta, ray.depth, ray.pdf, ray.dist, ray.flags, ray.path, ray.pathLength, ray.cacheWeight, ray.cacheCell);
}

MissItem loadMiss(uint index) {
  RayItem ray = currentRays().r[pc.frame.f.misses.m[index]];
  return MissItem(ray.dir, ray.pixel, ray.beta, ray.depth, ray.pdf, ray.flags, 0u, ray.path, ray.origin - ray.dir * ray.dist, 0u, ray.cacheWeight, ray.cacheCell);
}

RayQueue nextRays() {
  return (pc.wave & 1u) == 0u ? pc.frame.f.rays1 : pc.frame.f.rays0;
}

struct TriangleData {
  Vertex v0;
  Vertex v1;
  Vertex v2;
  uint material;
};

TriangleData fetchTriangle(uint tri) {
  TriangleData d;
  d.v0 = pc.frame.f.vertices.v[pc.frame.f.indices.i[3u * tri]];
  d.v1 = pc.frame.f.vertices.v[pc.frame.f.indices.i[3u * tri + 1u]];
  d.v2 = pc.frame.f.vertices.v[pc.frame.f.indices.i[3u * tri + 2u]];
  d.material = uint(d.v0.mtlIndex);
  return d;
}

vec2 interpolateUv(TriangleData d, vec3 b) {
  return unpackHalf2x16(d.v0.uv) * b.x + unpackHalf2x16(d.v1.uv) * b.y + unpackHalf2x16(d.v2.uv) * b.z;
}

float materialAlpha(Material m, vec2 uv) {
  uint s = pc.frame.f.linearSampler;
  if (m.texAlpha != 0u) {
    return textureBindless2DLod(m.texAlpha, s, uv, 0.0).r;
  }
  if (m.texDiffuse != 0u) {
    return textureBindless2DLod(m.texDiffuse, s, uv, 0.0).a;
  }
  return 1.0;
}

vec3 environmentRadiance(vec3 dir) {
  float mapIlluminance = pc.frame.f.envInfo.f[0];
  float scale = pc.frame.f.skyModel != 0u ? 1.0 : (mapIlluminance > 0.0 ? pc.frame.f.envScale / mapIlluminance : 0.0);
  return textureBindless2DLod(pc.frame.f.envTexture, pc.frame.f.linearSampler, envUv(dir), 0.0).rgb * scale;
}

uvec2 pixelCoord(uint pixel) {
  return uvec2(pixel % pc.frame.f.size.x, pixel / pc.frame.f.size.x);
}

void measureFocus(uint pixel, float distance) {
  uvec2 center = pc.frame.f.size / 2u;
  if (pc.frame.f.autofocus != 0u && pixel == center.y * pc.frame.f.size.x + center.x) {
    pc.frame.f.cameraState.s.focusMeasured = distance;
  }
}

void addProbeRadiance(uint pixel, vec3 rgb) {
  uint i = pixel & kProbeIndexMask;
  vec4 v = pc.frame.f.mapProbes.v[i];
  pc.frame.f.mapProbes.v[i] = vec4(v.rgb + rgb, v.w);
}

void addRadianceSpecular(uint pixel, vec3 rgb) {
  if (any(isnan(rgb)) || any(isinf(rgb))) {
    return;
  }
  if (isProbe(pixel)) {
    addProbeRadiance(pixel, rgb);
  } else if ((pixel & kSplitPixel) != 0u) {
    pc.frame.f.splitRadiance.v[pixelOf(pixel)] += vec4(rgb, 0.0);
  } else if (pc.frame.f.denoise.c.enabled != 0u) {
    pc.frame.f.denoise.c.specular.v[pixel] += vec4(rgb, 0.0);
  } else {
    pc.frame.f.radiance.v[pixel] += vec4(rgb, 0.0);
  }
}

void addRadiance(uint pixel, vec3 rgb) {
  if (any(isnan(rgb)) || any(isinf(rgb))) {
    return;
  }
  if (isProbe(pixel)) {
    addProbeRadiance(pixel, rgb);
    return;
  }
  if ((pixel & kSplitPixel) != 0u) {
    pc.frame.f.splitRadiance.v[pixelOf(pixel)] += vec4(rgb, 0.0);
    return;
  }
  pc.frame.f.radiance.v[pixel] += vec4(rgb, 0.0);
}

uint pathHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

void ptRecord(uint pixel, uint event, float w, float target, vec4 suffix, vec3 rcDir, uint rcTri, vec2 rcBary, float uLambda) {
  if (!(w > 0.0) || !(target > 0.0) || isinf(w) || isinf(target) || any(isnan(suffix))) {
    return;
  }
  PathRisBuffer ris = pc.frame.f.restir.c.ptRis;
  PathRis r = ris.r[pixel];
  r.wSum += w;
  uint h = pathHash(pixel ^ pathHash((pc.frame.f.frameSeed * max(pc.pathPasses, 1u) + pc.pathPass) * 7919u + event * 104729u));
  if (float(h >> 8u) * (1.0 / 16777216.0) * r.wSum < w) {
    r.s = PathSample(suffix, rcDir, rcTri, rcBary, uLambda, 1u);
    r.target = target;
  }
  ris.r[pixel] = r;
}

#include "radiance_cache.glsl"

#endif
