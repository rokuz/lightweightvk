/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "LampShadows.h"

namespace dawn {

struct LightingPushConstants {
  SceneRefs scene;
  uint32_t texDiffuse = 0;
  uint32_t texNormal = 0;
  uint32_t texEmission = 0;
  uint32_t texSpecular = 0;
  uint32_t texDepth = 0;
  uint32_t texOut = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t texClouds = 0;
  uint32_t texVisibility = 0;
  uint32_t texReflection = 0;
  uint32_t texLookup = 0;
};
static_assert(offsetof(LightingPushConstants, texDiffuse) == 64 && sizeof(LightingPushConstants) == 112);

struct LightingReferencePushConstants {
  LightingPushConstants lighting;
  uint32_t texIndirect = 0;
  uint32_t texIndirectR = 0;
  uint32_t texIndirectOut = 0;
  uint32_t texIndirectROut = 0;
};
static_assert(sizeof(LightingReferencePushConstants) == 128);

const char* kCodeLightingPush = R"(
DISPATCH_GROUP_SIZE

layout(push_constant) uniform PushConstants {
  SCENE_REFS
  uint texDiffuse;
  uint texNormal;
  uint texEmission;
  uint texSpecular;
  uint texDepth;
  uint texOut;
  uint width;
  uint height;
  uint texClouds;
  uint texVisibility;
  uint texReflection;
  uint texLookup;
#ifdef GI_REFERENCE
  uint texIndirect;
  uint texIndirectR;
  uint texIndirectOut;
  uint texIndirectROut;
#endif
} pc;
)";

const char* kCodeReflectionCommon = R"(
const float kCoatRoughness = 0.05;
const float kMirrorRoughness = 0.04;
const float kGlossyFadeStart = 0.45;
const float kMaxTracedRoughness = 0.65;
const float kMaxHitDistance = 1000.0;
const float kMinNormalDotView = 0.02;

vec3 faceNormal(vec3 n, vec3 v) {
  float nDotV = dot(n, v);
  return nDotV < kMinNormalDotView ? normalize(n + v * (kMinNormalDotView - nDotV)) : n;
}
const float kCheckerRoughness = 0.2;
const float kSkippedSample = -2.0;

float tracedRoughness(float roughness, float coat) {
  return coat > 1.0 ? coat - 1.0 : coat > 0.0 ? kCoatRoughness : roughness;
}

float tracedWeight(float roughness) {
  return 1.0 - smoothstep(kGlossyFadeStart, kMaxTracedRoughness, roughness);
}
)";

const char* kCodeLightingCommon = R"(
const vec3 kSkinWrap = vec3(0.55, 0.22, 0.12);
const vec3 kTransmissionTint = vec3(1.0, 0.45, 0.3);
const float kPaintCoat = 0.6;
const float kTransmissionOffset = 0.02;

float lambdaSheenNumericHelper(float x, float alphaG) {
  float oneMinusAlphaSq = (1.0 - alphaG) * (1.0 - alphaG);
  float a = mix(21.5473, 25.3245, oneMinusAlphaSq);
  float b = mix(3.82987, 3.32435, oneMinusAlphaSq);
  float c = mix(0.19823, 0.16801, oneMinusAlphaSq);
  float d = mix(-1.97760, -1.27393, oneMinusAlphaSq);
  float e = mix(-4.32054, -4.85967, oneMinusAlphaSq);
  return a / (1.0 + b * pow(x, c)) + d * x + e;
}

float lambdaSheen(float cosTheta, float alphaG) {
  return abs(cosTheta) < 0.5 ? exp(lambdaSheenNumericHelper(cosTheta, alphaG))
                             : exp(2.0 * lambdaSheenNumericHelper(0.5, alphaG) - lambdaSheenNumericHelper(1.0 - cosTheta, alphaG));
}

float V_Sheen(float nDotL, float nDotV, float sheenRoughness) {
  float alphaG = sheenRoughness * sheenRoughness;
  return clamp(1.0 / ((1.0 + lambdaSheen(nDotV, alphaG) + lambdaSheen(nDotL, alphaG)) * (4.0 * nDotV * nDotL)), 0.0, 1.0);
}

float D_Charlie(float sheenRoughness, float nDotH) {
  float invR = 1.0 / (sheenRoughness * sheenRoughness);
  return (2.0 + invR) * pow(max(1.0 - nDotH * nDotH, 0.0), invR * 0.5) / (2.0 * kPi);
}

float sheenAlbedo(float cosTheta, float sheenRoughness) {
  float r = clamp(sheenRoughness, 0.07, 1.0);
  float a = cosTheta * (r < 0.25 ? -339.2 * r * r + 161.4 * r - 25.9 : -8.48 * r * r + 14.3 * r - 9.95);
  float b = r < 0.25 ? 44.0 * r * r - 23.7 * r + 3.26 : 1.97 * r * r - 3.27 * r + 0.72;
  float dg = exp(a + b) + (r < 0.25 ? 0.0 : 0.1 * (r - 0.25));
  return clamp(dg / kPi, 0.0, 1.0);
}

vec3 skinWrap(float nDotL) {
  return max((vec3(nDotL) + kSkinWrap) / (1.0 + kSkinWrap), vec3(0.0));
}
const float kMaxHDR = 60000.0;
const float kAORadius = 1.5;
const uint kAORays = 2u;
const float kAOStrength = 1.0;
const float kSampleTrim = 0.9;
const float kSunRayOffset = 0.03;

float D_GGX(float nDotH, float a) {
  float a2 = a * a;
  float d = nDotH * nDotH * (a2 - 1.0) + 1.0;
  return a2 / (kPi * d * d);
}

float V_SmithGGX(float nDotL, float nDotV, float a) {
  float a2 = a * a;
  float gl = nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2);
  float gv = nDotL * sqrt(nDotV * nDotV * (1.0 - a2) + a2);
  return 0.5 / max(gl + gv, 1e-5);
}

vec3 F_Schlick(vec3 f0, float vDotH) {
  return f0 + (1.0 - f0) * pow(1.0 - vDotH, 5.0);
}

vec2 envBrdfScaleBias(float roughness, float nDotV) {
  vec4 r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * nDotV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a004 + r.zw;
}

vec3 envBrdf(vec3 f0, float roughness, float nDotV) {
  vec2 ab = envBrdfScaleBias(roughness, nDotV);
  vec3 single = f0 * ab.x + ab.y;
  float energy = ab.x + ab.y;
  vec3 average = f0 + (1.0 - f0) / 21.0;
  vec3 multiple = single * average / (1.0 - (1.0 - energy) * average);
  return single + multiple * (1.0 - energy);
}

vec3 specularCompensation(vec3 f0, float roughness, float nDotV) {
  vec2 ab = envBrdfScaleBias(roughness, nDotV);
  return 1.0 + f0 * (1.0 / max(ab.x + ab.y, 1e-3) - 1.0);
}

float specularOcclusion(float nDotV, float ao, float roughness) {
  return clamp(pow(nDotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

const float kRoughDiffuse = 1.0;
const float kFonA = 0.5 - 2.0 / (3.0 * kPi);
const float kFonB = 2.0 / 3.0 - 28.0 / (15.0 * kPi);

float albedoFON(float mu, float r) {
  float m = 1.0 - mu;
  float g = m * (0.0571085289 + m * (0.491881867 + m * (-0.332181442 + m * 0.0714429953)));
  return (1.0 + r * g) / (1.0 + kFonA * r);
}

vec3 multipleScatteringEON(vec3 rho, float r) {
  float average = (1.0 + kFonB * r) / (1.0 + kFonA * r);
  return rho * rho * average / (vec3(1.0) - rho * (1.0 - average));
}

vec3 brdfEON(vec3 rho, float r, vec3 n, vec3 l, vec3 v) {
  float muI = clamp(dot(n, l), 1e-4, 1.0);
  float muO = clamp(dot(n, v), 1e-4, 1.0);
  float s = dot(l, v) - muI * muO;
  float sOverT = s > 0.0 ? s / max(muI, muO) : s;
  vec3 single = rho / kPi * (1.0 + r * sOverT) / (1.0 + kFonA * r);
  float average = (1.0 + kFonB * r) / (1.0 + kFonA * r);
  vec3 multiple = multipleScatteringEON(rho, r) / kPi * max(1.0 - albedoFON(muO, r), 1e-7) * max(1.0 - albedoFON(muI, r), 1e-7) /
                  max(1.0 - average, 1e-7);
  return single + multiple;
}

vec3 albedoEON(vec3 rho, float r, float mu) {
  float e = albedoFON(mu, r);
  return rho * e + multipleScatteringEON(rho, r) * (1.0 - e);
}

vec3 cosineDirection(vec3 n, vec2 u) {
  vec3 t = normalize(abs(n.y) < 0.999 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(n, t);
  float r = sqrt(u.x);
  float phi = 2.0 * kPi * u.y;
  return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u.x)));
}

struct Surface {
  vec3 world;
  vec3 view;
  vec3 v;
  vec3 n;
  vec3 origin;
  vec3 diffuse;
  vec3 f0;
  vec3 emission;
  vec4 layers;
  float bakedOcclusion;
  float roughness;
  float a;
  float nDotV;
  float wetness;
  bool isSkin;
  bool isRough;
};

bool readSurface(uvec2 px, out Surface s) {
  float depth = texelFetch(kTextures2D[pc.texDepth], ivec2(px), 0).r;
  if (depth >= 1.0) {
    return false;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec4 h = pc.frame.viewProjInverse * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  s.world = h.xyz / h.w;
  s.view = normalize(s.world - pc.frame.camera.xyz);
  vec4 diffuseOcclusion = texelFetch(kTextures2D[pc.texDiffuse], ivec2(px), 0);
  vec4 nr = texelFetch(kTextures2D[pc.texNormal], ivec2(px), 0);
  vec4 emissionWet = texelFetch(kTextures2D[pc.texEmission], ivec2(px), 0);
  vec4 specularSkin = texelFetch(kTextures2D[pc.texSpecular], ivec2(px), 0);
  bool isLayered = isShading(specularSkin.a, kShadingLayered);
  s.diffuse = diffuseOcclusion.rgb;
  s.bakedOcclusion = diffuseOcclusion.a;
  s.f0 = specularSkin.rgb;
  s.isSkin = isShading(specularSkin.a, kShadingSkin);
  s.isRough = isShading(specularSkin.a, kShadingRough);
  s.layers = isLayered ? emissionWet : vec4(0.0);
  s.emission = isLayered ? vec3(0.0) : emissionWet.rgb;
  s.wetness = isLayered ? 0.0 : emissionWet.a;
  s.v = -s.view;
  s.n = faceNormal(normalize(nr.xyz), s.v);
  s.roughness = nr.w;
  s.a = s.roughness * s.roughness;
  s.nDotV = clamp(dot(s.n, s.v), 1e-4, 1.0);
  s.origin = s.world + s.n * 0.01;
  return true;
}

struct LampSample {
  uint index;
  vec3 dir;
  vec3 specularDir;
  vec3 irradiance;
  float spread;
  float range;
};

float lampWeight(Lamp lamp, Surface s) {
  vec3 toLamp = lamp.position - s.world;
  float d2 = max(dot(toLamp, toLamp), lamp.radius * lamp.radius);
  if (d2 > lamp.range * lamp.range) {
    return 0.0;
  }
  float cosine = max(dot(s.n, toLamp) * inversesqrt(d2), 0.0) * 0.8 + 0.2;
  return luminance(lamp.radiance) * lamp.radius * lamp.radius / d2 * cosine;
}

bool pickLamp(uvec2 px, Surface s, int forced, out LampSample outSample) {
  float total = 0.0;
  float chosenWeight = 0.0;
  uint chosen = 0u;
  vec2 pick = pixelHash2(px, pc.frame.frameIndex * 7u + 3u);
  for (uint i = pc.frame.numShadowLamps; i < pc.numLamps; i++) {
    float w = lampWeight(pc.lamps.l[i], s);
    if (w <= 0.0) {
      continue;
    }
    total += w;
    if (pick.x * total < w) {
      chosen = i;
      chosenWeight = w;
      pick.x = pick.x * total / w;
    } else {
      pick.x = (pick.x * total - w) / (total - w);
    }
  }
  if (forced >= 0) {
    chosen = uint(forced);
    chosenWeight = lampWeight(pc.lamps.l[chosen], s);
  }
  outSample.index = chosen;
  if (total <= 0.0 || chosenWeight <= 0.0) {
    return false;
  }
  Lamp lamp = pc.lamps.l[chosen];
  vec3 toLamp = lamp.position - s.world;
  float d = max(length(toLamp), lamp.radius * 1.01);
  vec3 center = toLamp / d;
  float sinAlpha = min(lamp.radius / d, 1.0);
  float cosAlpha = sqrt(1.0 - sinAlpha * sinAlpha);
  vec2 u = pixelHash2(px, pc.frame.frameIndex * 7u + 5u);
  float cosT = mix(1.0, cosAlpha, u.x);
  float sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
  vec3 tt = normalize(abs(center.y) < 0.999 ? cross(center, vec3(0.0, 1.0, 0.0)) : cross(center, vec3(1.0, 0.0, 0.0)));
  outSample.dir = normalize(center * cosT + (tt * cos(2.0 * kPi * u.y) + cross(center, tt) * sin(2.0 * kPi * u.y)) * sinT);
  vec3 r = reflect(s.view, s.n);
  vec3 centerToRay = dot(toLamp, r) * r - toLamp;
  vec3 closest = toLamp + centerToRay * clamp(lamp.radius / max(length(centerToRay), 1e-6), 0.0, 1.0);
  outSample.specularDir = normalize(closest);
  outSample.spread = sinAlpha * 0.5;
  outSample.irradiance = lamp.radiance * kPi * sinAlpha * sinAlpha * (total / chosenWeight);
  outSample.range = max(d - lamp.radius * 1.5, 0.0);
  return true;
}

bool getShadowLamp(Lamp lamp, Surface s, out LampSample outSample) {
  vec3 toLamp = lamp.position - s.world;
  float d2 = dot(toLamp, toLamp);
  if (d2 > lamp.range * lamp.range) {
    return false;
  }
  float d = max(sqrt(d2), lamp.radius * 1.01);
  float sinAlpha = min(lamp.radius / d, 1.0);
  vec3 r = reflect(s.view, s.n);
  vec3 centerToRay = dot(toLamp, r) * r - toLamp;
  vec3 closest = toLamp + centerToRay * clamp(lamp.radius / max(length(centerToRay), 1e-6), 0.0, 1.0);
  outSample.index = 0u;
  outSample.dir = normalize(toLamp);
  outSample.specularDir = normalize(closest);
  outSample.spread = sinAlpha * 0.5;
  outSample.irradiance = lamp.radiance * kPi * sinAlpha * sinAlpha;
  outSample.range = max(d - lamp.radius * 1.5, 0.0);
  return true;
}

bool pickHeroShadow(uvec2 px, Surface s, out vec3 outDir, out float outRange) {
  float total = 0.0;
  uint chosen = 0u;
  vec2 pick = pixelHash2(px, pc.frame.frameIndex * 7u + 11u);
  for (uint i = 0u; i != pc.frame.numShadowLamps; i++) {
    Lamp lamp = pc.lamps.l[i];
    float w = lampWeight(lamp, s);
    if (w <= 0.0) {
      continue;
    }
    w *= lampShadowNearest(pc.frame, i, lamp, s.world, s.n);
    if (w <= 0.0) {
      continue;
    }
    total += w;
    if (pick.x * total < w) {
      chosen = i;
      pick.x = pick.x * total / w;
    } else {
      pick.x = (pick.x * total - w) / (total - w);
    }
  }
  if (total <= 0.0) {
    return false;
  }
  Lamp lamp = pc.lamps.l[chosen];
  vec3 toLamp = lamp.position - s.world;
  float d = max(length(toLamp), lamp.radius * 1.01);
  vec3 center = toLamp / d;
  float sinAlpha = min(lamp.radius / d, 1.0);
  float cosAlpha = sqrt(1.0 - sinAlpha * sinAlpha);
  vec2 u = pixelHash2(px, pc.frame.frameIndex * 7u + 13u);
  float cosT = mix(1.0, cosAlpha, u.x);
  float sinT = sqrt(max(1.0 - cosT * cosT, 0.0));
  vec3 tt = normalize(abs(center.y) < 0.999 ? cross(center, vec3(0.0, 1.0, 0.0)) : cross(center, vec3(1.0, 0.0, 0.0)));
  outDir = normalize(center * cosT + (tt * cos(2.0 * kPi * u.y) + cross(center, tt) * sin(2.0 * kPi * u.y)) * sinT);
  outRange = max(d - lamp.radius * 1.5, 0.0);
  return true;
}

float coatAmount(Surface s) {
  return s.layers.a > 1.0 ? kPaintCoat : s.layers.a;
}

float coatRoughness(Surface s) {
  return s.layers.a > 1.0 ? s.layers.a - 1.0 : kCoatRoughness;
}

vec3 lightWrap(Surface s, vec3 l) {
  float nDotL = dot(s.n, l);
  return s.isSkin ? skinWrap(nDotL) : vec3(max(nDotL, 0.0));
}

bool isTransmitted(Surface s, vec3 l) {
  return s.layers.b > 0.0 && dot(s.n, l) < 0.0;
}

bool getLightRay(Surface s, vec3 l, vec3 frontOrigin, out vec3 rayOrigin) {
  if (lightWrap(s, l).r > 0.0) {
    rayOrigin = frontOrigin;
    return true;
  }
  rayOrigin = s.world - s.n * kTransmissionOffset;
  return isTransmitted(s, l);
}

float sphereNormalization(float a, float spread) {
  float widened = min(a + spread, 1.0);
  return a * a / (widened * widened);
}

float microShadow(float nDotL, float ao) {
  return clamp(abs(nDotL) + 2.0 * ao * ao - 1.0, 0.0, 1.0);
}

vec3 lightResponse(Surface s, vec3 l, vec3 ls, float spread, float specularWeight, float visibility) {
  float nDotL = dot(s.n, l);
  float nDotLs = dot(s.n, ls);
  vec3 wrap = lightWrap(s, l);
  vec3 result = vec3(0.0);
  if (wrap.r > 0.0 && visibility > 0.0) {
    float a = max(s.a, 1e-4);
    vec3 hv = normalize(ls + s.v);
    float nDotH = clamp(dot(s.n, hv), 0.0, 1.0);
    vec3 F = F_Schlick(s.f0, clamp(dot(s.v, hv), 0.0, 1.0));
    vec3 specular = nDotLs > 0.0 ? F * D_GGX(nDotH, a) * V_SmithGGX(nDotLs, s.nDotV, a) * nDotLs * sphereNormalization(a, spread) *
                                       specularCompensation(s.f0, s.roughness, s.nDotV) * specularWeight
                                 : vec3(0.0);
    vec3 diffuse = s.isRough ? brdfEON(s.diffuse, kRoughDiffuse, s.n, l, s.v) * max(nDotL, 0.0) : s.diffuse / kPi * wrap * (1.0 - s.layers.b);
    vec3 lit = diffuse * (1.0 - F) * microShadow(nDotL, s.bakedOcclusion) + specular;
    if (s.layers.r > 0.0 && nDotL > 0.0) {
      float sheenRoughness = clamp(s.layers.g, 0.07, 1.0);
      float sheen = s.layers.r * nDotL * D_Charlie(sheenRoughness, nDotH) * V_Sheen(nDotL, s.nDotV, sheenRoughness);
      lit = vec3(sheen) + lit * min(1.0 - s.layers.r * sheenAlbedo(s.nDotV, sheenRoughness), 1.0 - s.layers.r * sheenAlbedo(nDotL, sheenRoughness));
    }
    if (s.layers.a > 0.0 && nDotLs > 0.0) {
      float coatAlpha = coatRoughness(s) * coatRoughness(s);
      float coatFresnel = 0.04 + 0.96 * pow(1.0 - s.nDotV, 5.0);
      vec3 coatSpecular =
          vec3(nDotLs * D_GGX(nDotH, coatAlpha) * V_SmithGGX(nDotLs, s.nDotV, coatAlpha) * sphereNormalization(coatAlpha, spread));
      lit = mix(lit, coatSpecular, coatAmount(s) * coatFresnel);
    }
    result += lit;
  }
  if (isTransmitted(s, l) && visibility > 0.0) {
    result += s.diffuse * kTransmissionTint * s.layers.b * (-nDotL) / kPi;
  }
  return result;
}

vec3 reflectionDir(Surface s) {
  return normalize(mix(reflect(s.view, s.n), s.n, s.a * s.a));
}

float reflectionRoughness(Surface s) {
  return tracedRoughness(s.roughness, s.layers.a);
}

bool hasTracedReflection(Surface s) {
  return reflectionRoughness(s) < kMaxTracedRoughness;
}

vec3 sampleReflection(Surface s, float roughness, vec2 u) {
  float a = roughness * roughness;
  vec3 dominant = normalize(mix(reflect(s.view, s.n), s.n, a * a));
  if (roughness < kMirrorRoughness) {
    return dominant;
  }
  vec3 t = normalize(abs(s.n.y) < 0.999 ? cross(s.n, vec3(0.0, 1.0, 0.0)) : cross(s.n, vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(s.n, t);
  vec3 wi = normalize(vec3(dot(s.v, t) * a, dot(s.v, b) * a, s.nDotV));
  float phi = 2.0 * kPi * u.x;
  float z = (1.0 - u.y * kSampleTrim) * (1.0 + wi.z) - wi.z;
  float sinTheta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
  vec3 h = vec3(sinTheta * cos(phi), sinTheta * sin(phi), z) + wi;
  h = normalize(vec3(h.xy * a, max(h.z, 1e-6)));
  vec3 l = reflect(s.view, t * h.x + b * h.y + s.n * h.z);
  return dot(l, s.n) > 1e-3 ? l : dominant;
}
)";

const char* kCodeLightingRaysBody = R"(
void main() {
  uvec2 px = DISPATCH_ID.xy;
  Surface s;
  if (px.x >= pc.width || px.y >= pc.height || !readSurface(px, s)) {
    return;
  }
  vec3 l = pc.frame.sunDirection.xyz;
  vec3 rayOrigin;
  float sun = pc.frame.sunIlluminance.g > 0.0 && getLightRay(s, l, s.origin + l * kSunRayOffset, rayOrigin) ? traceVisibility(rayOrigin, l, 1000.0) : 0.0;
  LampSample lamp;
  bool hasLamp = pickLamp(px, s, -1, lamp);
  float lampVisible = hasLamp && getLightRay(s, lamp.dir, s.origin, rayOrigin) ? traceVisibility(rayOrigin, lamp.dir, lamp.range) : 0.0;
  vec3 heroDir;
  float heroRange;
  float heroVisible = pickHeroShadow(px, s, heroDir, heroRange) && getLightRay(s, heroDir, s.origin, rayOrigin)
                          ? traceVisibilityMasked(rayOrigin, heroDir, heroRange, kHeroMask)
                          : 1.0;
  float visible = 0.0;
  for (uint i = 0u; i != kAORays; i++) {
    vec2 u = pixelHash2(px, pc.frame.frameIndex * kAORays + i);
    visible += traceVisibility(s.origin, cosineDirection(s.n, u), kAORadius);
  }
  float lookupRange = kLookupOffset * levelSpacing(0u) * 2.0;
  uint lookupTriangle;
  vec2 lookupBc;
  float lookupHit;
  bool isLookupBlocked = traceOpaque(s.origin, s.n, lookupRange, gl_RayFlagsNoneEXT, lookupTriangle, lookupBc, lookupHit);
  float lookupFree = isLookupBlocked ? lookupHit : lookupRange;
  imageStore(kTextures2DInOut[pc.texLookup], ivec2(px), vec4(lookupFree * 0.5, heroVisible, 0.0, 0.0));
  imageStore(kTextures2DInOut[pc.texVisibility], ivec2(px), vec4(sun, lampVisible, visible / float(kAORays), hasLamp ? float(lamp.index) : -1.0));
}
)";

const char* kCodeLightingReferenceBody = R"(
const uint kReferenceBounces = 4u;
const float kReferenceFrames = 65536.0;

vec3 tracePath(vec3 origin, vec3 dir, inout uint seed) {
  vec3 throughput = vec3(1.0);
  vec3 radiance = vec3(0.0);
  vec3 l = pc.frame.sunDirection.xyz;
  for (uint bounce = 0u; bounce != kReferenceBounces; bounce++) {
    vec3 hitPos;
    vec3 hitNormal;
    vec3 hitAlbedo;
    bool hitBack;
    if (!traceClosest(origin, dir, hitPos, hitNormal, hitAlbedo, hitBack)) {
      return radiance + throughput * skyRadiance(pc.frame, dir);
    }
    if (hitBack) {
      return radiance;
    }
    vec3 direct = lampIrradiance(hitPos, hitNormal, seed);
    float cosSun = dot(hitNormal, l);
    if (cosSun > 0.0 && pc.frame.sunIlluminance.g > 0.0) {
      direct += pc.frame.sunIlluminance.rgb * cosSun * traceVisibility(hitPos + hitNormal * kRayOffset, l, 10000.0);
    }
    throughput *= hitAlbedo;
    radiance += throughput * direct * kInvPi;
    origin = hitPos + hitNormal * kRayOffset;
    dir = cosineDirection(hitNormal, vec2(rnd(seed), rnd(seed)));
  }
  return radiance;
}

void main() {
  uvec2 px = DISPATCH_ID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  Surface s;
  if (!readSurface(px, s)) {
    imageStore(kTextures2DInOut[pc.texIndirectOut], ivec2(px), vec4(0.0));
    imageStore(kTextures2DInOut[pc.texIndirectROut], ivec2(px), vec4(0.0));
    return;
  }
  uint seed = tea(px.y * pc.width + px.x, pc.frame.frameIndex);
  vec3 e = kPi * tracePath(s.origin, cosineDirection(s.n, vec2(rnd(seed), rnd(seed))), seed);
  vec3 er = kPi * tracePath(s.origin, cosineDirection(reflectionDir(s), vec2(rnd(seed), rnd(seed))), seed);
  float dist = distance(s.world, pc.frame.camera.xyz);
  vec4 old = texelFetch(kTextures2D[pc.texIndirect], ivec2(px), 0);
  vec4 oldR = texelFetch(kTextures2D[pc.texIndirectR], ivec2(px), 0);
  bool isSame = abs(oldR.a - dist) < 0.02 * dist;
  float count = isSame ? min(old.a + 1.0, kReferenceFrames) : 1.0;
  imageStore(kTextures2DInOut[pc.texIndirectOut], ivec2(px), vec4(mix(old.rgb, e, 1.0 / count), count));
  imageStore(kTextures2DInOut[pc.texIndirectROut], ivec2(px), vec4(mix(oldR.rgb, er, 1.0 / count), dist));
}
)";

const char* kCodeLightingReflectionBody = R"(
void main() {
  uvec2 px = DISPATCH_ID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  Surface s;
  if (!readSurface(px, s) || !hasTracedReflection(s)) {
    imageStore(kTextures2DInOut[pc.texReflection], ivec2(px), vec4(0.0, 0.0, 0.0, -1.0));
    return;
  }
  float roughness = reflectionRoughness(s);
  if (roughness > kCheckerRoughness && ((px.x + px.y + pc.frame.frameIndex) & 1u) != 0u) {
    imageStore(kTextures2DInOut[pc.texReflection], ivec2(px), vec4(0.0, 0.0, 0.0, kSkippedSample));
    return;
  }
  float hitDistance;
  uint seed = tea(px.y * pc.width + px.x, pc.frame.frameIndex);
  vec3 dir = sampleReflection(s, roughness, pixelHash2(px, pc.frame.frameIndex * 7u + 6u));
  vec3 reflection = traceReflection(s.origin, dir, false, seed, hitDistance);
  imageStore(kTextures2DInOut[pc.texReflection], ivec2(px), vec4(min(reflection, vec3(kMaxHDR)), min(hitDistance, kMaxHitDistance)));
}
)";

const char* kCodeLightingShadeCS = R"(
void main() {
  uvec2 px = DISPATCH_ID.xy;
  if (px.x >= pc.width || px.y >= pc.height) {
    return;
  }
  Surface s;
  if (!readSurface(px, s)) {
    vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
    vec4 clouds = textureBindless2DLod(pc.texClouds, pc.frame.sampler0, uv, 0.0);
    vec3 sky = skyWithSun(pc.frame, getSkyRay(pc.frame, vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0)));
    imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(min((sky * clouds.a + clouds.rgb) * pc.frame.preExposure, vec3(kMaxHDR)), 1.0));
    return;
  }
  vec4 rays = texelFetch(kTextures2D[pc.texVisibility], ivec2(px), 0);
  vec3 color = s.emission;
  vec3 l = pc.frame.sunDirection.xyz;
  if (pc.frame.sunIlluminance.g > 0.0) {
    color += pc.frame.sunIlluminance.rgb * lightResponse(s, l, l, 0.0, 1.0, rays.r);
  }
  LampSample lamp;
  if (rays.a >= 0.0 && pickLamp(px, s, int(rays.a + 0.5), lamp)) {
    color += lamp.irradiance * lightResponse(s, lamp.dir, lamp.specularDir, lamp.spread, s.wetness > 0.0 ? 0.0 : 1.0, rays.g);
  }
  float heroVisible = texelFetch(kTextures2D[pc.texLookup], ivec2(px), 0).g;
  float shadowRotation = 2.0 * kPi * pixelHash2(px, pc.frame.frameIndex * 7u + 17u).x;
  for (uint i = 0u; i != pc.frame.numShadowLamps; i++) {
    Lamp shadowLamp = pc.lamps.l[i];
    LampSample mapped;
    if (!getShadowLamp(shadowLamp, s, mapped)) {
      continue;
    }
    float lit = lampShadow(pc.frame, i, shadowLamp, s.world, s.n, shadowRotation) * heroVisible;
    if (lit > 0.0) {
      color += mapped.irradiance * lightResponse(s, mapped.dir, mapped.specularDir, mapped.spread, s.wetness > 0.0 ? 0.0 : 1.0, lit);
    }
  }
  if (s.wetness > 0.0) {
    color += lampHighlights(pc.lamps, pc.numLamps, s.world, s.n, s.v, s.roughness, s.f0.g);
  }
  vec3 r = reflectionDir(s);
  vec3 skyAmbientN = skyAmbient(pc.frame, s.n);
  vec3 skyAmbientR = skyAmbient(pc.frame, r);
  vec3 irradianceR;
  float pending;
  float missing;
  float lookupLimit = texelFetch(kTextures2D[pc.texLookup], ivec2(px), 0).r;
  vec3 irradiance = nlgIrradiance2(s.world, s.n, r, s.v, lookupLimit, kNoLookupLimit, irradianceR, pending, missing);
  irradiance = mix(irradiance + skyAmbientN * missing, skyAmbientN, pending);
  irradianceR = mix(irradianceR + skyAmbientR * missing, skyAmbientR, pending);
#ifdef GI_REFERENCE
  irradiance = texelFetch(kTextures2D[pc.texIndirect], ivec2(px), 0).rgb;
  irradianceR = texelFetch(kTextures2D[pc.texIndirectR], ivec2(px), 0).rgb;
  float ao = s.bakedOcclusion;
#else
  float ao = mix(1.0, rays.b, kAOStrength) * s.bakedOcclusion;
#endif
  float occlusion = clamp(luminance(irradianceR) / max(luminance(skyAmbientR), 1e-6), 0.0, 1.0);
  vec3 Fa = s.isRough && s.wetness <= 0.0 ? vec3(0.0) : envBrdf(s.f0, s.roughness, s.nDotV);
  float sharpness = (1.0 - s.roughness) * (1.0 - s.roughness);
  float specularAO = specularOcclusion(s.nDotV, ao, s.roughness);
  bool isTraced = hasTracedReflection(s);
  vec3 sharp = isTraced ? texelFetch(kTextures2D[pc.texReflection], ivec2(px), 0).rgb
                        : skyRadiance(pc.frame, normalize(vec3(r.x, abs(r.y), r.z))) * occlusion * specularAO;
  float glossy = isTraced && s.layers.a <= 0.0 ? tracedWeight(s.roughness) : sharpness;
  vec3 reflected = mix(irradianceR / kPi * specularAO, sharp, glossy);
  vec3 albedo = s.isRough ? albedoEON(s.diffuse, kRoughDiffuse, s.nDotV) : s.diffuse;
  vec3 ambient = albedo * irradiance / kPi * (1.0 - s.layers.b) * ao + Fa * reflected;
  if (s.layers.b > 0.0) {
    ambient += s.diffuse * kTransmissionTint * s.layers.b * nlgIrradianceSky(pc.frame, s.world, -s.n) / kPi * ao;
  }
  if (s.layers.r > 0.0) {
    float sheenRoughness = clamp(s.layers.g, 0.07, 1.0);
    float e = sheenAlbedo(s.nDotV, sheenRoughness);
    ambient = mix(irradianceR, irradiance, sheenRoughness) / kPi * s.layers.r * e * ao + ambient * (1.0 - s.layers.r * e);
  }
  if (s.layers.a > 0.0) {
    float coatFresnel = 0.04 + 0.96 * pow(1.0 - s.nDotV, 5.0);
    vec3 coatReflected = mix(irradianceR / kPi * specularAO, sharp, tracedWeight(coatRoughness(s)));
    ambient = mix(ambient, coatReflected, coatAmount(s) * coatFresnel);
  }
  color += ambient;
  imageStore(kTextures2DInOut[pc.texOut], ivec2(px), vec4(min(color * pc.frame.preExposure, vec3(kMaxHDR)), 1.0));
}
)";

struct ReflectionDenoisePushConstants {
  uint64_t frame = 0;
  uint32_t texNormal = 0;
  uint32_t texEmission = 0;
  uint32_t texSpecular = 0;
  uint32_t texDepth = 0;
  uint32_t texMotion = 0;
  uint32_t texInput = 0;
  uint32_t texHistory = 0;
  uint32_t texOut = 0;
  uint32_t texAuxIn = 0;
  uint32_t texAuxOut = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  float pixelAngle = 0.0f;
  uint32_t isHistoryValid = 0;
};
static_assert(sizeof(ReflectionDenoisePushConstants) == 64);

const char* kCodeReflectionDenoise = R"(
DISPATCH_GROUP_SIZE

layout(push_constant) uniform PushConstants {
  Frame frame;
  uint texNormal;
  uint texEmission;
  uint texSpecular;
  uint texDepth;
  uint texMotion;
  uint texInput;
  uint texHistory;
  uint texOut;
  uint texAuxIn;
  uint texAuxOut;
  uint width;
  uint height;
  float pixelAngle;
  uint isHistoryValid;
} pc;

const float kMaxFrames = 24.0;
const float kMaxRadius = 24.0;
const uint kSpatialTaps = 12u;

struct DenoiseSurface {
  vec3 world;
  vec3 n;
  float roughness;
  float viewDepth;
};

bool readTracedSurface(ivec2 px, out DenoiseSurface s) {
  float depth = texelFetch(kTextures2D[pc.texDepth], px, 0).r;
  if (depth >= 1.0) {
    return false;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  vec4 h = pc.frame.viewProjInverse * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  s.world = h.xyz / h.w;
  vec4 nr = texelFetch(kTextures2D[pc.texNormal], px, 0);
  float coat = isShading(texelFetch(kTextures2D[pc.texSpecular], px, 0).a, kShadingLayered) ? texelFetch(kTextures2D[pc.texEmission], px, 0).a : 0.0;
  s.n = faceNormal(normalize(nr.xyz), normalize(pc.frame.camera.xyz - s.world));
  s.roughness = tracedRoughness(nr.w, coat);
  s.viewDepth = (pc.frame.viewProjUnjittered * vec4(s.world, 1.0)).w;
  return s.roughness < kMaxTracedRoughness;
}

float maxFrames(float roughness) {
  return mix(1.0, kMaxFrames, smoothstep(kMirrorRoughness, 0.35, roughness));
}

vec3 compress(vec3 c) {
  return c / (1.0 + luminance(c));
}

vec3 expand(vec3 c) {
  return c / max(1.0 - luminance(c), 1e-3);
}
)";

const char* kCodeReflectionTemporalCS = R"(
void main() {
  ivec2 px = ivec2(DISPATCH_ID.xy);
  if (px.x >= int(pc.width) || px.y >= int(pc.height)) {
    return;
  }
  DenoiseSurface s;
  if (!readTracedSurface(px, s)) {
    imageStore(kTextures2DInOut[pc.texAuxOut], px, vec4(0.0));
    return;
  }
  ivec2 size = ivec2(pc.width, pc.height);
  vec4 raw = texelFetch(kTextures2D[pc.texInput], px, 0);
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 neighbourMax = vec3(0.0);
  float n = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec4 c = texelFetch(kTextures2D[pc.texInput], clamp(px + ivec2(x, y), ivec2(0), size - 1), 0);
      if (c.a >= 0.0) {
        vec3 t = compress(c.rgb);
        m1 += t;
        m2 += t * t;
        n += 1.0;
        neighbourMax = x != 0 || y != 0 ? max(neighbourMax, t) : neighbourMax;
      }
    }
  }
  m1 /= max(n, 1.0);
  vec3 sigma = sqrt(max(m2 / max(n, 1.0) - m1 * m1, vec3(0.0)));
  bool hasNeighbours = n > 1.0;
  vec3 limit = hasNeighbours ? min(m1 + 2.0 * sigma, neighbourMax) : m1 + 2.0 * sigma;
  vec3 current = s.roughness < kMirrorRoughness ? raw.rgb : expand(min(compress(raw.rgb), limit));
  vec4 history = vec4(0.0);
  float count = 0.0;
  if (pc.isHistoryValid != 0u) {
    vec3 motion = texelFetch(kTextures2D[pc.texMotion], px, 0).xyz;
    vec2 previousUv = (vec2(px) + 0.5) / vec2(size) - motion.xy;
    float previousDepth = motion.z > 0.0 ? motion.z : (pc.frame.previousViewProj * vec4(s.world, 1.0)).w;
    vec2 pos = previousUv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(pos));
    vec2 f = pos - vec2(base);
    float total = 0.0;
    for (int i = 0; i != 4; i++) {
      ivec2 offset = ivec2(i & 1, i >> 1);
      ivec2 q = base + offset;
      if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
        continue;
      }
      vec2 aux = texelFetch(kTextures2D[pc.texAuxIn], q, 0).xy;
      if (aux.y <= 0.0 || abs(aux.x - previousDepth) > 0.02 * previousDepth + 0.02) {
        continue;
      }
      vec2 wxy = mix(1.0 - f, f, vec2(offset));
      float w = wxy.x * wxy.y;
      history += texelFetch(kTextures2D[pc.texHistory], q, 0) * w;
      count += aux.y * w;
      total += w;
    }
    history = total > 1e-3 ? history / total : vec4(0.0);
    count = total > 1e-3 ? count / total : 0.0;
  }
  float k = mix(1.0, 3.0, smoothstep(kMirrorRoughness, 0.35, s.roughness));
  vec3 clamped = expand(clamp(compress(history.rgb), m1 - k * sigma, m1 + k * sigma));
  bool isSkipped = raw.a == kSkippedSample;
  vec4 sampled = isSkipped ? vec4(expand(m1), history.a) : vec4(current, raw.a);
  float alpha = isSkipped ? (count > 0.0 ? 0.0 : 1.0) : 1.0 / min(count + 1.0, maxFrames(s.roughness));
  count = isSkipped ? max(count, 1.0) : min(count + 1.0, maxFrames(s.roughness));
  imageStore(kTextures2DInOut[pc.texOut], px, vec4(mix(clamped, sampled.rgb, alpha), mix(history.a, sampled.a, alpha)));
  imageStore(kTextures2DInOut[pc.texAuxOut], px, vec4(s.viewDepth, count, 0.0, 0.0));
}
)";

const char* kCodeReflectionSpatialCS = R"(
void main() {
  ivec2 px = ivec2(DISPATCH_ID.xy);
  if (px.x >= int(pc.width) || px.y >= int(pc.height)) {
    return;
  }
  DenoiseSurface s;
  if (!readTracedSurface(px, s)) {
    imageStore(kTextures2DInOut[pc.texOut], px, vec4(0.0));
    return;
  }
  ivec2 size = ivec2(pc.width, pc.height);
  vec4 center = texelFetch(kTextures2D[pc.texInput], px, 0);
  float count = max(texelFetch(kTextures2D[pc.texAuxIn], px, 0).y, 1.0);
  float a = s.roughness * s.roughness;
  float footprint = center.a * a / max(s.viewDepth * pc.pixelAngle, 1e-6);
  float radius = min(footprint, kMaxRadius * float(pc.height) / 1080.0) * inversesqrt(count);
  radius = s.roughness < kMirrorRoughness ? 0.0 : max(radius, 1.5);
  float centerWeight = 1.0 / (1.0 + luminance(center.rgb));
  vec3 sum = center.rgb * centerWeight;
  float total = centerWeight;
  float angle = pixelHash(uvec2(px), pc.frame.frameIndex) * 2.0 * kPi;
  for (uint i = 0u; i != (radius > 0.0 ? kSpatialTaps : 0u); i++) {
    float r = sqrt((float(i) + 0.5) / float(kSpatialTaps));
    float theta = float(i) * 2.39996323 + angle;
    ivec2 q = px + ivec2(round(vec2(cos(theta), sin(theta)) * r * radius));
    if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size)) || q == px) {
      continue;
    }
    DenoiseSurface t;
    if (!readTracedSurface(q, t)) {
      continue;
    }
    float plane = abs(dot(s.n, t.world - s.world)) / s.viewDepth;
    float w = exp(-plane * 300.0) * pow(max(dot(s.n, t.n), 0.0), mix(64.0, 8.0, s.roughness)) *
              max(1.0 - abs(t.roughness - s.roughness) * 5.0, 0.0) * exp(-2.0 * r * r);
    vec3 c = texelFetch(kTextures2D[pc.texInput], q, 0).rgb;
    w /= 1.0 + luminance(c);
    sum += c * w;
    total += w;
  }
  imageStore(kTextures2DInOut[pc.texOut], px, vec4(sum / total, center.a));
}
)";

class Lighting {
 public:
  bool create(lvk::IContext* ctx, const SceneRayTracing& rt, const LightGrid& grid, uint32_t width, uint32_t height) {
    isReference_ = grid.getGiMode() == GiMode_Reference;
    const auto target = [&](lvk::Format format, const char* name, bool isUsed = true) {
      return ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = format,
          .dimensions = {isUsed ? width : 1u, isUsed ? height : 1u},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = name,
      });
    };
    texVisibility_ = target(lvk::Format_RGBA_F16, "Lighting: visibility");
    texLookup_ = target(lvk::Format_RG_F16, "Lighting: probe lookup distance and hero shadow");
    texReflectionRaw_ = target(lvk::Format_RGBA_F16, "Lighting: traced reflection");
    texReflectionAccumulated_ = target(lvk::Format_RGBA_F16, "Lighting: accumulated reflection");
    texReflection_[0] = target(lvk::Format_RGBA_F16, "Lighting: denoised reflection 0");
    texReflection_[1] = target(lvk::Format_RGBA_F16, "Lighting: denoised reflection 1");
    texReflectionAux_[0] = target(lvk::Format_RG_F32, "Lighting: reflection history 0");
    texReflectionAux_[1] = target(lvk::Format_RG_F32, "Lighting: reflection history 1");
    for (uint32_t i = 0; i != 2; i++) {
      texIndirect_[i] = target(lvk::Format_RGBA_F32, "Lighting: reference irradiance", isReference_);
      texIndirectR_[i] = target(lvk::Format_RGBA_F32, "Lighting: reference irradiance around the reflection", isReference_);
    }
    const std::string prefix = std::string(kCodeGBufferFormat) + kCodeLightingPush + kCodeTraceGLSL + kCodeLampShadows + kCodeGridProbes +
                               kCodeReflectionCommon + kCodeLightingCommon;
    const std::string prefixReference = std::string("#define GI_REFERENCE\n") + prefix;
    const std::string shade = grid.getShaderPrefix(ShaderPrefix_Compute) + (isReference_ ? prefixReference : prefix) + kCodeLightingShadeCS;
    shadeModule_ = ctx->createShaderModule({shade.c_str(), lvk::Stage_Comp, "Shader Module: lighting shading (comp)"});
    shadePipeline_ = ctx->createComputePipeline({.smComp = shadeModule_, .debugName = "Pipeline: lighting shading"});
    const std::string denoise =
        grid.getShaderPrefix(ShaderPrefix_Compute) + kCodeGBufferFormat + kCodeReflectionCommon + kCodeReflectionDenoise;
    const std::string temporal = denoise + kCodeReflectionTemporalCS;
    const std::string spatial = denoise + kCodeReflectionSpatialCS;
    temporalModule_ = ctx->createShaderModule({temporal.c_str(), lvk::Stage_Comp, "Shader Module: reflection temporal (comp)"});
    temporalPipeline_ = ctx->createComputePipeline({.smComp = temporalModule_, .debugName = "Pipeline: reflection temporal"});
    spatialModule_ = ctx->createShaderModule({spatial.c_str(), lvk::Stage_Comp, "Shader Module: reflection spatial (comp)"});
    spatialPipeline_ = ctx->createComputePipeline({.smComp = spatialModule_, .debugName = "Pipeline: reflection spatial"});
    return texVisibility_.valid() && texLookup_.valid() && texReflectionRaw_.valid() && texReflectionAccumulated_.valid() &&
           texReflection_[0].valid() && texReflection_[1].valid() && texIndirect_[0].valid() && texIndirect_[1].valid() &&
           texIndirectR_[0].valid() && texIndirectR_[1].valid() && texReflectionAux_[0].valid() && texReflectionAux_[1].valid() &&
           shadePipeline_.valid() && temporalPipeline_.valid() && spatialPipeline_.valid() &&
           rays_.create(ctx, rt, grid, prefix + kCodeLightingRaysBody, "Pipeline: lighting shadows and AO") &&
           reflections_.create(ctx, rt, grid, prefix + kCodeGridTrace + kCodeLightingReflectionBody, "Pipeline: lighting reflections") &&
           (!isReference_ ||
            reference_.create(
                ctx, rt, grid, prefixReference + kCodeGridTrace + kCodeLightingReferenceBody, "Pipeline: lighting reference GI"));
  }

  void record(lvk::ICommandBuffer& buf,
              const GBuffer& gbuffer,
              const SceneRefs& scene,
              lvk::TextureHandle texClouds,
              lvk::BufferHandle probes,
              lvk::TextureHandle keyLampShadows,
              lvk::TextureHandle lampShadows,
              lvk::SubmitHandle waitCompute,
              bool isHistoryValid,
              float pixelAngle) {
    const uint32_t previous = current_;
    current_ = 1 - current_;
    const LightingPushConstants pc = {
        .scene = scene,
        .texDiffuse = gbuffer.diffuse.index(),
        .texNormal = gbuffer.normal.index(),
        .texEmission = gbuffer.emission.index(),
        .texSpecular = gbuffer.specular.index(),
        .texDepth = gbuffer.depth.index(),
        .texOut = gbuffer.hdr.index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .texClouds = texClouds.index(),
        .texVisibility = texVisibility_.index(),
        .texReflection = texReflectionRaw_.index(),
        .texLookup = texLookup_.index(),
    };
    rays_.record(
        buf,
        pc,
        gbuffer.width,
        gbuffer.height,
        {.sampledImages = {gbuffer.diffuse, gbuffer.normal, gbuffer.emission, gbuffer.specular, gbuffer.depth, keyLampShadows, lampShadows},
         .storageImages = {texVisibility_, texLookup_},
         .waitCompute = {&waitCompute, waitCompute.empty() ? 0u : 1u}});
    reflections_.record(buf,
                        pc,
                        gbuffer.width,
                        gbuffer.height,
                        {.sampledImages = {gbuffer.diffuse, gbuffer.normal, gbuffer.emission, gbuffer.specular, gbuffer.depth},
                         .storageImages = {texReflectionRaw_},
                         .buffers = {probes}});
    if (isReference_) {
      const LightingReferencePushConstants reference = {
          .lighting = pc,
          .texIndirect = texIndirect_[previous].index(),
          .texIndirectR = texIndirectR_[previous].index(),
          .texIndirectOut = texIndirect_[current_].index(),
          .texIndirectROut = texIndirectR_[current_].index(),
      };
      reference_.record(buf,
                        reference,
                        gbuffer.width,
                        gbuffer.height,
                        {.sampledImages = {gbuffer.diffuse,
                                           gbuffer.normal,
                                           gbuffer.emission,
                                           gbuffer.specular,
                                           gbuffer.depth,
                                           texIndirect_[previous],
                                           texIndirectR_[previous]},
                         .storageImages = {texIndirect_[current_], texIndirectR_[current_]},
                         .buffers = {probes}});
    }
    const ReflectionDenoisePushConstants temporal = {
        .frame = scene.frame,
        .texNormal = gbuffer.normal.index(),
        .texEmission = gbuffer.emission.index(),
        .texSpecular = gbuffer.specular.index(),
        .texDepth = gbuffer.depth.index(),
        .texMotion = gbuffer.motion.index(),
        .texInput = texReflectionRaw_.index(),
        .texHistory = texReflection_[previous].index(),
        .texOut = texReflectionAccumulated_.index(),
        .texAuxIn = texReflectionAux_[previous].index(),
        .texAuxOut = texReflectionAux_[current_].index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .pixelAngle = pixelAngle,
        .isHistoryValid = isHistoryValid ? 1u : 0u,
    };
    const lvk::Dimensions groups = {(gbuffer.width + 7) / 8, (gbuffer.height + 7) / 8, 1};
    buf.cmdBindComputePipeline(temporalPipeline_);
    buf.cmdPushConstants(temporal);
    buf.cmdDispatch(groups,
                    {.sampledImages = {gbuffer.normal,
                                       gbuffer.emission,
                                       gbuffer.specular,
                                       gbuffer.depth,
                                       gbuffer.motion,
                                       texReflectionRaw_,
                                       texReflection_[previous],
                                       texReflectionAux_[previous]},
                     .storageImages = {texReflectionAccumulated_, texReflectionAux_[current_]}});
    const ReflectionDenoisePushConstants spatial = {
        .frame = scene.frame,
        .texNormal = gbuffer.normal.index(),
        .texEmission = gbuffer.emission.index(),
        .texSpecular = gbuffer.specular.index(),
        .texDepth = gbuffer.depth.index(),
        .texMotion = gbuffer.motion.index(),
        .texInput = texReflectionAccumulated_.index(),
        .texOut = texReflection_[current_].index(),
        .texAuxIn = texReflectionAux_[current_].index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .pixelAngle = pixelAngle,
    };
    buf.cmdBindComputePipeline(spatialPipeline_);
    buf.cmdPushConstants(spatial);
    buf.cmdDispatch(
        groups,
        {.sampledImages =
             {gbuffer.normal, gbuffer.emission, gbuffer.specular, gbuffer.depth, texReflectionAccumulated_, texReflectionAux_[current_]},
         .storageImages = {texReflection_[current_]}});
    const LightingPushConstants shade = {
        .scene = scene,
        .texDiffuse = gbuffer.diffuse.index(),
        .texNormal = gbuffer.normal.index(),
        .texEmission = gbuffer.emission.index(),
        .texSpecular = gbuffer.specular.index(),
        .texDepth = gbuffer.depth.index(),
        .texOut = gbuffer.hdr.index(),
        .width = gbuffer.width,
        .height = gbuffer.height,
        .texClouds = texClouds.index(),
        .texVisibility = texVisibility_.index(),
        .texReflection = texReflection_[current_].index(),
        .texLookup = texLookup_.index(),
    };
    const LightingReferencePushConstants shadeReference = {
        .lighting = shade,
        .texIndirect = texIndirect_[current_].index(),
        .texIndirectR = texIndirectR_[current_].index(),
    };
    buf.cmdBindComputePipeline(shadePipeline_);
    if (isReference_) {
      buf.cmdPushConstants(shadeReference);
    } else {
      buf.cmdPushConstants(shade);
    }
    buf.cmdDispatch(groups,
                    {.sampledImages = {gbuffer.diffuse,
                                       gbuffer.normal,
                                       gbuffer.emission,
                                       gbuffer.specular,
                                       gbuffer.depth,
                                       texClouds,
                                       texVisibility_,
                                       texLookup_,
                                       keyLampShadows,
                                       lampShadows,
                                       texReflection_[current_],
                                       texIndirect_[current_],
                                       texIndirectR_[current_]},
                     .storageImages = {gbuffer.hdr},
                     .buffers = {probes}});
  }

  lvk::TextureHandle getVisibility() const {
    return texVisibility_;
  }

 private:
  TracedPass rays_;
  TracedPass reflections_;
  TracedPass reference_;
  bool isReference_ = false;
  lvk::Holder<lvk::TextureHandle> texIndirect_[2];
  lvk::Holder<lvk::TextureHandle> texIndirectR_[2];
  lvk::Holder<lvk::TextureHandle> texVisibility_;
  lvk::Holder<lvk::TextureHandle> texLookup_;
  lvk::Holder<lvk::TextureHandle> texReflectionRaw_;
  lvk::Holder<lvk::TextureHandle> texReflectionAccumulated_;
  lvk::Holder<lvk::TextureHandle> texReflection_[2];
  lvk::Holder<lvk::TextureHandle> texReflectionAux_[2];
  lvk::Holder<lvk::ShaderModuleHandle> shadeModule_;
  lvk::Holder<lvk::ComputePipelineHandle> shadePipeline_;
  lvk::Holder<lvk::ShaderModuleHandle> temporalModule_;
  lvk::Holder<lvk::ComputePipelineHandle> temporalPipeline_;
  lvk::Holder<lvk::ShaderModuleHandle> spatialModule_;
  lvk::Holder<lvk::ComputePipelineHandle> spatialPipeline_;
  uint32_t current_ = 0;
};

} // namespace dawn
