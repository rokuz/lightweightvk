#ifndef RESTIR_DENOISE_GLSL
#define RESTIR_DENOISE_GLSL

#include "pathtracer.glsl"

const float kMinAlbedo = 0.02;
const float kAlphaColor = 0.1;
const float kAlphaMoments = 0.2;
const float kPhiDepth = 1.0;
const float kPhiNormal = 128.0;
const float kPhiLuminance = 4.0;
const float kMaxHistory = 32.0;
const float kMinSpecularHistory = 6.0;

uint pixelIndex(ivec2 p) {
  return uint(p.y) * pc.frame.f.size.x + uint(p.x);
}

bool inside(ivec2 p) {
  return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, ivec2(pc.frame.f.size)));
}

bool finite(vec3 v) {
  return !any(isnan(v)) && !any(isinf(v));
}

bool finite(vec4 v) {
  return !any(isnan(v)) && !any(isinf(v));
}

vec3 finiteOrZero(vec3 v) {
  return finite(v) ? v : vec3(0.0);
}

vec3 demodulationAlbedo(vec3 albedo) {
  return max(albedo, vec3(kMinAlbedo));
}

uint denoiseChannel() {
  return pc.stage >> 4u;
}

Vec4Buffer channelIllumination(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.illumination : dc.c.illuminationSpec;
}

Vec4Buffer channelHistoryCur(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.historyCur : dc.c.historySpecCur;
}

Vec4Buffer channelHistoryPrev(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.historyPrev : dc.c.historySpecPrev;
}

Vec2Buffer channelMomentsCur(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.momentsCur : dc.c.momentsSpecCur;
}

Vec2Buffer channelMomentsPrev(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.momentsPrev : dc.c.momentsSpecPrev;
}

Vec4Buffer channelPing(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.ping : dc.c.pingSpec;
}

Vec4Buffer channelPong(DenoiseConstantsBuffer dc) {
  return denoiseChannel() == 0u ? dc.c.pong : dc.c.pongSpec;
}

vec3 specularAlbedoOf(GSample g) {
  return vec3(unpackHalf2x16(g.specularRG), unpackHalf2x16(g.specularBRoughness).x);
}

float roughnessOf(GSample g) {
  return unpackHalf2x16(g.specularBRoughness).y;
}

float channelPhiNormal(GSample g) {
  return denoiseChannel() == 0u ? kPhiNormal : kPhiNormal / max(roughnessOf(g), 0.1);
}

float channelMaxHistory(GSample g) {
  return denoiseChannel() == 0u ? kMaxHistory : mix(kMinSpecularHistory, kMaxHistory, clamp(roughnessOf(g) * 2.0, 0.0, 1.0));
}

PackedFilterSample packFilterSample(float depth, uint valid, uint shadingNormal) {
  return PackedFilterSample(valid == 0u ? 0.0 : (valid == 2u ? -depth : depth), shadingNormal);
}

FilterSample loadFilterSample(DenoiseConstantsBuffer dc, uint i) {
  PackedFilterSample f = dc.c.filterData.f[i];
  uint valid = f.signedDepth == 0.0 ? 0u : (f.signedDepth < 0.0 ? 2u : 1u);
  return FilterSample(abs(f.signedDepth), 0.0, valid, f.shadingNormal);
}

FilterSample loadCenterFilterSample(DenoiseConstantsBuffer dc, uint i) {
  FilterSample f = loadFilterSample(dc, i);
  f.depthGradient = f.valid != 0u ? dc.c.gCur.g[i].depthGradient : 0.0;
  return f;
}

float edgeWeight(FilterSample center, FilterSample other, float distancePixels, float lumCenter, float lumOther, float sigmaLum, float phiNormal) {
  if (other.valid != center.valid) {
    return 0.0;
  }
  float wz = abs(center.depth - other.depth) / (kPhiDepth * max(center.depthGradient * distancePixels, 1.0e-4) + 1.0e-4);
  float wn = pow(max(0.0, dot(decodeOctahedral32(center.shadingNormal), decodeOctahedral32(other.shadingNormal))), phiNormal);
  float wl = abs(lumCenter - lumOther) / (kPhiLuminance * sigmaLum + 1.0e-6);
  return exp(-wz - wl) * wn;
}

#endif
