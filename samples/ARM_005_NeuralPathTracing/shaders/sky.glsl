#ifndef RESTIR_SKY_GLSL
#define RESTIR_SKY_GLSL

#include "common.glsl"

const uint kSkyBands = 11u;
const float kSkyFirstBand = 320.0;
const float kSkyBandStep = 40.0;
const float kSkyLastBand = 720.0;
const float kSolarRadius = 0.51 * kPi / 180.0 / 2.0;
const float kLuminousEfficacy = 683.0;
const uint kSkyParameterCount = 1080u;
const uint kSkyRadianceCount = 120u;
const uint kSolarCount = 1800u;
const uint kLimbCount = 6u;
const uint kSkyRadianceOffset = kSkyBands * kSkyParameterCount;
const uint kSolarOffset = kSkyRadianceOffset + kSkyBands * kSkyRadianceCount;
const uint kLimbOffset = kSolarOffset + kSkyBands * kSolarCount;

struct SkyState {
  float configs[kSkyBands * 9u];
  float radiances[kSkyBands];
  float sun[kSkyBands];
  float limb[kSkyBands * kLimbCount];
  vec4 sunDir;
  float elevation;
  float turbidity;
  uint sunVisible;
  float pad;
  vec4 sunRgb;
};

layout(scalar, buffer_reference) buffer SkyStateBuffer { SkyState s; };

float skyBandRadiance(SkyStateBuffer sky, uint band, float cosTheta, float gamma) {
  uint c = band * 9u;
  float cosGamma = cos(gamma);
  float expM = exp(sky.s.configs[c + 4u] * gamma);
  float rayM = cosGamma * cosGamma;
  float g = sky.s.configs[c + 8u];
  float mieM = (1.0 + cosGamma * cosGamma) / pow(1.0 + g * g - 2.0 * g * cosGamma, 1.5);
  float zenith = sqrt(max(cosTheta, 0.0));
  float value = (1.0 + sky.s.configs[c] * exp(sky.s.configs[c + 1u] / (cosTheta + 0.01))) *
                (sky.s.configs[c + 2u] + sky.s.configs[c + 3u] * expM + sky.s.configs[c + 5u] * rayM +
                 sky.s.configs[c + 6u] * mieM + sky.s.configs[c + 7u] * zenith);
  return value * sky.s.radiances[band];
}

void skyBandPosition(float lambda, out uint low, out float frac) {
  float x = (clamp(lambda, kSkyFirstBand, kSkyLastBand) - kSkyFirstBand) / kSkyBandStep;
  low = min(uint(x), kSkyBands - 2u);
  frac = x - float(low);
}

float skyRadiance(SkyStateBuffer sky, vec3 dir, float lambda) {
  if (dir.y <= 0.0) {
    return 0.0;
  }
  float gamma = acos(clamp(dot(dir, sky.s.sunDir.xyz), -1.0, 1.0));
  uint low;
  float frac;
  skyBandPosition(lambda, low, frac);
  float a = skyBandRadiance(sky, low, dir.y, gamma);
  float b = skyBandRadiance(sky, low + 1u, dir.y, gamma);
  return mix(a, b, frac);
}

float sunRadiance(SkyStateBuffer sky, vec3 dir, float lambda) {
  if (sky.s.sunVisible == 0u) {
    return 0.0;
  }
  vec3 c = cross(dir, sky.s.sunDir.xyz);
  float sinGamma2 = dot(c, c);
  float solarSin = sin(kSolarRadius);
  if (dot(dir, sky.s.sunDir.xyz) <= 0.0 || sinGamma2 > solarSin * solarSin) {
    return 0.0;
  }
  float sampleCosine = sqrt(max(0.0, 1.0 - sinGamma2 / (solarSin * solarSin)));
  if (sampleCosine == 0.0) {
    return 0.0;
  }
  uint low;
  float frac;
  skyBandPosition(lambda, low, frac);
  float direct = mix(sky.s.sun[low], sky.s.sun[low + 1u], frac);
  float darkening = 0.0;
  float x = 1.0;
  for (uint i = 0u; i < kLimbCount; ++i) {
    darkening += mix(sky.s.limb[low * kLimbCount + i], sky.s.limb[(low + 1u) * kLimbCount + i], frac) * x;
    x *= sampleCosine;
  }
  return direct * darkening;
}

vec4 sunSpectrum(SkyStateBuffer sky, vec3 dir, vec4 lambda) {
  float scale = kLuminousEfficacy * kCieYIntegral;
  return scale * vec4(sunRadiance(sky, dir, lambda.x), sunRadiance(sky, dir, lambda.y),
                      sunRadiance(sky, dir, lambda.z), sunRadiance(sky, dir, lambda.w));
}

float sunConeSolidAngleFraction() {
  float s = sin(0.5 * kSolarRadius);
  return 2.0 * s * s;
}

bool insideSunCone(SkyStateBuffer sky, vec3 dir) {
  vec3 c = cross(dir, sky.s.sunDir.xyz);
  float solarSin = sin(kSolarRadius);
  return sky.s.sunVisible != 0u && dot(dir, sky.s.sunDir.xyz) > 0.0 && dot(c, c) <= solarSin * solarSin;
}

float sunConePdf() {
  return 1.0 / (2.0 * kPi * sunConeSolidAngleFraction());
}

vec3 sampleSunCone(SkyStateBuffer sky, vec2 u) {
  float a = u.x * sunConeSolidAngleFraction();
  float cosTheta = 1.0 - a;
  float sinTheta = sqrt(max(0.0, a * (2.0 - a)));
  float phi = 2.0 * kPi * u.y;
  vec3 w = sky.s.sunDir.xyz;
  vec3 t = normalize(abs(w.y) < 0.999 ? cross(w, vec3(0.0, 1.0, 0.0)) : cross(w, vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(w, t);
  return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + w * cosTheta);
}

#endif
