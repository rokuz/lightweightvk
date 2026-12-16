/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cmath>

#include "../ARM_005_NeuralPathTracing/SkyData.h"
#include "../ARM_005_NeuralPathTracing/SpectraData.h"

namespace dawn {

constexpr uint32_t kSkyBands = 11;
constexpr float kSkyFirstBand = 320.0f;
constexpr float kSkyBandStep = 40.0f;
constexpr float kLuminousEfficacy = 683.0f;
constexpr float kSolarRadius = 0.51f * 3.14159265f / 180.0f / 2.0f;
constexpr float kTwilightDecadeDegrees = 2.6f;
constexpr float kOzoneDegrees = 3.0f;
constexpr float kOzoneDepth = 2.0f;
constexpr float kChappuis[kSkyBands] = {0.0f, 0.0f, 0.0f, 0.05f, 0.25f, 0.55f, 0.85f, 1.0f, 0.7f, 0.35f, 0.15f};

struct SkyModel {
  float configs[kSkyBands][9] = {};
  float radiance[kSkyBands] = {};
  float sun[kSkyBands] = {};
  vec3 bandRgb[kSkyBands] = {};
  vec3 skyBandRgb[kSkyBands] = {};
  vec3 sunDirection = vec3(0.0f, 1.0f, 0.0f);
  vec3 sunRadiance = vec3(0.0f);
  vec3 sunIlluminance = vec3(0.0f);
  float twilight = 1.0f;
  vec3 irradianceSH[9] = {};

  SkyModel() {
    const double toSrgb[3][3] = {{3.240479, -1.537150, -0.498535}, {-0.969256, 1.875992, 0.041556}, {0.055648, -0.204043, 1.057311}};
    for (uint32_t b = 0; b != kSkyBands; b++) {
      double xyz[3] = {};
      for (uint32_t i = 0; i != kCieSamples; i++) {
        const double lambda = kCieLambdaMin + 5.0 * double(i);
        const double x = std::clamp((lambda - kSkyFirstBand) / kSkyBandStep, 0.0, double(kSkyBands - 1));
        const uint32_t low = std::min(uint32_t(x), kSkyBands - 2);
        const double frac = x - double(low);
        const double w = b == low ? 1.0 - frac : b == low + 1 ? frac : 0.0;
        xyz[0] += w * kCieX[i] * 5.0 * kLuminousEfficacy;
        xyz[1] += w * kCieY[i] * 5.0 * kLuminousEfficacy;
        xyz[2] += w * kCieZ[i] * 5.0 * kLuminousEfficacy;
      }
      for (int c = 0; c != 3; c++) {
        bandRgb[b][c] = float(toSrgb[c][0] * xyz[0] + toSrgb[c][1] * xyz[1] + toSrgb[c][2] * xyz[2]);
      }
    }
  }

  static float bezier(const float* data, uint32_t offset, uint32_t stride, float e) {
    const float u = 1.0f - e;
    return powf(u, 5.0f) * data[offset] + 5.0f * powf(u, 4.0f) * e * data[offset + stride] +
           10.0f * powf(u, 3.0f) * e * e * data[offset + 2 * stride] + 10.0f * u * u * powf(e, 3.0f) * data[offset + 3 * stride] +
           5.0f * u * powf(e, 4.0f) * data[offset + 4 * stride] + powf(e, 5.0f) * data[offset + 5 * stride];
  }
  static float cooked(const float* data, uint32_t index, uint32_t stride, uint32_t block, float turbidity, float albedo, float e) {
    const uint32_t t = uint32_t(turbidity);
    const float rem = turbidity - float(t);
    float value = (1.0f - albedo) * (1.0f - rem) * bezier(data, block * (t - 1) + index, stride, e);
    value += albedo * (1.0f - rem) * bezier(data, block * 10 + block * (t - 1) + index, stride, e);
    if (t == 10) {
      return value;
    }
    value += (1.0f - albedo) * rem * bezier(data, block * t + index, stride, e);
    value += albedo * rem * bezier(data, block * 10 + block * t + index, stride, e);
    return value;
  }
  static float solarInternal(uint32_t band, uint32_t turbidity, float elevation) {
    const uint32_t pieces = 45;
    const uint32_t order = 4;
    const uint32_t pos = std::min(uint32_t(powf(2.0f * std::max(elevation, 0.0f) / 3.14159265f, 1.0f / 3.0f) * float(pieces)), pieces - 1);
    const float breakX = powf(float(pos) / float(pieces), 3.0f) * (3.14159265f * 0.5f);
    const float* coefs = &kSolarRadiance[band][order * pieces * turbidity + order * (pos + 1) - 1];
    const float x = elevation - breakX;
    float xExp = 1.0f;
    float res = 0.0f;
    for (uint32_t i = 0; i != order; i++) {
      res += xExp * *(coefs - i);
      xExp *= x;
    }
    return res;
  }

  void compute(float elevationRadians, float azimuthRadians, float turbidityValue, float groundAlbedo) {
    const float turbidity = std::clamp(turbidityValue, 1.0f, 10.0f);
    const float albedo = std::clamp(groundAlbedo, 0.0f, 1.0f);
    const float elevation = std::clamp(elevationRadians, 0.0f, 0.5f * 3.14159265f);
    const float e = powf(elevation / (0.5f * 3.14159265f), 1.0f / 3.0f);
    int low = int(turbidity) - 1;
    float frac = turbidity - float(low + 1);
    if (low == 9) {
      low = 8;
      frac = 1.0f;
    }
    for (uint32_t b = 0; b != kSkyBands; b++) {
      for (uint32_t i = 0; i != 9; i++) {
        configs[b][i] = cooked(kSkyParameters[b], i, 9, 54, turbidity, albedo, e);
      }
      radiance[b] = cooked(kSkyRadiance[b], 0, 1, 6, turbidity, albedo, e);
      sun[b] = glm::mix(solarInternal(b, uint32_t(low), elevation), solarInternal(b, uint32_t(low + 1), elevation), frac);
    }
    const float ce = cosf(elevationRadians);
    sunDirection = vec3(ce * sinf(azimuthRadians), sinf(elevationRadians), ce * cosf(azimuthRadians));
    twilight = elevationRadians >= 0.0f ? 1.0f : powf(10.0f, glm::degrees(elevationRadians) / kTwilightDecadeDegrees);
    const float ozone = kOzoneDepth * std::clamp(-glm::degrees(elevationRadians) / kOzoneDegrees, 0.0f, 1.0f);
    float luminance = 0.0f;
    float tintedLuminance = 0.0f;
    for (uint32_t b = 0; b != kSkyBands; b++) {
      skyBandRgb[b] = bandRgb[b] * radiance[b] * expf(-kChappuis[b] * ozone);
      luminance += glm::dot(bandRgb[b] * radiance[b], vec3(0.2126f, 0.7152f, 0.0722f));
      tintedLuminance += glm::dot(skyBandRgb[b], vec3(0.2126f, 0.7152f, 0.0722f));
    }
    for (vec3& c : skyBandRgb) {
      c *= luminance / std::max(tintedLuminance, 1e-6f);
    }
    sunRadiance = vec3(0.0f);
    for (uint32_t b = 0; b != kSkyBands; b++) {
      sunRadiance += sun[b] * bandRgb[b];
    }
    const float horizon = glm::smoothstep(-kSolarRadius, kSolarRadius, elevationRadians);
    const float solidAngle = 2.0f * 3.14159265f * (1.0f - cosf(kSolarRadius));
    sunRadiance *= horizon;
    sunIlluminance = sunRadiance * solidAngle * kLimbAverage;
    computeIrradiance();
  }

  float bandRadiance(uint32_t b, float cosTheta, float gamma) const {
    const float* c = configs[b];
    const float cosGamma = cosf(gamma);
    const float expM = expf(c[4] * gamma);
    const float rayM = cosGamma * cosGamma;
    const float g = c[8];
    const float mieM = (1.0f + cosGamma * cosGamma) / powf(1.0f + g * g - 2.0f * g * cosGamma, 1.5f);
    const float zenith = sqrtf(std::max(cosTheta, 0.0f));
    return (1.0f + c[0] * expf(c[1] / (cosTheta + 0.01f))) * (c[2] + c[3] * expM + c[5] * rayM + c[6] * mieM + c[7] * zenith) * radiance[b];
  }
  vec3 skyRadiance(const vec3& d) const {
    const float cosTheta = std::max(d.y, 0.0f);
    const vec3 toSun = glm::normalize(vec3(sunDirection.x, std::max(sunDirection.y, 0.0f), sunDirection.z));
    const float gamma = acosf(std::clamp(glm::dot(vec3(d.x, cosTheta, d.z), toSun), -1.0f, 1.0f));
    vec3 rgb = vec3(0.0f);
    for (uint32_t b = 0; b != kSkyBands; b++) {
      rgb += radiance[b] > 0.0f ? bandRadiance(b, cosTheta, gamma) / radiance[b] * skyBandRgb[b] : vec3(0.0f);
    }
    return glm::max(rgb, vec3(0.0f)) * twilight;
  }
  void computeIrradiance() {
    constexpr int kTheta = 32;
    constexpr int kPhi = 64;
    for (vec3& c : irradianceSH) {
      c = vec3(0.0f);
    }
    for (int i = 0; i != kTheta; i++) {
      const float theta = (float(i) + 0.5f) / float(kTheta) * 0.5f * 3.14159265f;
      const float dOmega = sinf(theta) * (0.5f * 3.14159265f / kTheta) * (2.0f * 3.14159265f / kPhi);
      for (int j = 0; j != kPhi; j++) {
        const float phi = (float(j) + 0.5f) / float(kPhi) * 2.0f * 3.14159265f;
        const vec3 d = vec3(sinf(theta) * cosf(phi), cosf(theta), sinf(theta) * sinf(phi));
        const vec3 L = skyRadiance(d) * dOmega;
        const float basis[9] = {0.282095f,
                                0.488603f * d.y,
                                0.488603f * d.z,
                                0.488603f * d.x,
                                1.092548f * d.x * d.y,
                                1.092548f * d.y * d.z,
                                0.315392f * (3.0f * d.z * d.z - 1.0f),
                                1.092548f * d.x * d.z,
                                0.546274f * (d.x * d.x - d.y * d.y)};
        for (int k = 0; k != 9; k++) {
          irradianceSH[k] += L * basis[k];
        }
      }
    }
    const float band[9] = {3.14159265f, 2.094395f, 2.094395f, 2.094395f, 0.785398f, 0.785398f, 0.785398f, 0.785398f, 0.785398f};
    for (int k = 0; k != 9; k++) {
      irradianceSH[k] *= band[k];
    }
  }
  static constexpr float kLimbAverage = 0.87f;
};

} // namespace dawn
