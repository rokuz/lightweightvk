/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Spectral.h"

#include <cmath>
#include <vector>

#include <minilog/minilog.h>

#include "SpectraData.h"

namespace npt {

namespace {

constexpr size_t kCieFineSamples = 283;

struct TwoBuffersPush {
  uint64_t a = 0;
  uint64_t b = 0;
};
static_assert(sizeof(TwoBuffersPush) == 16);

double cieLambda(uint32_t i) {
  return double(kCieLambdaMin) + 5.0 * double(i);
}

glm::dvec3 blackbodyXyz(double temperature) {
  glm::dvec3 xyz(0.0);
  for (uint32_t i = 0; i != kCieSamples; i++) {
    const double b = blackbody(cieLambda(i), temperature);
    xyz.x += b * kCieX[i];
    xyz.y += b * kCieY[i];
    xyz.z += b * kCieZ[i];
  }
  return xyz * 5.0;
}

} // namespace

bool SpectralTables::init(lvk::IContext* ctx, const ShaderLibrary& shaders) {
  std::vector<float> cieData;
  cieData.reserve(4 * kCieSamples);
  for (const double* table : {kCieX, kCieY, kCieZ, kCieD65}) {
    for (uint32_t i = 0; i != kCieSamples; i++) {
      cieData.push_back(float(table[i]));
    }
  }
  cie = createStorageBuffer(ctx, cieData.size() * sizeof(float), cieData.data(), "Buffer: CIE 1931 and D65");
  fineTables_ = createStorageBuffer(ctx, (4 * kCieFineSamples + 3) * sizeof(float), nullptr, "Buffer: RGB to spectrum quadrature");
  rgbToSpectrum = createStorageBuffer(ctx, kRgbToSpectrumFloats * sizeof(float), nullptr, "Buffer: RGB to spectrum table");
  if (!cie.valid() || !fineTables_.valid() || !rgbToSpectrum.valid()) {
    LLOGW("SpectralTables: cannot create buffers\n");
    return false;
  }

  tablesPipe_ = shaders.createCompute("rgb2spec_tables.comp", "restir: rgb2spec tables");
  optPipe_ = shaders.createCompute("rgb2spec_opt.comp", "restir: rgb2spec optimize");
  if (!tablesPipe_.valid() || !optPipe_.valid()) {
    LLOGW("SpectralTables: cannot create compute pipelines\n");
    return false;
  }

  cieAddress = ctx->gpuAddress(cie);
  fineAddr_ = ctx->gpuAddress(fineTables_);
  tableAddress = ctx->gpuAddress(rgbToSpectrum);
  return true;
}

void SpectralTables::record(lvk::ICommandBuffer& cmd) const {
  cmd.cmdBindComputePipeline(tablesPipe_);
  cmd.cmdPushConstants(TwoBuffersPush{.a = cieAddress, .b = fineAddr_});
  cmd.cmdDispatch({1, 1, 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(optPipe_);
  cmd.cmdPushConstants(TwoBuffersPush{.a = fineAddr_, .b = tableAddress});
  const uint32_t threads = uint32_t(3 * kRgbToSpectrumRes * kRgbToSpectrumRes);
  cmd.cmdDispatch({divUp(threads, 64), 1, 1});
  barrierComputeToAll(cmd);
}

float d65Normalization() {
  double sum = 0.0;
  for (uint32_t i = 0; i != kCieSamples; i++) {
    sum += kCieD65[i] * kCieY[i];
  }
  sum *= 5.0;
  return sum > 0.0 ? float(kCieYIntegral / sum) : 1.0f;
}

double blackbody(double lambdaNm, double temperature) {
  constexpr double c = 299792458.0;
  constexpr double h = 6.62606957e-34;
  constexpr double kb = 1.3806488e-23;
  const double l = lambdaNm * 1.0e-9;
  const double x = h * c / (l * kb * temperature);
  if (x > 700.0) {
    return 0.0;
  }
  return 2.0 * h * c * c / (std::pow(l, 5) * std::expm1(x)) * 1.0e-12;
}

float blackbodyNormalization(double temperature) {
  const double y = blackbodyXyz(temperature).y;
  return y > 0.0 ? float(kCieYIntegral / y) : 0.0f;
}

std::optional<float> incandescentTemperature(const glm::vec3& rgb) {
  const double r = rgb.x;
  const double g = rgb.y;
  const double b = rgb.z;
  const double x = 0.412453 * r + 0.357580 * g + 0.180423 * b;
  const double y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
  const double z = 0.019334 * r + 0.119193 * g + 0.950227 * b;
  const double sum = x + y + z;
  if (std::isnan(sum) || sum <= 0.0) {
    return std::nullopt;
  }
  const double cx = x / sum;
  const double cy = y / sum;
  const double n = (cx - 0.3320) / (0.1858 - cy);
  const double cct = 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33;
  if (!(cct >= 1000.0 && cct <= 10000.0)) {
    return std::nullopt;
  }
  const glm::dvec3 bb = blackbodyXyz(cct);
  const double bsum = bb.x + bb.y + bb.z;
  const double dx = bb.x / bsum - cx;
  const double dy = bb.y / bsum - cy;
  const double distance = std::sqrt(dx * dx + dy * dy);
  if (distance <= kPlanckianMaxDistance) {
    return float(cct);
  }
  return std::nullopt;
}

} // namespace npt
