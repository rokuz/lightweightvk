/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include <glm/glm.hpp>

#include "Common.h"

namespace npt {

constexpr size_t kRgbToSpectrumRes = 64;
constexpr size_t kRgbToSpectrumFloats = kRgbToSpectrumRes + 3 * kRgbToSpectrumRes * kRgbToSpectrumRes * kRgbToSpectrumRes * 3;

constexpr double kPlanckianMaxDistance = 0.01;

// RGB to spectrum coefficient table (Jakob and Hanika 2019) optimized on the GPU from the CIE 1931 and D65 tables
class SpectralTables final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx, const ShaderLibrary& shaders);
  void record(lvk::ICommandBuffer& cmd) const;

  lvk::Holder<lvk::BufferHandle> rgbToSpectrum;
  lvk::Holder<lvk::BufferHandle> cie;
  uint64_t cieAddress = 0;
  uint64_t tableAddress = 0;

 private:
  lvk::Holder<lvk::BufferHandle> fineTables_;
  lvk::Holder<lvk::ComputePipelineHandle> tablesPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> optPipe_;
  uint64_t fineAddr_ = 0;
};

[[nodiscard]] float d65Normalization();
[[nodiscard]] double blackbody(double lambdaNm, double temperature);
[[nodiscard]] float blackbodyNormalization(double temperature);
[[nodiscard]] std::optional<float> incandescentTemperature(const glm::vec3& rgb);

} // namespace npt
