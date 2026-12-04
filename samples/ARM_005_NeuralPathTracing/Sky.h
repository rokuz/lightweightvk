/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <optional>

#include "Common.h"
#include "Lights.h"

namespace npt {

constexpr uint32_t kSkyWidth = 1024;
constexpr uint32_t kSkyHeight = 512;

struct SkySettings {
  float elevationDegrees = 0.0f;
  float azimuthDegrees = 0.0f;
  float turbidity = 0.0f;
  float groundAlbedo = 0.0f;

  bool operator==(const SkySettings&) const = default;
};

// spectral Hosek-Wilkie sky evaluated on the GPU and baked into an equirectangular environment map
class PhysicalSky final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx, const ShaderLibrary& shaders);
  // returns true when the sky was rebaked
  bool record(lvk::ICommandBuffer& cmd, const SkySettings& settings, uint64_t cie);

  EnvironmentMap env;
  lvk::Holder<lvk::BufferHandle> state;
  uint64_t stateAddress = 0;

 private:
  lvk::Holder<lvk::BufferHandle> data_;
  uint64_t dataAddress_ = 0;
  lvk::Holder<lvk::ComputePipelineHandle> setup_;
  lvk::Holder<lvk::ComputePipelineHandle> bake_;
  std::optional<SkySettings> applied_;
};

} // namespace npt
