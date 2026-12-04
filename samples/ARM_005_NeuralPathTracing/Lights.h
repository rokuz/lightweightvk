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
#include <vector>

#include <glm/glm.hpp>
#include <lvk/LVK.h>

#include "Common.h"

namespace npt {

// `LightStats` in `shaders/common.glsl`
struct LightStats {
  uint32_t count = 0;
  uint32_t args[3] = {};
  float totalPower = 0.0f;
  uint32_t blocks = 0;
  uint32_t pad[2] = {};
};

static_assert(sizeof(LightStats) == 32);

// `MaterialParams` in `shaders/common.glsl`
struct MaterialParams {
  float emission[4] = {};
  float ior = 0.0f;
  float dissolve = 0.0f;
  uint32_t flags = 0;
  float alpha = 0.0f;
  float transmission[4] = {};
  float emissionSpectrum[4] = {};
  uint32_t model = 0;
  float coatAlpha = 0.0f;
  float conductorAlpha = 0.0f;
  float padding = 0.0f;
  float conductorF0[4] = {};
  float coat[4] = {};
};

static_assert(sizeof(MaterialParams) == 112);

// in-place inclusive prefix sum of floats over a chain of block sums
class PrefixSum final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx, const ShaderLibrary& shaders, uint32_t maxCount);
  void record(lvk::ICommandBuffer& cmd, uint64_t data, uint32_t count) const;

 private:
  struct Level {
    uint64_t address = 0;
    lvk::Holder<lvk::BufferHandle> sums;
  };
  lvk::Holder<lvk::ComputePipelineHandle> block_;
  lvk::Holder<lvk::ComputePipelineHandle> add_;
  std::vector<Level> levels_;
};

struct SceneGeometry {
  uint64_t vertices = 0;
  uint64_t indices = 0;
  uint64_t materials = 0;
  uint64_t params = 0;
  uint32_t numTriangles = 0;
  float sceneScale = 1.0f;
};

// the emitted power of each triangle turned into a normalized CDF
class EmissiveLights final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx, const ShaderLibrary& shaders, uint32_t numTriangles);
  void record(lvk::ICommandBuffer& cmd, const SceneGeometry& geometry, uint32_t linearSampler) const;

  lvk::Holder<lvk::BufferHandle> cdf;
  lvk::Holder<lvk::BufferHandle> stats;
  uint64_t cdfAddress = 0;
  uint64_t statsAddress = 0;

 private:
  PrefixSum scan_;
  lvk::Holder<lvk::ComputePipelineHandle> emissive_;
  lvk::Holder<lvk::ComputePipelineHandle> total_;
  lvk::Holder<lvk::ComputePipelineHandle> normalize_;
};

// importance pyramids of an equirectangular environment texture
class EnvironmentMap final {
 public:
  // creates an RGBA32F texture from `rgb`
  [[nodiscard]] bool init(lvk::IContext* ctx,
                          const ShaderLibrary& shaders,
                          uint32_t width,
                          uint32_t height,
                          const std::vector<glm::vec3>& rgb);
  [[nodiscard]] bool initFromTexture(lvk::IContext* ctx,
                                     const ShaderLibrary& shaders,
                                     lvk::Holder<lvk::TextureHandle>&& texture,
                                     uint32_t width,
                                     uint32_t height);
  void record(lvk::ICommandBuffer& cmd) const;

  lvk::Holder<lvk::TextureHandle> texture;
  lvk::Holder<lvk::BufferHandle> info;
  uint64_t infoAddress = 0;
  lvk::Holder<lvk::BufferHandle> full;
  lvk::Holder<lvk::BufferHandle> compensated;
  uint32_t base[2] = {};
  uint64_t fullAddress = 0;
  uint64_t compensatedAddress = 0;

 private:
  void reduceAll(lvk::ICommandBuffer& cmd, uint64_t pyramid) const;

 private:
  uint32_t size_[2] = {};
  uint32_t levels_ = 0;
  lvk::Holder<lvk::ComputePipelineHandle> build_;
  lvk::Holder<lvk::ComputePipelineHandle> reduce_;
  lvk::Holder<lvk::ComputePipelineHandle> compensate_;
  lvk::Holder<lvk::ComputePipelineHandle> illuminance_;
};

} // namespace npt
