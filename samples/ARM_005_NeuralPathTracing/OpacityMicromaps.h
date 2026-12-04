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

#include <lvk/LVK.h>

#include "Common.h"
#include "Lights.h"

namespace npt {

constexpr uint32_t kOmmSubdivisionLevel = 4;
constexpr uint64_t kOmmBytesPerTriangle = 64;

// bakes 4-state opacity micromaps of the alpha-tested triangles from their alpha textures on the GPU (`omm_bake.comp`)
class OpacityBake final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx,
                          const ShaderLibrary& shaders,
                          const SceneGeometry& geometry,
                          uint32_t firstTriangle,
                          uint32_t numTriangles);
  void record(lvk::ICommandBuffer& cmd) const;

  lvk::Holder<lvk::BufferHandle> data;
  lvk::Holder<lvk::BufferHandle> triangles;
  lvk::Holder<lvk::BufferHandle> indices; // one `int32_t` per scene triangle
  uint32_t numTriangles = 0;

 private:
  struct BakePush {
    uint64_t vertices = 0;
    uint64_t indices = 0;
    uint64_t materials = 0;
    uint64_t data = 0;
    uint64_t triangles = 0;
    uint64_t ommIndices = 0;
    uint64_t params = 0;
    uint32_t firstTriangle = 0;
    uint32_t numTriangles = 0;
    uint32_t groupsX = 0;
    uint32_t pad = 0;
  };
  static_assert(sizeof(BakePush) == 72);

  lvk::Holder<lvk::ComputePipelineHandle> pipeline_;
  BakePush push_;
};

class OpacityMicromaps final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx,
                          const ShaderLibrary& shaders,
                          const SceneGeometry& geometry,
                          uint32_t firstTriangle,
                          uint32_t numTriangles);

  // Rust `record_rebake()` bakes and rebuilds `micromap` in one command buffer. LightweightVK cannot rebuild an acceleration
  // structure inside a command buffer, so it is split: recordBake() records the bake and the barrier to the acceleration
  // structure builds, and rebuildMicromap() recreates `micromap` from the baked data once that command buffer is submitted
  // (createAccelerationStructure() builds on the same queue and waits for it).
  void recordBake(lvk::ICommandBuffer& cmd) const;
  [[nodiscard]] bool rebuildMicromap(lvk::IContext* ctx);

  OpacityBake bake;
  lvk::Holder<lvk::AccelStructHandle> micromap;
  lvk::OpacityMicromapUsage usage[1] = {};
};

} // namespace npt
