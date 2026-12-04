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

#include <lvk/LVK.h>

#include "Common.h"
#include "Lights.h"

namespace npt {

// a GPU-built BVH over the emissive triangles (Morton order, bitonic sort, bottom-up reduction)
class LightTree final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx, const ShaderLibrary& shaders, const std::vector<uint32_t>& lights, uint32_t numTriangles);
  void record(lvk::ICommandBuffer& cmd, const SceneGeometry& geometry, uint32_t linearSampler) const;

  uint32_t count = 0;
  uint32_t size = 0;
  uint64_t nodesAddress = 0;
  uint64_t leafOfAddress = 0;

 private:
  lvk::Holder<lvk::BufferHandle> lights_;
  lvk::Holder<lvk::BufferHandle> leaves_;
  lvk::Holder<lvk::BufferHandle> keys_;
  lvk::Holder<lvk::BufferHandle> nodes_;
  lvk::Holder<lvk::BufferHandle> leafOf_;
  lvk::Holder<lvk::BufferHandle> bounds_;
  uint64_t lightsAddress_ = 0;
  uint64_t leavesAddress_ = 0;
  uint64_t keysAddress_ = 0;
  uint64_t boundsAddress_ = 0;
  lvk::Holder<lvk::ComputePipelineHandle> leavesPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> mortonPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> bitonicPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> treeLeavesPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> reducePipe_;
};

} // namespace npt
