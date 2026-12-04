/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "LightTree.h"

#include <algorithm>
#include <bit>

#include <minilog/minilog.h>

namespace npt {

namespace {

constexpr uint64_t kNodeSize = 64;
constexpr uint32_t kGroup = 256;

struct LeavesPush {
  uint64_t vertices = 0;
  uint64_t indices = 0;
  uint64_t materials = 0;
  uint64_t params = 0;
  uint64_t lights = 0;
  uint64_t leaves = 0;
  uint64_t bounds = 0;
  uint32_t count = 0;
  float sceneScale = 0.0f;
  uint32_t linearSampler = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(LeavesPush) == 72);

struct MortonPush {
  uint64_t leaves = 0;
  uint64_t bounds = 0;
  uint64_t keys = 0;
  uint32_t count = 0;
  uint32_t size = 0;
};

static_assert(sizeof(MortonPush) == 32);

struct BitonicPush {
  uint64_t keys = 0;
  uint32_t j = 0;
  uint32_t k = 0;
  uint32_t size = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(BitonicPush) == 24);

struct TreeLeavesPush {
  uint64_t leaves = 0;
  uint64_t keys = 0;
  uint64_t nodes = 0;
  uint64_t lights = 0;
  uint64_t leafOf = 0;
  uint32_t size = 0;
  uint32_t count = 0;
};

static_assert(sizeof(TreeLeavesPush) == 48);

struct ReducePush {
  uint64_t nodes = 0;
  uint32_t first = 0;
  uint32_t count = 0;
};

static_assert(sizeof(ReducePush) == 16);

} // namespace

bool LightTree::init(lvk::IContext* ctx, const ShaderLibrary& shaders, const std::vector<uint32_t>& lights, uint32_t numTriangles) {
  if (lights.size() > UINT32_MAX) {
    LLOGW("Too many emissive triangles\n");
    return false;
  }
  count = static_cast<uint32_t>(lights.size());
  size = std::bit_ceil(std::max(count, 1u));
  auto buffer = [ctx](uint64_t bytes, const char* name) { return createStorageBuffer(ctx, std::max<uint64_t>(bytes, 16), nullptr, name); };
  const uint32_t noLights = 0;
  lights_ = createStorageBuffer(ctx,
                                lights.empty() ? sizeof(uint32_t) : lights.size() * sizeof(uint32_t),
                                lights.empty() ? &noLights : lights.data(),
                                "Buffer: emissive triangles");
  leaves_ = buffer(uint64_t(std::max(count, 1u)) * kNodeSize, "Buffer: light leaves");
  keys_ = buffer(uint64_t(size) * 8, "Buffer: light sort keys");
  nodes_ = buffer(uint64_t(size) * 2 * kNodeSize, "Buffer: light BVH");
  leafOf_ = buffer(uint64_t(std::max(numTriangles, 1u)) * 4, "Buffer: light BVH leaf of triangle");
  bounds_ = buffer(32, "Buffer: light centroid bounds");
  if (!lights_.valid() || !leaves_.valid() || !keys_.valid() || !nodes_.valid() || !leafOf_.valid() || !bounds_.valid()) {
    LLOGW("Cannot create the light tree buffers\n");
    return false;
  }
  nodesAddress = ctx->gpuAddress(nodes_);
  leafOfAddress = ctx->gpuAddress(leafOf_);
  lightsAddress_ = ctx->gpuAddress(lights_);
  leavesAddress_ = ctx->gpuAddress(leaves_);
  keysAddress_ = ctx->gpuAddress(keys_);
  boundsAddress_ = ctx->gpuAddress(bounds_);
  leavesPipe_ = shaders.createCompute("light_leaves.comp", "restir: light leaves");
  mortonPipe_ = shaders.createCompute("light_morton.comp", "restir: light morton");
  bitonicPipe_ = shaders.createCompute("bitonic.comp", "restir: bitonic sort");
  treeLeavesPipe_ = shaders.createCompute("light_tree_leaves.comp", "restir: light tree leaves");
  reducePipe_ = shaders.createCompute("light_tree_reduce.comp", "restir: light tree reduce");
  return leavesPipe_.valid() && mortonPipe_.valid() && bitonicPipe_.valid() && treeLeavesPipe_.valid() && reducePipe_.valid();
}

void LightTree::record(lvk::ICommandBuffer& cmd, const SceneGeometry& geometry, uint32_t linearSampler) const {
  if (!count) {
    return;
  }
  cmd.cmdFillBuffer(bounds_, 0, 12, UINT32_MAX);
  cmd.cmdFillBuffer(bounds_, 12, 12, 0);
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(leavesPipe_);
  const LeavesPush leavesPush = {
      .vertices = geometry.vertices,
      .indices = geometry.indices,
      .materials = geometry.materials,
      .params = geometry.params,
      .lights = lightsAddress_,
      .leaves = leavesAddress_,
      .bounds = boundsAddress_,
      .count = count,
      .sceneScale = geometry.sceneScale,
      .linearSampler = linearSampler,
  };
  cmd.cmdPushConstants(leavesPush);
  cmd.cmdDispatch({divUp(count, kGroup), 1, 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(mortonPipe_);
  const MortonPush mortonPush = {
      .leaves = leavesAddress_,
      .bounds = boundsAddress_,
      .keys = keysAddress_,
      .count = count,
      .size = size,
  };
  cmd.cmdPushConstants(mortonPush);
  cmd.cmdDispatch({divUp(size, kGroup), 1, 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(bitonicPipe_);
  for (uint32_t k = 2; k <= size; k *= 2) {
    for (uint32_t j = k / 2; j > 0; j /= 2) {
      const BitonicPush push = {
          .keys = keysAddress_,
          .j = j,
          .k = k,
          .size = size,
      };
      cmd.cmdPushConstants(push);
      cmd.cmdDispatch({divUp(size, kGroup), 1, 1});
      barrierComputeToCompute(cmd);
    }
  }
  cmd.cmdBindComputePipeline(treeLeavesPipe_);
  const TreeLeavesPush treeLeavesPush = {
      .leaves = leavesAddress_,
      .keys = keysAddress_,
      .nodes = nodesAddress,
      .lights = lightsAddress_,
      .leafOf = leafOfAddress,
      .size = size,
      .count = count,
  };
  cmd.cmdPushConstants(treeLeavesPush);
  cmd.cmdDispatch({divUp(size, kGroup), 1, 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(reducePipe_);
  for (uint32_t first = size / 2; first > 0; first /= 2) {
    const ReducePush push = {
        .nodes = nodesAddress,
        .first = first,
        .count = first,
    };
    cmd.cmdPushConstants(push);
    cmd.cmdDispatch({divUp(first, kGroup), 1, 1});
    barrierComputeToCompute(cmd);
  }
  barrierComputeToAll(cmd);
}

} // namespace npt
