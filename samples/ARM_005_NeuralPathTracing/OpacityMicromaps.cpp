/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "OpacityMicromaps.h"

#include <algorithm>
#include <vector>

#include <minilog/minilog.h>

namespace npt {

namespace {

constexpr uint32_t kMaxGroupsX = 32768;

lvk::Holder<lvk::AccelStructHandle> createMicromap(lvk::IContext* ctx, const OpacityBake& bake, const lvk::OpacityMicromapUsage* usage) {
  return ctx->createAccelerationStructure({
      .type = lvk::AccelStructType_OpacityMicromap,
      .micromapData = bake.data,
      .micromapTriangles = bake.triangles,
      .micromapUsageCounts = usage,
      .micromapNumUsageCounts = 1,
      .buildFlags = lvk::AccelStructBuildFlagBits_PreferFastTrace,
      .debugName = "restir: opacity micromap",
  });
}

} // namespace

bool OpacityBake::init(lvk::IContext* ctx,
                       const ShaderLibrary& shaders,
                       const SceneGeometry& geometry,
                       uint32_t firstTriangle,
                       uint32_t numTri) {
  auto buffer = [ctx](uint64_t size, const void* contents, const char* name) {
    return ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
        .storage = lvk::StorageType_Device,
        .size = std::max<uint64_t>(size, 4),
        .data = contents,
        .debugName = name,
    });
  };
  data = buffer(uint64_t(numTri) * kOmmBytesPerTriangle, nullptr, "Buffer: opacity micromap data");

  std::vector<lvk::OpacityMicromapTriangle> layout(std::max(numTri, 1u));
  for (uint32_t i = 0; i != layout.size(); i++) {
    const uint64_t offset = uint64_t(i) * kOmmBytesPerTriangle;
    layout[i] = lvk::OpacityMicromapTriangle{
        .dataOffset = offset > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(offset),
        .subdivisionLevel = static_cast<uint16_t>(kOmmSubdivisionLevel),
        .format = lvk::OpacityMicromapFormat_4State,
    };
  }
  triangles = buffer(layout.size() * sizeof(lvk::OpacityMicromapTriangle), layout.data(), "Buffer: opacity micromap triangles");

  const std::vector<int32_t> unknown(std::max(geometry.numTriangles, 1u), lvk::OpacityMicromapSpecialIndex_FullyUnknownOpaque);
  indices = buffer(unknown.size() * sizeof(int32_t), unknown.data(), "Buffer: opacity micromap indices");
  if (!data.valid() || !triangles.valid() || !indices.valid()) {
    LLOGW("Cannot create the opacity micromap buffers\n");
    return false;
  }

  numTriangles = numTri;
  push_ = BakePush{
      .vertices = geometry.vertices,
      .indices = geometry.indices,
      .materials = geometry.materials,
      .data = ctx->gpuAddress(data),
      .triangles = ctx->gpuAddress(triangles),
      .ommIndices = ctx->gpuAddress(indices),
      .params = geometry.params,
      .firstTriangle = firstTriangle,
      .numTriangles = numTri,
      .groupsX = std::clamp(numTri, 1u, kMaxGroupsX),
  };
  pipeline_ = shaders.createCompute("omm_bake.comp", "restir: opacity micromap bake");
  return pipeline_.valid();
}

void OpacityBake::record(lvk::ICommandBuffer& cmd) const {
  if (!numTriangles) {
    return;
  }
  cmd.cmdBindComputePipeline(pipeline_);
  cmd.cmdPushConstants(push_);
  cmd.cmdDispatch({push_.groupsX, divUp(numTriangles, push_.groupsX), 1});
}

bool OpacityMicromaps::init(lvk::IContext* ctx,
                            const ShaderLibrary& shaders,
                            const SceneGeometry& geometry,
                            uint32_t firstTriangle,
                            uint32_t numTri) {
  if (!bake.init(ctx, shaders, geometry, firstTriangle, numTri)) {
    return false;
  }
  usage[0] = lvk::OpacityMicromapUsage{
      .count = numTri,
      .subdivisionLevel = kOmmSubdivisionLevel,
      .format = lvk::OpacityMicromapFormat_4State,
  };
  // as in Rust, the first build sees unbaked data; GpuScene bakes and rebuilds before the first trace
  micromap = createMicromap(ctx, bake, usage);
  if (!micromap.valid()) {
    LLOGW("Cannot create the opacity micromap\n");
    return false;
  }
  return true;
}

void OpacityMicromaps::recordBake(lvk::ICommandBuffer& cmd) const {
  bake.record(cmd);
  cmd.cmdBarrier({
      .srcStages = lvk::PipelineStageBits_Compute,
      .srcAccess = lvk::AccessBits_ShaderWrite,
      .dstStages = lvk::PipelineStageBits_AccelStructBuild,
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_AccelStructRead,
  });
}

bool OpacityMicromaps::rebuildMicromap(lvk::IContext* ctx) {
  lvk::Holder<lvk::AccelStructHandle> rebuilt = createMicromap(ctx, bake, usage);
  if (!rebuilt.valid()) {
    LLOGW("Cannot rebuild the opacity micromap\n");
    return false;
  }
  micromap = std::move(rebuilt);
  return true;
}

} // namespace npt
