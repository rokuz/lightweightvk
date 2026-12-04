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
#include <string>
#include <vector>

#include <lvk/LVK.h>

namespace npt {

constexpr size_t kWholeSize = ~size_t(0);

constexpr uint32_t divUp(uint32_t value, uint32_t divisor) {
  return (value + divisor - 1) / divisor;
}

// GLSL sources of `shaders/` embedded at build time; `assembleShader()` prepends the bindless and ray tracing declarations
// that the shaders expect and expands their `#include` directives
const char* getShaderSource(const char* fileName);

class ShaderLibrary final {
 public:
  ShaderLibrary(lvk::IContext* ctx, bool opacityMicromaps) : ctx_(ctx), opacityMicromaps_(opacityMicromaps) {}

  [[nodiscard]] std::string assembleShader(const char* fileName, lvk::ShaderStage stage, bool rayQueryOpacityMicromaps) const;
  [[nodiscard]] lvk::Holder<lvk::ShaderModuleHandle> createModule(const char* fileName,
                                                                  lvk::ShaderStage stage,
                                                                  const char* debugName,
                                                                  bool rayQueryOpacityMicromaps = false) const;
  // compute shaders that trace with ray queries pass `rayQueryOpacityMicromaps` so their queries see the opacity micromaps
  [[nodiscard]] lvk::Holder<lvk::ComputePipelineHandle> createCompute(const char* fileName,
                                                                      const char* debugName,
                                                                      bool rayQueryOpacityMicromaps = false) const;

  [[nodiscard]] bool opacityMicromaps() const {
    return opacityMicromaps_;
  }

 private:
  lvk::IContext* ctx_ = nullptr;
  bool opacityMicromaps_ = false;
  // lvk creates compute pipelines lazily from their shader modules, so the modules live as long as the library
  mutable std::vector<lvk::Holder<lvk::ShaderModuleHandle>> computeModules_;
};

[[nodiscard]] lvk::Holder<lvk::BufferHandle> createStorageBuffer(lvk::IContext* ctx,
                                                                 size_t size,
                                                                 const void* data,
                                                                 const char* debugName,
                                                                 lvk::BufferUsageFlags extraUsage = 0);

// without ray tracing pipelines the barriers below leave out `PipelineStageBits_RayTracing`, which such devices do not support
void setRayTracingPipelinesEnabled(bool enabled);
[[nodiscard]] bool rayTracingPipelinesEnabled();
// the stage the ray tracing waves run in: `Stage_RayGen` or, with ray queries, `Stage_Comp`
[[nodiscard]] lvk::ShaderStage traceStage();

// copies a range of a device-local buffer into `data` through a host-visible staging buffer; waits for the GPU
bool downloadBuffer(lvk::IContext* ctx, lvk::BufferHandle buffer, void* data, size_t size, size_t offset);

void barrierComputeToCompute(lvk::ICommandBuffer& cmd);
void barrierComputeToAll(lvk::ICommandBuffer& cmd);
void barrierComputeToRayTracing(lvk::ICommandBuffer& cmd);
void barrierRayTracingToCompute(lvk::ICommandBuffer& cmd);
void barrierShadersToTransfer(lvk::ICommandBuffer& cmd);
void barrierTransferToShaders(lvk::ICommandBuffer& cmd);

} // namespace npt
