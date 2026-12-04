/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Common.h"

#include <algorithm>
#include <cstring>
#include <set>

#include <minilog/minilog.h>

#include "NeuralPathTracingShaders.h"

namespace npt {

namespace {

const char* kRequiredExtensions[] = {
    "GL_EXT_buffer_reference",
    "GL_EXT_buffer_reference_uvec2",
    "GL_EXT_nonuniform_qualifier",
    "GL_EXT_samplerless_texture_functions",
    "GL_EXT_shader_explicit_arithmetic_types_float16",
    "GL_EXT_shader_explicit_arithmetic_types_int64",
};

const char* kOptionalExtensions[] = {
    "GL_EXT_shader_16bit_storage",
    "GL_EXT_shader_explicit_arithmetic_types_int16",
    "GL_EXT_scalar_block_layout",
    "GL_EXT_shader_atomic_int64",
    "GL_EXT_ray_query",
    "GL_KHR_shader_subgroup_basic",
    "GL_KHR_shader_subgroup_ballot",
    "GL_KHR_shader_subgroup_shuffle",
    "GL_KHR_shader_subgroup_arithmetic",
};

const char* kRayQueryOpacityMicromaps =
    "#extension GL_EXT_opacity_micromap_ray_query_mode : require\n"
    "const bool gl_EnableOpacityMicromapEXT = true;\n";

bool gRayTracingPipelines = true;

lvk::PipelineStageFlags stages(lvk::PipelineStageFlags flags) {
  return gRayTracingPipelines ? flags : (flags & ~lvk::PipelineStageBits_RayTracing) | lvk::PipelineStageBits_Compute;
}

bool isRayTracingStage(lvk::ShaderStage stage) {
  return stage == lvk::Stage_RayGen || stage == lvk::Stage_Intersection || stage == lvk::Stage_AnyHit || stage == lvk::Stage_ClosestHit ||
         stage == lvk::Stage_Miss || stage == lvk::Stage_Callable;
}

bool tracesRays(lvk::ShaderStage stage) {
  return stage == lvk::Stage_RayGen || stage == lvk::Stage_ClosestHit || stage == lvk::Stage_Miss;
}

bool isLeadingDirective(const std::string& line) {
  const size_t first = line.find_first_not_of(" \t\r");
  if (first == std::string::npos) {
    return true;
  }
  return line.compare(first, 10, "#extension") == 0 || line.compare(first, 7, "#define") == 0;
}

std::string expandIncludes(const std::string& text, std::set<std::string>& included) {
  std::string result;
  result.reserve(text.size());
  size_t lineStart = 0;
  while (lineStart < text.size()) {
    size_t lineEnd = text.find('\n', lineStart);
    if (lineEnd == std::string::npos) {
      lineEnd = text.size();
    }
    const std::string line = text.substr(lineStart, lineEnd - lineStart);
    lineStart = lineEnd + 1;
    const size_t pos = line.find("#include \"");
    if (pos != std::string::npos && line.find_first_not_of(" \t") == pos) {
      const size_t start = pos + strlen("#include \"");
      const size_t end = line.find('"', start);
      const std::string name = line.substr(start, end - start);
      if (included.insert(name).second) {
        const char* source = getShaderSource(name.c_str());
        if (!source) {
          LLOGW("Cannot find the shader include `%s`\n", name.c_str());
          continue;
        }
        result += expandIncludes(source, included);
      }
      continue;
    }
    result += line;
    result += '\n';
  }
  return result;
}

} // namespace

const char* getShaderSource(const char* fileName) {
  for (const EmbeddedShader& shader : kEmbeddedShaders) {
    if (!strcmp(shader.name, fileName)) {
      return shader.source;
    }
  }
  return nullptr;
}

std::string ShaderLibrary::assembleShader(const char* fileName, lvk::ShaderStage stage, bool rayQueryOpacityMicromaps) const {
  const char* source = getShaderSource(fileName);
  if (!source) {
    LLOGW("Cannot find the shader `%s`\n", fileName);
    return {};
  }
  const bool withOpacityMicromaps = opacityMicromaps_ && rayQueryOpacityMicromaps;
  const std::string text = std::string(withOpacityMicromaps ? kRayQueryOpacityMicromaps : "") + source;

  // `#extension` and `#define` lines at the top stay in front of the declarations below
  size_t bodyStart = 0;
  while (bodyStart < text.size()) {
    size_t lineEnd = text.find('\n', bodyStart);
    if (lineEnd == std::string::npos) {
      lineEnd = text.size();
    }
    if (!isLeadingDirective(text.substr(bodyStart, lineEnd - bodyStart))) {
      break;
    }
    bodyStart = lineEnd + 1;
  }
  bodyStart = std::min(bodyStart, text.size());

  std::string out = "#version 460\n";
  for (const char* ext : kRequiredExtensions) {
    out += std::string("#extension ") + ext + " : require\n";
  }
  for (const char* ext : kOptionalExtensions) {
    out += std::string("#extension ") + ext + " : enable\n";
  }
  if (isRayTracingStage(stage)) {
    out += "#extension GL_EXT_ray_tracing : require\n";
  }
  if (opacityMicromaps_) {
    out += "#extension GL_EXT_opacity_micromap_ray_query_mode : enable\n";
  }
  out += text.substr(0, bodyStart);
  out += '\n';
  out += getShaderSource("bindless.glsl");
  out += getShaderSource("ray_query.glsl");
  if (tracesRays(stage)) {
    out += getShaderSource("ray_pipeline.glsl");
  }
  std::set<std::string> included;
  out += expandIncludes(text.substr(bodyStart), included);
  return out;
}

lvk::Holder<lvk::ShaderModuleHandle> ShaderLibrary::createModule(const char* fileName,
                                                                 lvk::ShaderStage stage,
                                                                 const char* debugName,
                                                                 bool rayQueryOpacityMicromaps) const {
  const std::string code = assembleShader(fileName, stage, rayQueryOpacityMicromaps);
  if (code.empty()) {
    return {};
  }
  // like rvk, the SPIR-V is not optimized: dead member elimination would shrink push constant blocks below the structs pushed
  lvk::ShaderModuleDesc desc(code.c_str(), stage, debugName);
  desc.optimizeSPIRV = false;
  return ctx_->createShaderModule(desc);
}

lvk::Holder<lvk::ComputePipelineHandle> ShaderLibrary::createCompute(const char* fileName,
                                                                     const char* debugName,
                                                                     bool rayQueryOpacityMicromaps) const {
  lvk::Holder<lvk::ShaderModuleHandle> module = createModule(fileName, lvk::Stage_Comp, debugName, rayQueryOpacityMicromaps);
  if (!module.valid()) {
    return {};
  }
  lvk::Holder<lvk::ComputePipelineHandle> pipeline = ctx_->createComputePipeline({.smComp = module, .debugName = debugName});
  computeModules_.push_back(std::move(module));
  return pipeline;
}

lvk::Holder<lvk::BufferHandle> createStorageBuffer(lvk::IContext* ctx,
                                                   size_t size,
                                                   const void* data,
                                                   const char* debugName,
                                                   lvk::BufferUsageFlags extraUsage) {
  return ctx->createBuffer({
      .usage = static_cast<lvk::BufferUsageFlags>(lvk::BufferUsageBits_Storage | extraUsage),
      .storage = lvk::StorageType_Device,
      .size = std::max<size_t>(size, 16),
      .data = data,
      .debugName = debugName,
  });
}

bool downloadBuffer(lvk::IContext* ctx, lvk::BufferHandle buffer, void* data, size_t size, size_t offset) {
  lvk::Holder<lvk::BufferHandle> staging = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = size,
      .debugName = "Buffer: download staging",
  });
  if (!staging.valid()) {
    return false;
  }
  lvk::ICommandBuffer& cmd = ctx->acquireCommandBuffer();
  cmd.cmdBarrier({
      .srcStages = lvk::PipelineStageBits_AllCommands,
      .srcAccess = lvk::AccessBits_ShaderWrite | lvk::AccessBits_TransferWrite,
      .dstStages = lvk::PipelineStageBits_Transfer,
      .dstAccess = lvk::AccessBits_TransferRead,
  });
  cmd.cmdCopyBuffer(buffer, staging, offset, 0, size);
  cmd.cmdBarrier({
      .srcStages = lvk::PipelineStageBits_Transfer,
      .srcAccess = lvk::AccessBits_TransferWrite,
      .dstStages = lvk::PipelineStageBits_Host,
      .dstAccess = lvk::AccessBits_HostRead,
  });
  ctx->wait(ctx->submit(cmd));
  return ctx->download(staging, data, size, 0).isOk();
}

void setRayTracingPipelinesEnabled(bool enabled) {
  gRayTracingPipelines = enabled;
}

bool rayTracingPipelinesEnabled() {
  return gRayTracingPipelines;
}

lvk::ShaderStage traceStage() {
  return gRayTracingPipelines ? lvk::Stage_RayGen : lvk::Stage_Comp;
}

void barrierComputeToCompute(lvk::ICommandBuffer& cmd) {
  cmd.cmdBarrier({
      .srcStages = stages(lvk::PipelineStageBits_Compute),
      .srcAccess = lvk::AccessBits_ShaderWrite,
      .dstStages = stages(lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_DrawIndirect),
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite | lvk::AccessBits_IndirectRead,
  });
}

void barrierComputeToAll(lvk::ICommandBuffer& cmd) {
  cmd.cmdBarrier({
      .srcStages = stages(lvk::PipelineStageBits_Compute),
      .srcAccess = lvk::AccessBits_ShaderWrite,
      .dstStages = stages(lvk::PipelineStageBits_AllCommands),
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite | lvk::AccessBits_IndirectRead,
  });
}

void barrierComputeToRayTracing(lvk::ICommandBuffer& cmd) {
  cmd.cmdBarrier({
      .srcStages = stages(lvk::PipelineStageBits_Compute),
      .srcAccess = lvk::AccessBits_ShaderWrite,
      .dstStages = stages(lvk::PipelineStageBits_RayTracing | lvk::PipelineStageBits_DrawIndirect),
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite | lvk::AccessBits_IndirectRead,
  });
}

void barrierRayTracingToCompute(lvk::ICommandBuffer& cmd) {
  cmd.cmdBarrier({
      .srcStages = stages(lvk::PipelineStageBits_RayTracing),
      .srcAccess = lvk::AccessBits_ShaderWrite,
      .dstStages = stages(lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_RayTracing | lvk::PipelineStageBits_DrawIndirect),
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite | lvk::AccessBits_IndirectRead,
  });
}

void barrierShadersToTransfer(lvk::ICommandBuffer& cmd) {
  cmd.cmdBarrier({
      .srcStages = stages(lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_RayTracing | lvk::PipelineStageBits_DrawIndirect),
      .srcAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite | lvk::AccessBits_IndirectRead,
      .dstStages = stages(lvk::PipelineStageBits_Transfer),
      .dstAccess = lvk::AccessBits_TransferWrite,
  });
}

void barrierTransferToShaders(lvk::ICommandBuffer& cmd) {
  cmd.cmdBarrier({
      .srcStages = stages(lvk::PipelineStageBits_Transfer),
      .srcAccess = lvk::AccessBits_TransferWrite,
      .dstStages = stages(lvk::PipelineStageBits_Compute | lvk::PipelineStageBits_RayTracing),
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite,
  });
}

} // namespace npt
