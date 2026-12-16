/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "LightGrid.h"

#include <string>

namespace dawn {

const char* kCodeHitPush = R"(
layout(push_constant) uniform PushConstants {
  SCENE_REFS
} pc;
)";

const char* kCodeClosestHit = R"(
layout(location = 0) rayPayloadInEXT RayHit g_RayHit;
hitAttributeEXT vec2 g_Barycentrics;

void main() {
  uint triangle = uint(gl_InstanceCustomIndexEXT + gl_PrimitiveID);
  g_RayHit = RayHit(triangle, gl_HitTEXT, g_Barycentrics, triangleAlbedo(triangle, g_Barycentrics));
}
)";

const char* kCodeAnyHit = R"(
hitAttributeEXT vec2 g_Barycentrics;

void main() {
  if (!isOpaqueAt(uint(gl_InstanceCustomIndexEXT + gl_PrimitiveID), g_Barycentrics)) {
    ignoreIntersectionEXT;
  }
}
)";

const char* kCodeMiss = R"(
layout(location = 0) rayPayloadInEXT RayHit g_RayHit;

void main() {
  g_RayHit = RayHit(0u, -1.0, vec2(0.0), vec3(0.0));
}
)";

class SceneRayTracing {
 public:
  bool create(lvk::IContext* ctx, const LightGrid& grid, bool isAllowed) {
    if (!isAllowed || !ctx->supportsRayTracingPipeline()) {
      return true;
    }
    const std::string prefix = grid.getShaderPrefix(ShaderPrefix_RayTracing) + kCodeHitPush;
    const std::string hit = prefix + "#define RAY_TRACING_HIT\n" + kCodeTraceGLSL;
    closestHit_ = ctx->createShaderModule({(hit + kCodeClosestHit).c_str(), lvk::Stage_ClosestHit, "Shader Module: scene (closest hit)"});
    anyHit_ = ctx->createShaderModule({(hit + kCodeAnyHit).c_str(), lvk::Stage_AnyHit, "Shader Module: scene (any hit)"});
    std::string(
        "#version 460\n#extension GL_EXT_ray_tracing : require\nstruct RayHit { uint triangle; float t; vec2 bc; vec3 albedo; };\n") +
        kCodeMiss;
    miss_ = ctx->createShaderModule({(hit + kCodeMiss).c_str(), lvk::Stage_Miss, "Shader Module: scene (miss)"});
    isAvailable_ = closestHit_.valid() && anyHit_.valid() && miss_.valid();
    return isAvailable_;
  }

  bool isAvailable() const {
    return isAvailable_;
  }

  lvk::Holder<lvk::RayTracingPipelineHandle> createPipeline(lvk::IContext* ctx,
                                                            const std::string& rayGen,
                                                            lvk::Holder<lvk::ShaderModuleHandle>& outModule,
                                                            const char* debugName) const {
    outModule = ctx->createShaderModule({rayGen.c_str(), lvk::Stage_RayGen, debugName});
    lvk::ShaderModuleHandle rayGens[] = {outModule};
    lvk::ShaderModuleHandle misses[] = {miss_};
    lvk::RayTracingHitGroupDesc hitGroups[] = {{.smClosestHit = closestHit_, .smAnyHit = anyHit_}};
    return ctx->createRayTracingPipeline({
        .smRayGen = {rayGens, 1},
        .smMiss = {misses, 1},
        .hitGroups = {hitGroups, 1},
        .maxRecursionDepth = 1,
        .debugName = debugName,
    });
  }

 private:
  bool isAvailable_ = false;
  lvk::Holder<lvk::ShaderModuleHandle> closestHit_;
  lvk::Holder<lvk::ShaderModuleHandle> anyHit_;
  lvk::Holder<lvk::ShaderModuleHandle> miss_;
};

class TracedPass {
 public:
  bool create(lvk::IContext* ctx, const SceneRayTracing& rt, const LightGrid& grid, const std::string& body, const char* debugName) {
    if (rt.isAvailable()) {
      pipelineRayTracing_ = rt.createPipeline(ctx, grid.getShaderPrefix(ShaderPrefix_RayTracing) + body, module_, debugName);
      return pipelineRayTracing_.valid();
    }
    const std::string source = grid.getShaderPrefix(ShaderPrefix_Compute) + body;
    module_ = ctx->createShaderModule({source.c_str(), lvk::Stage_Comp, debugName});
    pipelineCompute_ = ctx->createComputePipeline({.smComp = module_, .debugName = debugName});
    return pipelineCompute_.valid();
  }

  template<typename T>
  void record(lvk::ICommandBuffer& buf, const T& pushConstants, uint32_t width, uint32_t height, const lvk::Dependencies& deps) const {
    if (pipelineRayTracing_.valid()) {
      buf.cmdBindRayTracingPipeline(pipelineRayTracing_);
      buf.cmdPushConstants(pushConstants);
      buf.cmdTraceRays(width, height, 1, deps);
      return;
    }
    buf.cmdBindComputePipeline(pipelineCompute_);
    buf.cmdPushConstants(pushConstants);
    buf.cmdDispatch({(width + 7) / 8, (height + 7) / 8, 1}, deps);
  }

 private:
  lvk::Holder<lvk::ShaderModuleHandle> module_;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineCompute_;
  lvk::Holder<lvk::RayTracingPipelineHandle> pipelineRayTracing_;
};

} // namespace dawn
