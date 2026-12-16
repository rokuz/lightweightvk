/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include <glm/glm.hpp>
#include <lvk/LVK.h>

#include "../ARM_005_NeuralPathTracing/Dlss.h"
#include "Nss.h"

namespace dawn {

enum UpscaleMode : uint32_t {
  UpscaleMode_TAA,
  UpscaleMode_DLSS,
  UpscaleMode_RayReconstruction,
  UpscaleMode_NSS,
};

const char* kCodeUpscaleInputsCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout(push_constant) uniform PushConstants {
  mat4 previousFromCamera;
  mat4 cameraFromClip;
  vec4 camera;
  uint texColor;
  uint texDepth;
  uint texMotion;
  uint texDiffuse;
  uint texNormal;
  uint texSpecular;
  uint outColor;
  uint outDepth;
  uint outMotion;
  uint outDiffuse;
  uint outSpecular;
  uint outNormal;
  uint width;
  uint height;
  float preExposure;
  uint texCloudDistance;
} pc;

vec3 envBrdf(vec3 f0, float roughness, float nDotV) {
  vec4 r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * nDotV)) * r.x + r.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

const float kSkyDistance = 1e6;

void main() {
  ivec2 px = ivec2(gl_GlobalInvocationID.xy);
  if (px.x >= int(pc.width) || px.y >= int(pc.height)) {
    return;
  }
  vec2 uv = (vec2(px) + 0.5) / vec2(pc.width, pc.height);
  float depth = texelFetch(kTextures2D[pc.texDepth], px, 0).r;
  bool isSky = depth >= 1.0;
  vec2 motion = texelFetch(kTextures2D[pc.texMotion], px, 0).rg;
  vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  vec4 nearPoint = pc.cameraFromClip * vec4(ndc, 0.0, 1.0);
  vec3 ray = normalize(nearPoint.xyz / nearPoint.w);
  vec4 surface = pc.cameraFromClip * vec4(ndc, min(depth, 0.999999), 1.0);
  float cloudDistance = isSky ? texelFetch(kTextures2D[pc.texCloudDistance], ivec2(uv * vec2(textureSize(kTextures2D[pc.texCloudDistance], 0))), 0).r : 0.0;
  vec3 position = !isSky ? surface.xyz / surface.w : ray * (cloudDistance > 0.0 ? cloudDistance : kSkyDistance);
  vec4 previous = pc.previousFromCamera * vec4(position, 1.0);
  vec2 previousUv = vec2(previous.x / previous.w * 0.5 + 0.5, 0.5 - previous.y / previous.w * 0.5);
  vec2 toPrevious = motion != vec2(0.0) ? -motion : previousUv - uv;
  vec3 v = -normalize(position);
  vec4 normal = texelFetch(kTextures2D[pc.texNormal], px, 0);
  vec3 n = isSky ? v : normalize(normal.xyz);
  float roughness = isSky ? 1.0 : normal.w;
  vec3 diffuse = isSky ? vec3(1.0) : texelFetch(kTextures2D[pc.texDiffuse], px, 0).rgb;
  vec3 f0 = texelFetch(kTextures2D[pc.texSpecular], px, 0).rgb;
  vec3 specular = isSky ? vec3(0.0) : envBrdf(f0, roughness, clamp(dot(n, v), 1e-3, 1.0));
  imageStore(kTextures2DInOut[pc.outColor], px, vec4(texelFetch(kTextures2D[pc.texColor], px, 0).rgb, 1.0));
  imageStore(kTextures2DInOut[pc.outDepth], px, vec4(depth));
  imageStore(kTextures2DInOut[pc.outMotion], px, vec4(toPrevious, 0.0, 0.0));
  imageStore(kTextures2DInOut[pc.outDiffuse], px, vec4(diffuse, 1.0));
  imageStore(kTextures2DInOut[pc.outSpecular], px, vec4(specular, 1.0));
  imageStore(kTextures2DInOut[pc.outNormal], px, vec4(n, roughness));
}
)";

struct UpscaleFrame {
  glm::mat4 previousFromCamera = glm::mat4(1.0f);
  glm::mat4 cameraFromClip = glm::mat4(1.0f);
  glm::vec4 camera = glm::vec4(0.0f);
  lvk::TextureHandle color;
  lvk::TextureHandle depth;
  lvk::TextureHandle motion;
  lvk::TextureHandle diffuse;
  lvk::TextureHandle normal;
  lvk::TextureHandle specular;
  lvk::TextureHandle cloudDistance;
  glm::vec2 jitter = glm::vec2(0.0f);
  float nearPlane = 0.0f;
  float farPlane = 0.0f;
  float fovY = 0.0f;
  float preExposure = 1.0f;
  float deltaSeconds = 0.0f;
  bool reset = false;
};

struct UpscaleInputsPushConstants {
  glm::mat4 previousFromCamera;
  glm::mat4 cameraFromClip;
  glm::vec4 camera;
  uint32_t texColor;
  uint32_t texDepth;
  uint32_t texMotion;
  uint32_t texDiffuse;
  uint32_t texNormal;
  uint32_t texSpecular;
  uint32_t outColor;
  uint32_t outDepth;
  uint32_t outMotion;
  uint32_t outDiffuse;
  uint32_t outSpecular;
  uint32_t outNormal;
  uint32_t width;
  uint32_t height;
  float preExposure;
  uint32_t texCloudDistance;
};
static_assert(offsetof(UpscaleInputsPushConstants, texCloudDistance) == 204);

class Upscaling {
 public:
  static float getRenderScale(uint32_t targetHeight) {
    return targetHeight >= 2160 ? 0.5f : 2.0f / 3.0f;
  }

  bool initDlss(lvk::IContext* ctx, uint32_t targetWidth, uint32_t targetHeight, float renderScale, const char* dlssDirectory) {
    ctx_ = ctx;
    target_ = {targetWidth, targetHeight};
    source_ = {std::max(uint32_t(float(targetWidth) * renderScale + 0.5f), 1u),
               std::max(uint32_t(float(targetHeight) * renderScale + 0.5f), 1u)};
    device_ = std::make_unique<npt::UpscalerDevice>();
    if (!device_->init(ctx, dlssDirectory)) {
      device_ = nullptr;
      return false;
    }
    for (const npt::VariantId id : {npt::VariantId::NvidiaDlss, npt::VariantId::NvidiaDlssRayReconstruction}) {
      if (!device_->variant(id)) {
        continue;
      }
      const std::optional<npt::SuperResEngine> engine = device_->createEngine({
          .variant = id,
          .targetFormat = lvk::Format_RGBA_F16,
          .sourceColorFormat = lvk::Format_RGBA_F16,
          .sourceDepthFormat = lvk::Format_R_F32,
          .maxSourceSize = source_,
          .targetSize = target_,
      });
      if (!engine) {
        continue;
      }
      std::unique_ptr<npt::Upscaler>& upscaler = id == npt::VariantId::NvidiaDlss ? dlss_ : rayReconstruction_;
      upscaler = device_->createUpscaler(*engine);
      if (upscaler && jitter_.empty()) {
        jitter_ = engine->optimalJitterPattern(source_, target_);
      }
    }
    if (!dlss_ && !rayReconstruction_) {
      device_ = nullptr;
      return false;
    }
    return createInputs(true);
  }

  bool initNss(lvk::IContext* ctx, const VulkanApp& app, uint32_t targetWidth, uint32_t targetHeight, bool preferCooperative) {
    ctx_ = ctx;
    target_ = {targetWidth, targetHeight};
    source_ = {(targetWidth + 1) / 2, (targetHeight + 1) / 2};
    nss_ = std::make_unique<NeuralSuperSampling>();
    if (!nss_->init(ctx, app, source_.width, source_.height, preferCooperative)) {
      nss_ = nullptr;
      return false;
    }
    return createInputs(false);
  }

  bool createInputs(bool hasOutput) {
    const auto image = [ctx = ctx_](lvk::Format format, npt::Size size, const char* debugName) {
      return ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = format,
          .dimensions = {size.width, size.height, 1},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = debugName,
      });
    };
    output_ = hasOutput ? image(lvk::Format_RGBA_F16, target_, "DLSS: output") : lvk::Holder<lvk::TextureHandle>();
    color_ = image(lvk::Format_RGBA_F16, source_, "DLSS: pre-exposed color");
    depth_ = image(lvk::Format_R_F32, source_, "DLSS: depth");
    motion_ = image(lvk::Format_RG_F16, source_, "DLSS: motion vectors");
    diffuse_ = image(lvk::Format_RGBA_F16, source_, "DLSS: diffuse albedo");
    specular_ = image(lvk::Format_RGBA_F16, source_, "DLSS: specular albedo");
    normal_ = image(lvk::Format_RGBA_F16, source_, "DLSS: normals and roughness");
    return (output_.valid() || !hasOutput) && color_.valid() && depth_.valid() && motion_.valid() && diffuse_.valid() &&
           specular_.valid() && normal_.valid();
  }

  bool createPipeline(const char* prefixCompute) {
    if (!isUpscaling()) {
      return true;
    }
    const std::string source = std::string(prefixCompute) + kCodeUpscaleInputsCS;
    shader_ = ctx_->createShaderModule({source.c_str(), lvk::Stage_Comp, "Shader Module: DLSS inputs (comp)"});
    pipeline_ = ctx_->createComputePipeline({.smComp = shader_, .debugName = "Pipeline: DLSS inputs"});
    return pipeline_.valid();
  }

  bool isAvailable(UpscaleMode mode) const {
    return mode == UpscaleMode_TAA                 ? !isUpscaling()
           : mode == UpscaleMode_DLSS              ? dlss_ != nullptr
           : mode == UpscaleMode_RayReconstruction ? rayReconstruction_ != nullptr
                                                   : nss_ != nullptr;
  }
  bool isUpscaling() const {
    return device_ || nss_;
  }
  npt::Size getSourceSize() const {
    return source_;
  }
  npt::Size getTargetSize() const {
    return target_;
  }
  glm::vec2 getJitter(uint32_t frameIndex) const {
    if (nss_) {
      const glm::vec2 j = NeuralSuperSampling::getJitter(frameIndex);
      return glm::vec2(-j.x, j.y);
    }
    if (jitter_.empty()) {
      return glm::vec2(0.0f);
    }
    const std::array<float, 2>& j = jitter_[frameIndex % jitter_.size()];
    return glm::vec2(j[0], j[1]);
  }
  lvk::TextureHandle getOutput() const {
    return nss_ ? nss_->getOutput() : lvk::TextureHandle(output_);
  }

  bool record(lvk::ICommandBuffer& buffer, UpscaleMode mode, const UpscaleFrame& frame) {
    npt::Upscaler* upscaler = mode == UpscaleMode_RayReconstruction ? rayReconstruction_.get() : dlss_.get();
    const bool isNss = mode == UpscaleMode_NSS && nss_;
    if (!upscaler && !isNss) {
      return false;
    }
    const UpscaleInputsPushConstants pc = {
        .previousFromCamera = frame.previousFromCamera,
        .cameraFromClip = frame.cameraFromClip,
        .camera = frame.camera,
        .texColor = frame.color.index(),
        .texDepth = frame.depth.index(),
        .texMotion = frame.motion.index(),
        .texDiffuse = frame.diffuse.index(),
        .texNormal = frame.normal.index(),
        .texSpecular = frame.specular.index(),
        .outColor = color_.index(),
        .outDepth = depth_.index(),
        .outMotion = motion_.index(),
        .outDiffuse = diffuse_.index(),
        .outSpecular = specular_.index(),
        .outNormal = normal_.index(),
        .width = source_.width,
        .height = source_.height,
        .preExposure = frame.preExposure,
        .texCloudDistance = frame.cloudDistance.index(),
    };
    buffer.cmdBindComputePipeline(pipeline_);
    buffer.cmdPushConstants(pc);
    buffer.cmdDispatch(
        {(source_.width + 7) / 8, (source_.height + 7) / 8, 1},
        {.sampledImages = {frame.color, frame.depth, frame.motion, frame.diffuse, frame.normal, frame.specular, frame.cloudDistance},
         .storageImages = {color_, depth_, motion_, diffuse_, specular_, normal_}});
    if (isNss) {
      nss_->dispatch(buffer,
                     {
                         .color = color_,
                         .depth = depth_,
                         .motion = motion_,
                         .jitter = glm::vec2(-frame.jitter.x, frame.jitter.y),
                         .camera = {.nearPlane = frame.nearPlane, .farPlane = frame.farPlane, .fovY = frame.fovY},
                         .reset = frame.reset,
                     });
      return true;
    }
    const bool hasGuides = mode == UpscaleMode_RayReconstruction;
    return upscaler->execute(buffer,
                             {
                                 .target = output_,
                                 .sourceColor = color_,
                                 .sourceDepth = depth_,
                                 .motionVectors = motion_,
                                 .motionVectorScale = {float(source_.width), float(source_.height)},
                                 .cameraJitter = {-frame.jitter.x, frame.jitter.y},
                                 .exposureScale = 1.0f,
                                 .preExposure = frame.preExposure,
                                 .denoiseGuides = hasGuides ? std::optional<npt::DenoiseGuides>(npt::DenoiseGuides{
                                                                  .diffuseAlbedo = diffuse_,
                                                                  .specularAlbedo = specular_,
                                                                  .normalsRoughness = normal_,
                                                              })
                                                            : std::nullopt,
                             },
                             frame.deltaSeconds,
                             frame.reset);
  }

 private:
  lvk::IContext* ctx_ = nullptr;
  npt::Size source_;
  npt::Size target_;
  std::unique_ptr<npt::UpscalerDevice> device_;
  std::unique_ptr<npt::Upscaler> dlss_;
  std::unique_ptr<npt::Upscaler> rayReconstruction_;
  std::unique_ptr<NeuralSuperSampling> nss_;
  std::vector<std::array<float, 2>> jitter_;
  lvk::Holder<lvk::ShaderModuleHandle> shader_;
  lvk::Holder<lvk::ComputePipelineHandle> pipeline_;
  lvk::Holder<lvk::TextureHandle> output_;
  lvk::Holder<lvk::TextureHandle> color_;
  lvk::Holder<lvk::TextureHandle> depth_;
  lvk::Holder<lvk::TextureHandle> motion_;
  lvk::Holder<lvk::TextureHandle> diffuse_;
  lvk::Holder<lvk::TextureHandle> specular_;
  lvk::Holder<lvk::TextureHandle> normal_;
};

} // namespace dawn
