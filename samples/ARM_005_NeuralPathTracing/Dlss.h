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
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <lvk/LVK.h>

// NVIDIA DLSS Super Resolution and Ray Reconstruction through the NGX SDK, with the API shape of rvk-upscaler (DirectSR style).
// Without LVK_NPT_WITH_DLSS (Android, macOS) everything compiles to stubs and no variant is ever available.

namespace npt {

enum class VariantId : uint8_t {
  NvidiaDlss,
  NvidiaDlssRayReconstruction,
};

enum class OptimizationType : uint8_t {
  Balanced,
  HighQuality,
  MaxQuality,
  HighPerformance,
  MaxPerformance,
  PowerSaving,
  MaxPowerSaving,
};

struct Size {
  uint32_t width = 0;
  uint32_t height = 0;
  bool operator==(const Size&) const = default;
};

struct VariantDesc {
  VariantId id = VariantId::NvidiaDlss;
  std::string name;
  bool denoiser = false; // ray reconstruction denoises as it upscales and needs `DenoiseGuides`
  lvk::Format optimalTargetFormat = lvk::Format_RGBA_F16;
};

struct SourceSettings {
  Size optimalSize;
  Size minDynamicSize;
  Size maxDynamicSize;
  lvk::Format optimalColorFormat = lvk::Format_RGBA_F16;
  lvk::Format optimalDepthFormat = lvk::Format_R_F32;
};

struct EngineParams {
  VariantId variant = VariantId::NvidiaDlss;
  lvk::Format targetFormat = lvk::Format_RGBA_F16;
  lvk::Format sourceColorFormat = lvk::Format_RGBA_F32;
  lvk::Format sourceDepthFormat = lvk::Format_R_F32;
  Size maxSourceSize;
  Size targetSize;
};

class SuperResEngine final {
 public:
  SuperResEngine(const EngineParams& params, Size sourceSize) : params_(params), sourceSize_(sourceSize) {}

  [[nodiscard]] const EngineParams& params() const {
    return params_;
  }
  [[nodiscard]] Size sourceSize() const {
    return sourceSize_;
  }
  // Halton (2, 3) sequence centered on the pixel, 8 * ceil(target / source) per axis phases long
  [[nodiscard]] std::vector<std::array<float, 2>> optimalJitterPattern(Size source, Size target) const;

 private:
  EngineParams params_;
  Size sourceSize_;
};

// all images cover the whole source (render size) or target (output size) image
struct DenoiseGuides {
  lvk::TextureHandle diffuseAlbedo;
  lvk::TextureHandle specularAlbedo;
  lvk::TextureHandle normalsRoughness; // normals in xyz, roughness in w
};

struct ExecuteParams {
  lvk::TextureHandle target; // storage image, target size
  lvk::TextureHandle sourceColor; // sampled image, source size (and the textures below)
  lvk::TextureHandle sourceDepth;
  lvk::TextureHandle motionVectors;
  std::array<float, 2> motionVectorScale = {1.0f, 1.0f}; // converts the motion vectors to source pixels
  std::array<float, 2> cameraJitter = {}; // in source pixels, as added to the projection
  float exposureScale = 1.0f;
  float preExposure = 1.0f;
  std::optional<DenoiseGuides> denoiseGuides; // required by `VariantId::NvidiaDlssRayReconstruction`
};

// Extensions NGX needs, to be added to `lvk::ContextConfig::extensionsInstance` / `extensionsDevice` before the context is created.
// lvk fails device creation on an unsupported extension, so the device list is empty unless the GPU that lvk would pick (the first
// discrete one, otherwise the first one) exposes all of them. Vulkan 1.3 already covers what NGX needs from the instance.
[[nodiscard]] std::vector<const char*> getNgxInstanceExtensions();
// probes the physical device lvk will pick: `config.deviceName`, otherwise the first discrete GPU
[[nodiscard]] std::vector<const char*> getNgxDeviceExtensions(const lvk::ContextConfig& config);

class Upscaler;
struct NgxRuntime;

class UpscalerDevice final {
 public:
  UpscalerDevice() = default;
  ~UpscalerDevice();
  UpscalerDevice(const UpscalerDevice&) = delete;
  UpscalerDevice& operator=(const UpscalerDevice&) = delete;

  // initializes NGX; returns false when DLSS is unavailable (no variants then). `dlssDirectory` is searched for the
  // `nvngx_dlss`/`nvngx_dlssd` libraries in addition to the executable's directory. `ctx` must outlive this device
  bool init(lvk::IContext* ctx, const char* dlssDirectory = nullptr);

  [[nodiscard]] const std::vector<VariantDesc>& variants() const {
    return variants_;
  }
  [[nodiscard]] const VariantDesc* variant(VariantId id) const;

  [[nodiscard]] std::optional<SourceSettings> querySourceSettings(VariantId variant,
                                                                  Size targetSize,
                                                                  lvk::Format targetFormat,
                                                                  OptimizationType optimization) const;
  [[nodiscard]] std::optional<SuperResEngine> createEngine(const EngineParams& params) const;
  // records the feature creation into its own command buffer and waits for it: do not call it while recording a frame
  [[nodiscard]] std::unique_ptr<Upscaler> createUpscaler(const SuperResEngine& engine) const;

 private:
  lvk::IContext* ctx_ = nullptr;
  std::vector<VariantDesc> variants_;
  std::shared_ptr<NgxRuntime> ngx_;
};

class Upscaler final {
 public:
  ~Upscaler();
  Upscaler(const Upscaler&) = delete;
  Upscaler& operator=(const Upscaler&) = delete;

  [[nodiscard]] const SuperResEngine& engine() const {
    return engine_;
  }

  // Transitions the source images (and the guides) to SHADER_READ_ONLY_OPTIMAL and the target to GENERAL with lvk barriers, then
  // records the NGX evaluation into `cmd`; the images stay in those layouts. NGX binds its own pipelines and descriptor sets:
  // the next lvk dispatch, draw or trace must bind its pipeline again. Call it outside of a render pass
  bool execute(lvk::ICommandBuffer& cmd, const ExecuteParams& params, float timeDeltaSeconds, bool resetHistory);

 private:
  friend class UpscalerDevice;
  struct Feature;
  Upscaler(lvk::IContext* ctx, const SuperResEngine& engine, std::shared_ptr<NgxRuntime> ngx, std::unique_ptr<Feature> feature);

  lvk::IContext* ctx_ = nullptr;
  SuperResEngine engine_;
  std::shared_ptr<NgxRuntime> ngx_;
  std::unique_ptr<Feature> feature_;
  bool hasHistory_ = false;
};

} // namespace npt
