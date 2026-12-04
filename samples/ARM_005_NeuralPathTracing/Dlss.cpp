/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Dlss.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#include <minilog/minilog.h>

#if defined(LVK_NPT_WITH_DLSS)
#include <lvk/vulkan/VulkanClasses.h>
#include <lvk/vulkan/VulkanUtils.h>

#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_vk.h>
// needs `nvsdk_ngx_helpers_vk.h` first
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#endif // LVK_NPT_WITH_DLSS

namespace npt {

namespace {

float halton(uint32_t index, uint32_t base) {
  float f = 1.0f;
  float result = 0.0f;
  while (index > 0) {
    f /= float(base);
    result += f * float(index % base);
    index /= base;
  }
  return result;
}

} // namespace

std::vector<std::array<float, 2>> SuperResEngine::optimalJitterPattern(Size source, Size target) const {
  const uint32_t ratioX = std::max((target.width + std::max(source.width, 1u) - 1) / std::max(source.width, 1u), 1u);
  const uint32_t ratioY = std::max((target.height + std::max(source.height, 1u) - 1) / std::max(source.height, 1u), 1u);
  const uint32_t phases = 8 * ratioX * ratioY;
  std::vector<std::array<float, 2>> pattern;
  pattern.reserve(phases);
  for (uint32_t i = 1; i <= phases; i++) {
    pattern.push_back({halton(i, 2) - 0.5f, halton(i, 3) - 0.5f});
  }
  return pattern;
}

const VariantDesc* UpscalerDevice::variant(VariantId id) const {
  for (const VariantDesc& v : variants_) {
    if (v.id == id) {
      return &v;
    }
  }
  return nullptr;
}

std::optional<SuperResEngine> UpscalerDevice::createEngine(const EngineParams& params) const {
  if (!ngx_) {
    LLOGW("Upscaler: DLSS is not available\n");
    return std::nullopt;
  }
  const Size src = params.maxSourceSize;
  const bool isInvalidSourceSize = !src.width || !src.height || src.width > params.targetSize.width ||
                                   src.height > params.targetSize.height;
  if (isInvalidSourceSize) {
    LLOGW("DLSS: invalid source size\n");
    return std::nullopt;
  }
  return SuperResEngine(params, params.maxSourceSize);
}

#if defined(LVK_NPT_WITH_DLSS)

namespace {

bool isWholeImage(lvk::IContext* ctx, lvk::TextureHandle texture, Size size) {
  const lvk::Dimensions dims = ctx->getDimensions(texture);
  return dims.width == size.width && dims.height == size.height;
}

struct PresetHint {
  const char* name = nullptr;
  uint32_t value = 0;
};

// the application id of the NVIDIA samples, as used by rvk
constexpr unsigned long long kNgxApplicationId = 231313132ull;

const char* kNgxDeviceExtensions[] = {
    "VK_NVX_binary_import",
    "VK_NVX_image_view_handle",
    "VK_KHR_push_descriptor",
};

void NVSDK_CONV ngxLog(const char* message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
  if (message) {
    LLOGL("[ngx] %s", message);
  }
}

bool ngxCheck(NVSDK_NGX_Result result, const char* what) {
  if (result == NVSDK_NGX_Result_Success) {
    return true;
  }
  LLOGW("DLSS: %s failed: 0x%x\n", what, unsigned(result));
  return false;
}

NVSDK_NGX_PerfQuality_Value qualityFor(OptimizationType optimization) {
  switch (optimization) {
  case OptimizationType::MaxQuality:
  case OptimizationType::HighQuality:
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
  case OptimizationType::Balanced:
    return NVSDK_NGX_PerfQuality_Value_Balanced;
  case OptimizationType::HighPerformance:
  case OptimizationType::PowerSaving:
    return NVSDK_NGX_PerfQuality_Value_MaxPerf;
  case OptimizationType::MaxPerformance:
  case OptimizationType::MaxPowerSaving:
    return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
  }
  return NVSDK_NGX_PerfQuality_Value_Balanced;
}

NVSDK_NGX_PerfQuality_Value qualityForRatio(Size source, Size target) {
  const float ratio = float(target.width) / float(std::max(source.width, 1u));
  if (ratio >= 2.9f) {
    return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
  }
  if (ratio >= 1.9f) {
    return NVSDK_NGX_PerfQuality_Value_MaxPerf;
  }
  if (ratio >= 1.6f) {
    return NVSDK_NGX_PerfQuality_Value_Balanced;
  }
  if (ratio >= 1.4f) {
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
  }
  if (ratio > 1.05f) {
    return NVSDK_NGX_PerfQuality_Value_UltraQuality;
  }
  return NVSDK_NGX_PerfQuality_Value_DLAA;
}

// capability parameters are allocated by NGX for every query and destroyed after it
class CapabilityParameters final {
 public:
  CapabilityParameters() {
    if (!ngxCheck(NVSDK_NGX_VULKAN_GetCapabilityParameters(&params_), "NVSDK_NGX_VULKAN_GetCapabilityParameters()")) {
      params_ = nullptr;
    }
  }
  ~CapabilityParameters() {
    if (params_) {
      NVSDK_NGX_VULKAN_DestroyParameters(params_);
    }
  }
  CapabilityParameters(const CapabilityParameters&) = delete;
  CapabilityParameters& operator=(const CapabilityParameters&) = delete;

  NVSDK_NGX_Parameter* get() const {
    return params_;
  }

 private:
  NVSDK_NGX_Parameter* params_ = nullptr;
};

bool isFeatureAvailable(const char* available, const char* needsUpdatedDriver) {
  const CapabilityParameters params;
  if (!params.get()) {
    return false;
  }
  int isAvailable = 0;
  int needsDriver = 0;
  if (NVSDK_NGX_FAILED(NVSDK_NGX_Parameter_GetI(params.get(), available, &isAvailable))) {
    isAvailable = 0;
  }
  if (NVSDK_NGX_FAILED(NVSDK_NGX_Parameter_GetI(params.get(), needsUpdatedDriver, &needsDriver))) {
    needsDriver = 0;
  }
  return isAvailable && !needsDriver;
}

std::optional<SourceSettings> renderSize(const char* callbackName, Size output, NVSDK_NGX_PerfQuality_Value quality) {
  const CapabilityParameters params;
  if (!params.get()) {
    return std::nullopt;
  }
  void* callback = nullptr;
  if (!ngxCheck(NVSDK_NGX_Parameter_GetVoidPointer(params.get(), callbackName, &callback), "NGX GetVoidPointer") || !callback) {
    LLOGW("DLSS: NGX has no DLSS optimal settings callback\n");
    return std::nullopt;
  }
  NVSDK_NGX_Parameter_SetUI(params.get(), NVSDK_NGX_Parameter_Width, output.width);
  NVSDK_NGX_Parameter_SetUI(params.get(), NVSDK_NGX_Parameter_Height, output.height);
  NVSDK_NGX_Parameter_SetI(params.get(), NVSDK_NGX_Parameter_PerfQualityValue, quality);
  NVSDK_NGX_Parameter_SetI(params.get(), NVSDK_NGX_Parameter_RTXValue, 0);
  const PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback optimalSettings =
      reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callback);
  if (!ngxCheck(optimalSettings(params.get()), "DLSS optimal settings")) {
    return std::nullopt;
  }
  Size optimal;
  if (!ngxCheck(NVSDK_NGX_Parameter_GetUI(params.get(), NVSDK_NGX_Parameter_OutWidth, &optimal.width), "NGX GetUI") ||
      !ngxCheck(NVSDK_NGX_Parameter_GetUI(params.get(), NVSDK_NGX_Parameter_OutHeight, &optimal.height), "NGX GetUI")) {
    return std::nullopt;
  }
  const auto getOr = [&params](const char* name, uint32_t fallback) -> uint32_t {
    uint32_t value = 0;
    return NVSDK_NGX_Parameter_GetUI(params.get(), name, &value) == NVSDK_NGX_Result_Success ? value : fallback;
  };
  const Size max = {
      .width = getOr(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, optimal.width),
      .height = getOr(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, optimal.height),
  };
  const Size min = {
      .width = getOr(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, optimal.width),
      .height = getOr(NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, optimal.height),
  };
  const auto atLeastOne = [](Size s) -> Size { return {.width = std::max(s.width, 1u), .height = std::max(s.height, 1u)}; };
  return SourceSettings{
      .optimalSize = atLeastOne(optimal),
      .minDynamicSize = atLeastOne(min),
      .maxDynamicSize = atLeastOne(max),
      .optimalColorFormat = lvk::Format_RGBA_F16,
      .optimalDepthFormat = lvk::Format_R_F32,
  };
}

NVSDK_NGX_Resource_VK ngxResource(lvk::IContext* ctx, lvk::TextureHandle texture, bool readWrite) {
  const lvk::Format format = ctx->getFormat(texture);
  const lvk::Dimensions dims = ctx->getDimensions(texture);
  const VkImageSubresourceRange range = {
      .aspectMask = lvk::isDepthOrStencilFormat(format) ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT)
                                                        : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT),
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
  };
  return NVSDK_NGX_Create_ImageView_Resource_VK(lvk::getVkImageView(ctx, texture),
                                                lvk::getVkImage(ctx, texture),
                                                range,
                                                lvk::formatToVkFormat(format),
                                                dims.width,
                                                dims.height,
                                                readWrite);
}

// the main app's device selection: `device`, otherwise the first discrete GPU, otherwise the first one
bool isDeviceSupportingNgx(const lvk::ContextConfig& config) {
  if (volkInitialize() != VK_SUCCESS) {
    return false;
  }
  const VkApplicationInfo appInfo = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = config.vulkanVersion == lvk::VulkanVersion_1_4 ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3,
  };
  const VkInstanceCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &appInfo,
  };
  VkInstance instance = VK_NULL_HANDLE;
  if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) {
    return false;
  }
  // instance-level entry points are fetched locally: volk's globals keep belonging to the lvk context
  const PFN_vkDestroyInstance destroyInstance = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(instance, "vkDestroyInstance");
  const PFN_vkEnumeratePhysicalDevices enumerateDevices =
      (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(instance, "vkEnumeratePhysicalDevices");
  const PFN_vkGetPhysicalDeviceProperties getProperties =
      (PFN_vkGetPhysicalDeviceProperties)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties");
  const PFN_vkEnumerateDeviceExtensionProperties enumerateExtensions =
      (PFN_vkEnumerateDeviceExtensionProperties)vkGetInstanceProcAddr(instance, "vkEnumerateDeviceExtensionProperties");
  bool supported = false;
  if (destroyInstance && enumerateDevices && getProperties && enumerateExtensions) {
    uint32_t numDevices = 0;
    enumerateDevices(instance, &numDevices, nullptr);
    std::vector<VkPhysicalDevice> devices(numDevices);
    enumerateDevices(instance, &numDevices, devices.data());
    VkPhysicalDevice selected = devices.empty() ? VK_NULL_HANDLE : devices[0];
    const auto lower = [](std::string s) {
      std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
      return s;
    };
    const bool byName = config.deviceName && *config.deviceName;
    for (VkPhysicalDevice d : devices) {
      VkPhysicalDeviceProperties named = {};
      getProperties(d, &named);
      if (byName && lower(named.deviceName).find(lower(config.deviceName)) != std::string::npos) {
        selected = d;
        break;
      }
    }
    for (VkPhysicalDevice d : byName ? std::vector<VkPhysicalDevice>() : devices) {
      VkPhysicalDeviceProperties props = {};
      getProperties(d, &props);
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        selected = d;
        break;
      }
    }
    if (selected) {
      uint32_t numExtensions = 0;
      enumerateExtensions(selected, nullptr, &numExtensions, nullptr);
      std::vector<VkExtensionProperties> extensions(numExtensions);
      enumerateExtensions(selected, nullptr, &numExtensions, extensions.data());
      supported = std::all_of(std::begin(kNgxDeviceExtensions), std::end(kNgxDeviceExtensions), [&extensions](const char* name) {
        return std::any_of(
            extensions.begin(), extensions.end(), [name](const VkExtensionProperties& e) { return !strcmp(e.extensionName, name); });
      });
    }
  }
  if (destroyInstance) {
    destroyInstance(instance, nullptr);
  }
  return supported;
}

#if defined(__linux__)
std::filesystem::path executableDirectory() {
  std::error_code ec;
  const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? std::filesystem::path() : exe.parent_path();
}
#endif // __linux__

} // namespace

struct NgxRuntime {
  VkDevice device = VK_NULL_HANDLE;
  ~NgxRuntime() {
    if (device) {
      NVSDK_NGX_VULKAN_Shutdown1(device);
    }
  }
};

struct Upscaler::Feature {
  NVSDK_NGX_Handle* handle = nullptr;
  NVSDK_NGX_Parameter* params = nullptr;
  ~Feature() {
    if (handle) {
      NVSDK_NGX_VULKAN_ReleaseFeature(handle);
    }
    if (params) {
      NVSDK_NGX_VULKAN_DestroyParameters(params);
    }
  }
};

std::vector<const char*> getNgxInstanceExtensions() {
  return {};
}

std::vector<const char*> getNgxDeviceExtensions(const lvk::ContextConfig& config) {
  if (!isDeviceSupportingNgx(config)) {
    LLOGL("DLSS: the GPU does not support the NGX device extensions\n");
    return {};
  }
  std::vector<const char*> extensions;
  for (const char* ext : kNgxDeviceExtensions) {
    // lvk enables VK_KHR_push_descriptor itself below Vulkan 1.4; NGX still needs it enabled on 1.4 to resolve the KHR entry point
    const bool isEnabledByLvk = config.vulkanVersion < lvk::VulkanVersion_1_4 && !strcmp(ext, "VK_KHR_push_descriptor");
    if (!isEnabledByLvk) {
      extensions.push_back(ext);
    }
  }
  return extensions;
}

UpscalerDevice::~UpscalerDevice() = default;

bool UpscalerDevice::init(lvk::IContext* ctx, const char* dlssDirectory) {
  ctx_ = ctx;
  variants_.clear();
  ngx_.reset();

  std::vector<std::wstring> paths;
  if (dlssDirectory) {
    paths.push_back(std::filesystem::path(dlssDirectory).wstring());
  }
#if defined(__linux__)
  if (const std::filesystem::path exeDir = executableDirectory(); !exeDir.empty()) {
    paths.push_back(exeDir.wstring());
  }
#endif // __linux__
  std::vector<const wchar_t*> pathPtrs;
  for (const std::wstring& p : paths) {
    pathPtrs.push_back(p.c_str());
  }
  const bool logging = getenv("LVK_NGX_LOG") != nullptr;
  const NVSDK_NGX_FeatureCommonInfo info = {
      .PathListInfo = {.Path = pathPtrs.empty() ? nullptr : pathPtrs.data(), .Length = uint32_t(pathPtrs.size())},
      .InternalData = nullptr,
      .LoggingInfo =
          {
              .LoggingCallback = logging ? &ngxLog : nullptr,
              .MinimumLoggingLevel = logging ? NVSDK_NGX_LOGGING_LEVEL_VERBOSE : NVSDK_NGX_LOGGING_LEVEL_OFF,
              .DisableOtherLoggingSinks = false,
          },
  };
  std::error_code ec;
  const std::wstring dataPath = std::filesystem::temp_directory_path(ec).wstring();
  const VkDevice device = lvk::getVkDevice(ctx);
  const NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init(kNgxApplicationId,
                                                        dataPath.c_str(),
                                                        static_cast<lvk::VulkanContext*>(ctx)->getVkInstance(),
                                                        lvk::getVkPhysicalDevice(ctx),
                                                        device,
                                                        vkGetInstanceProcAddr,
                                                        vkGetDeviceProcAddr,
                                                        &info,
                                                        NVSDK_NGX_Version_API);
  if (!ngxCheck(result, "NVSDK_NGX_VULKAN_Init()")) {
    LLOGW("DLSS: NGX is not available\n");
    return false;
  }
  std::shared_ptr<NgxRuntime> ngx = std::make_shared<NgxRuntime>();
  ngx->device = device;

  if (!isFeatureAvailable(NVSDK_NGX_Parameter_SuperSampling_Available, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver)) {
    LLOGW("DLSS: super sampling is not available on this device or driver\n");
    return false;
  }
  ngx_ = std::move(ngx);
  variants_.push_back({.id = VariantId::NvidiaDlss, .name = "NVIDIA DLSS Super Resolution"});
  if (isFeatureAvailable(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available,
                         NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver)) {
    variants_.push_back({.id = VariantId::NvidiaDlssRayReconstruction, .name = "NVIDIA DLSS Ray Reconstruction", .denoiser = true});
  } else {
    LLOGW("DLSS: ray reconstruction is not available on this device or driver\n");
  }
  return true;
}

std::optional<SourceSettings> UpscalerDevice::querySourceSettings(VariantId variant,
                                                                  Size targetSize,
                                                                  lvk::Format targetFormat,
                                                                  OptimizationType optimization) const {
  (void)targetFormat;
  if (!this->variant(variant) || !ngx_) {
    LLOGW("Upscaler: unsupported variant\n");
    return std::nullopt;
  }
  if (!targetSize.width || !targetSize.height) {
    LLOGW("Upscaler: empty target size\n");
    return std::nullopt;
  }
  const char* callback = variant == VariantId::NvidiaDlss ? NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback
                                                          : NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback;
  return renderSize(callback, targetSize, qualityFor(optimization));
}

std::unique_ptr<Upscaler> UpscalerDevice::createUpscaler(const SuperResEngine& engine) const {
  if (!ngx_) {
    LLOGW("Upscaler: DLSS is not available\n");
    return nullptr;
  }
  const bool isRayReconstruction = engine.params().variant == VariantId::NvidiaDlssRayReconstruction;
  const Size source = engine.sourceSize();
  const Size target = engine.params().targetSize;

  std::unique_ptr<Upscaler::Feature> feature = std::make_unique<Upscaler::Feature>();
  if (!ngxCheck(NVSDK_NGX_VULKAN_AllocateParameters(&feature->params), "NVSDK_NGX_VULKAN_AllocateParameters()")) {
    feature->params = nullptr;
    return nullptr;
  }
  NVSDK_NGX_Parameter* params = feature->params;
  const int flags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_IsHDR;

  lvk::ICommandBuffer& cmd = ctx_->acquireCommandBuffer();
  const VkCommandBuffer vkCmd = lvk::getVkCommandBuffer(cmd);
  NVSDK_NGX_Result result = NVSDK_NGX_Result_Fail;
  if (isRayReconstruction) {
    const char* presets[] = {
        NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
        NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
        NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
        NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
        NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
        NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality,
    };
    for (const char* preset : presets) {
      NVSDK_NGX_Parameter_SetUI(params, preset, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default);
    }
    NVSDK_NGX_DLSSD_Create_Params desc = {
        .InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified,
        .InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed,
        .InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW,
        .InWidth = source.width,
        .InHeight = source.height,
        .InTargetWidth = target.width,
        .InTargetHeight = target.height,
        .InPerfQualityValue = qualityForRatio(source, target),
        .InFeatureCreateFlags = flags,
        .InEnableOutputSubrects = false,
    };
    result = NGX_VULKAN_CREATE_DLSSD_EXT1(lvk::getVkDevice(ctx_), vkCmd, 1, 1, &feature->handle, params, &desc);
  } else {
    // the same preset hints as rvk
    const PresetHint presets[] = {
        {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, 0x8000000Bu},
        {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, 0x8000000Bu},
        {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, 0x8000000Bu},
        {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, 0x8000000Du},
        {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality, 0x8000000Bu},
        {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, 0x8000000Cu},
    };
    for (const PresetHint& preset : presets) {
      NVSDK_NGX_Parameter_SetUI(params, preset.name, preset.value);
    }
    NVSDK_NGX_DLSS_Create_Params desc = {
        .Feature =
            {
                .InWidth = source.width,
                .InHeight = source.height,
                .InTargetWidth = target.width,
                .InTargetHeight = target.height,
                .InPerfQualityValue = qualityForRatio(source, target),
            },
        .InFeatureCreateFlags = flags,
        .InEnableOutputSubrects = false,
    };
    result = NGX_VULKAN_CREATE_DLSS_EXT1(lvk::getVkDevice(ctx_), vkCmd, 1, 1, &feature->handle, params, &desc);
  }
  static_cast<lvk::CommandBuffer&>(cmd).invalidateBoundPipeline();
  ctx_->wait(ctx_->submit(cmd));
  if (!ngxCheck(result, isRayReconstruction ? "ray reconstruction feature creation" : "feature creation")) {
    feature->handle = nullptr;
    return nullptr;
  }
  return std::unique_ptr<Upscaler>(new Upscaler(ctx_, engine, ngx_, std::move(feature)));
}

Upscaler::Upscaler(lvk::IContext* ctx, const SuperResEngine& engine, std::shared_ptr<NgxRuntime> ngx, std::unique_ptr<Feature> feature)
: ctx_(ctx)
, engine_(engine)
, ngx_(std::move(ngx))
, feature_(std::move(feature)) {}

Upscaler::~Upscaler() = default;

bool Upscaler::execute(lvk::ICommandBuffer& cmd, const ExecuteParams& params, float timeDeltaSeconds, bool resetHistory) {
  if (!feature_ || !feature_->handle) {
    return false;
  }
  const Size source = engine_.sourceSize();
  const Size target = engine_.params().targetSize;
  const bool isCoveringImages = isWholeImage(ctx_, params.sourceColor, source) && isWholeImage(ctx_, params.sourceDepth, source) &&
                                isWholeImage(ctx_, params.motionVectors, source) && isWholeImage(ctx_, params.target, target);
  if (!isCoveringImages) {
    LLOGW("DLSS: the images must cover the whole source and target sizes\n");
    return false;
  }
  const bool isRayReconstruction = engine_.params().variant == VariantId::NvidiaDlssRayReconstruction;
  if (isRayReconstruction && !params.denoiseGuides) {
    LLOGW("DLSS ray reconstruction needs denoise guides\n");
    return false;
  }
  if (isRayReconstruction) {
    const DenoiseGuides& g = *params.denoiseGuides;
    const bool isCoveringGuides = isWholeImage(ctx_, g.diffuseAlbedo, source) && isWholeImage(ctx_, g.specularAlbedo, source) &&
                                  isWholeImage(ctx_, g.normalsRoughness, source);
    if (!isCoveringGuides) {
      LLOGW("DLSS ray reconstruction: guides must cover the whole source\n");
      return false;
    }
  }
  const bool reset = resetHistory || !hasHistory_;
  const float preExposure = std::max(params.preExposure, 1.0e-6f);
  const float frameTimeMs = timeDeltaSeconds * 1000.0f;

  cmd.cmdTransitionToShaderReadOnly({params.sourceColor, params.sourceDepth, params.motionVectors}, lvk::Stage_Comp);
  if (isRayReconstruction) {
    const DenoiseGuides& g = *params.denoiseGuides;
    cmd.cmdTransitionToShaderReadOnly({g.diffuseAlbedo, g.specularAlbedo, g.normalsRoughness}, lvk::Stage_Comp);
  }
  cmd.cmdTransitionToGeneral({params.target}, lvk::Stage_Comp);

  NVSDK_NGX_Resource_VK color = ngxResource(ctx_, params.sourceColor, false);
  NVSDK_NGX_Resource_VK output = ngxResource(ctx_, params.target, true);
  NVSDK_NGX_Resource_VK depth = ngxResource(ctx_, params.sourceDepth, false);
  NVSDK_NGX_Resource_VK motion = ngxResource(ctx_, params.motionVectors, false);

  const VkCommandBuffer vkCmd = lvk::getVkCommandBuffer(cmd);
  NVSDK_NGX_Result result = NVSDK_NGX_Result_Fail;
  if (isRayReconstruction) {
    const DenoiseGuides& g = *params.denoiseGuides;
    NVSDK_NGX_Resource_VK diffuse = ngxResource(ctx_, g.diffuseAlbedo, false);
    NVSDK_NGX_Resource_VK specular = ngxResource(ctx_, g.specularAlbedo, false);
    NVSDK_NGX_Resource_VK normals = ngxResource(ctx_, g.normalsRoughness, false);
    NVSDK_NGX_VK_DLSSD_Eval_Params eval = {};
    eval.pInDiffuseAlbedo = &diffuse;
    eval.pInSpecularAlbedo = &specular;
    eval.pInNormals = &normals;
    eval.pInColor = &color;
    eval.pInOutput = &output;
    eval.pInDepth = &depth;
    eval.pInMotionVectors = &motion;
    eval.InJitterOffsetX = -params.cameraJitter[0];
    eval.InJitterOffsetY = -params.cameraJitter[1];
    eval.InRenderSubrectDimensions = {.Width = source.width, .Height = source.height};
    eval.InReset = reset ? 1 : 0;
    eval.InMVScaleX = params.motionVectorScale[0];
    eval.InMVScaleY = params.motionVectorScale[1];
    eval.InPreExposure = preExposure;
    eval.InExposureScale = params.exposureScale;
    eval.InToneMapperType = NVSDK_NGX_TONEMAPPER_STRING;
    eval.InFrameTimeDeltaInMsec = frameTimeMs;
    result = NGX_VULKAN_EVALUATE_DLSSD_EXT(vkCmd, feature_->handle, feature_->params, &eval);
  } else {
    NVSDK_NGX_VK_DLSS_Eval_Params eval = {};
    eval.Feature.pInColor = &color;
    eval.Feature.pInOutput = &output;
    eval.Feature.InSharpness = 0.0f;
    eval.pInDepth = &depth;
    eval.pInMotionVectors = &motion;
    eval.InJitterOffsetX = -params.cameraJitter[0];
    eval.InJitterOffsetY = -params.cameraJitter[1];
    eval.InRenderSubrectDimensions = {.Width = source.width, .Height = source.height};
    eval.InReset = reset ? 1 : 0;
    eval.InMVScaleX = params.motionVectorScale[0];
    eval.InMVScaleY = params.motionVectorScale[1];
    eval.InPreExposure = preExposure;
    eval.InExposureScale = params.exposureScale;
    eval.InToneMapperType = NVSDK_NGX_TONEMAPPER_STRING;
    eval.InFrameTimeDeltaInMsec = frameTimeMs;
    result = NGX_VULKAN_EVALUATE_DLSS_EXT(vkCmd, feature_->handle, feature_->params, &eval);
  }
  // NGX bound its own pipelines and descriptor sets
  static_cast<lvk::CommandBuffer&>(cmd).invalidateBoundPipeline();
  // NGX transitions and writes the images inside its own barriers, which lvk's layout tracking does not see: order everything after it
  cmd.cmdBarrier({
      .srcStages = lvk::PipelineStageBits_AllCommands,
      .srcAccess = lvk::AccessBits_ShaderWrite | lvk::AccessBits_TransferWrite,
      .dstStages = lvk::PipelineStageBits_AllCommands,
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite | lvk::AccessBits_TransferRead | lvk::AccessBits_TransferWrite,
  });
  if (!ngxCheck(result, isRayReconstruction ? "ray reconstruction evaluation" : "evaluation")) {
    return false;
  }
  hasHistory_ = true;
  return true;
}

#else // LVK_NPT_WITH_DLSS

struct NgxRuntime {};

struct Upscaler::Feature {};

std::vector<const char*> getNgxInstanceExtensions() {
  return {};
}

std::vector<const char*> getNgxDeviceExtensions(const lvk::ContextConfig&) {
  return {};
}

UpscalerDevice::~UpscalerDevice() = default;

bool UpscalerDevice::init(lvk::IContext* ctx, const char*) {
  ctx_ = ctx;
  variants_.clear();
  ngx_.reset();
  LLOGL("DLSS: unsupported (built without LVK_NPT_WITH_DLSS)\n");
  return false;
}

std::optional<SourceSettings> UpscalerDevice::querySourceSettings(VariantId, Size, lvk::Format, OptimizationType) const {
  LLOGW("Upscaler: DLSS is unsupported\n");
  return std::nullopt;
}

std::unique_ptr<Upscaler> UpscalerDevice::createUpscaler(const SuperResEngine&) const {
  LLOGW("Upscaler: DLSS is unsupported\n");
  return nullptr;
}

Upscaler::Upscaler(lvk::IContext* ctx, const SuperResEngine& engine, std::shared_ptr<NgxRuntime> ngx, std::unique_ptr<Feature> feature)
: ctx_(ctx)
, engine_(engine)
, ngx_(std::move(ngx))
, feature_(std::move(feature)) {}

Upscaler::~Upscaler() = default;

bool Upscaler::execute(lvk::ICommandBuffer&, const ExecuteParams&, float, bool) {
  (void)ctx_;
  (void)hasHistory_;
  return false;
}

#endif // LVK_NPT_WITH_DLSS

} // namespace npt
