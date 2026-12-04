/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// A spectral, GPU-driven hardware ray traced path tracer on the Bistro (exterior and interior): ReSTIR DI and ReSTIR PT over a radiance
// cache, a physical camera after pbrt-v4, a Hosek-Wilkie or pbrt-v4 sky, an SVGF denoiser, NVIDIA DLSS (Ray Reconstruction) upscaling,
// and a capture mode writing training data for a neural ray reconstruction. See `ARM_005_NeuralPathTracing/LICENSE.md`.

#include "VulkanApp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ARM_005_NeuralPathTracing/BistroScene.h"
#include "ARM_005_NeuralPathTracing/Camera.h"
#include "ARM_005_NeuralPathTracing/CameraData.h"
#include "ARM_005_NeuralPathTracing/Capture.h"
#include "ARM_005_NeuralPathTracing/Common.h"
#include "ARM_005_NeuralPathTracing/Dlss.h"
#include "ARM_005_NeuralPathTracing/Exr.h"
#include "ARM_005_NeuralPathTracing/Lights.h"
#if defined(LVK_NPT_WITH_NEURAL)
#include "ARM_005_NeuralPathTracing/NeuralDenoiser.h"
#endif
#include "ARM_005_NeuralPathTracing/PbrtSky.h"
#include "ARM_005_NeuralPathTracing/Scene.h"
#include "ARM_005_NeuralPathTracing/Sky.h"
#include "ARM_005_NeuralPathTracing/Spectral.h"
#include "ARM_005_NeuralPathTracing/Wavefront.h"

using namespace npt;

namespace {

constexpr uint32_t kBistroSkyWidth = 2048;
constexpr uint32_t kBistroSkySupersampling = 2;
const char* kModes[] = {"Path traced", "Albedo", "Normals", "Emission and sky", "Light power density"};
constexpr uint32_t kDefaultMaxDepth = 8;
constexpr uint32_t kPreviewMode = 5;
constexpr float kUpscaleNear = 0.05f;
constexpr float kUpscaleFar = 10000.0f;
constexpr const char* kDefaultLens = "wide.22mm";
constexpr float kRecordInterval = 1.0f / 30.0f;
constexpr uint32_t kRecordStillKeys = 30;
constexpr float kBistroSkyLux = 100000.0f;
constexpr float kLampNits = 2000.0f;

struct FilmPush {
  uint32_t image = 0;
  uint32_t tonemap = 0;
  float exposure = 1.0f;
  uint32_t encodeSrgb = 0;
};

struct Arguments {
  std::vector<std::string> args;

  [[nodiscard]] const char* value(const char* name) const {
    for (size_t i = 0; i + 1 < args.size(); i++) {
      if (args[i] == name) {
        return args[i + 1].c_str();
      }
    }
    return nullptr;
  }
  [[nodiscard]] bool has(const char* name) const {
    return std::find(args.begin(), args.end(), name) != args.end();
  }
  [[nodiscard]] uint32_t number(const char* name, uint32_t defaultValue) const {
    const char* v = value(name);
    if (!v) {
      return defaultValue;
    }
    char* end = nullptr;
    const unsigned long n = strtoul(v, &end, 10);
    return end != v && *end == 0 ? uint32_t(n) : defaultValue;
  }
  [[nodiscard]] bool is(const char* name, const char* expected) const {
    const char* v = value(name);
    return v && !strcmp(v, expected);
  }
  // our denoiser runs in front of DLSS super resolution; without it DLSS ray reconstruction denoises and upscales
  [[nodiscard]] bool neuralDenoiser() const {
    return is("--denoiser", "oidn-cm") || is("--denoiser", "oidn-graph");
  }
};

enum class SkySource : uint8_t {
  Off,
  BistroPbrt,
  Physical,
};

const SkySource kSkySources[] = {SkySource::BistroPbrt, SkySource::Physical, SkySource::Off};

const char* skySourceName(SkySource s) {
  switch (s) {
  case SkySource::BistroPbrt:
    return "pbrt-v4 Bistro sky";
  case SkySource::Physical:
    return "Hosek-Wilkie sky and sun";
  case SkySource::Off:
    return "No sky";
  }
  return "";
}

enum class Indirect : uint8_t {
  RadianceCache,
  RestirPt,
};

const Indirect kIndirects[] = {Indirect::RestirPt, Indirect::RadianceCache};

const char* indirectName(Indirect i) {
  return i == Indirect::RadianceCache ? "Radiance cache" : "ReSTIR PT with cache";
}

enum class Rendering : uint8_t {
  Denoised,
  Raw,
  Reference,
};

const Rendering kRenderings[] = {Rendering::Denoised, Rendering::Raw, Rendering::Reference};

const char* renderingName(Rendering r) {
  switch (r) {
  case Rendering::Denoised:
    return "Real time, denoised";
  case Rendering::Raw:
    return "Real time, raw";
  case Rendering::Reference:
    return "Accumulated reference";
  }
  return "";
}

struct Lighting {
  SkySource skySource = SkySource::BistroPbrt;
  SkySettings sky;

  bool operator==(const Lighting&) const = default;
};

struct Preset {
  CameraSettings camera;
  Lighting lighting;
};

Preset preset(BistroLocation location, const Arguments& args) {
  std::optional<size_t> lens;
  for (size_t i = 0; i != kLenses.size(); i++) {
    if (!strcmp(kLenses[i].name, kDefaultLens)) {
      lens = i;
      break;
    }
  }
  const bool exterior = location == BistroLocation::Exterior;
  return {
      .camera =
          {
              .lens = lens,
              .sensor = std::nullopt,
              .iso = exterior ? 800.0f : 3200.0f,
              .shutter = 1.0f / 30.0f,
              .fNumber = exterior ? 2.8f : 8.0f,
              .focusDistance = exterior ? 10.0f : 3.0f,
              .autofocus = false,
              .whiteBalance = 0.0f,
              .autoExposure = true,
              .centerWeightedMetering = false,
              .exposureCompensation = 0.0f,
          },
      .lighting =
          {
              .skySource = args.is("--sky", "off")        ? SkySource::Off
                           : args.is("--sky", "physical") ? SkySource::Physical
                                                          : SkySource::BistroPbrt,
              .sky = {.elevationDegrees = 58.5f, .azimuthDegrees = -73.3f, .turbidity = 3.0f, .groundAlbedo = 0.2f},
          },
  };
}

void initialCamera(VulkanApp& app, BistroLocation location, const Arguments& args) {
  vec3 position = location == BistroLocation::Exterior ? vec3(-20.0f, 3.0f, -9.4f) : vec3(10.0f, 1.7f, -2.0f);
  vec3 target = location == BistroLocation::Exterior ? vec3(0.0f, 2.5f, 0.0f) : vec3(0.0f, 1.5f, -6.0f);
  if (const char* values = args.value("--camera")) {
    float v[6] = {};
    if (sscanf(values, "%f,%f,%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
      position = vec3(v[0], v[1], v[2]);
      target = vec3(v[3], v[4], v[5]);
    }
  }
  app.positioner_.lookAt(position, target, vec3(0.0f, 1.0f, 0.0f));
  app.positioner_.maxSpeed_ = 3.0f;
}

vec3 cameraForward(const VulkanApp& app) {
  const mat4 v = app.positioner_.getViewMatrix();
  return -vec3(v[0][2], v[1][2], v[2][2]);
}

class PathRecorder final {
 public:
  ~PathRecorder() {
    if (file_) {
      fclose(file_);
    }
  }
  bool open(const char* path) {
    file_ = fopen(path, "wb");
    return file_ != nullptr;
  }
  void update(float deltaSeconds, const vec3& position, const vec3& forward) {
    elapsed_ += deltaSeconds;
    if (elapsed_ < kRecordInterval) {
      return;
    }
    elapsed_ = std::min(elapsed_ - kRecordInterval, kRecordInterval);
    const vec3 target = position + forward;
    const float key[6] = {position.x, position.y, position.z, target.x, target.y, target.z};
    still_ = hasLast_ && !memcmp(key, last_, sizeof(key)) ? still_ + 1 : 0;
    memcpy(last_, key, sizeof(key));
    hasLast_ = true;
    if (still_ > kRecordStillKeys) {
      return;
    }
    fprintf(file_, "%.9g %.9g %.9g %.9g %.9g %.9g\n", key[0], key[1], key[2], key[3], key[4], key[5]);
    fflush(file_);
  }

 private:
  FILE* file_ = nullptr;
  float elapsed_ = kRecordInterval;
  float last_[6] = {};
  bool hasLast_ = false;
  uint32_t still_ = 0;
};

std::unique_ptr<Capture> captureFromArguments(const Arguments& args) {
  const char* dir = args.value("--capture");
  if (!dir) {
    return nullptr;
  }
  const char* file = args.value("--camera-path");
  if (!file) {
    LLOGW("--capture needs --camera-path\n");
    return nullptr;
  }
  std::optional<CameraPath> path = CameraPath::load(file, args.number("--capture-frames-per-key", 30));
  if (!path) {
    LLOGW("Cannot read the camera path `%s`\n", file);
    return nullptr;
  }
  const uint32_t reference = args.has("--reference") ? std::max(args.number("--capture-samples", 1024), 1u) : 0;
  const uint32_t paths = std::max(args.number("--paths", 4), 1u);
  const uint32_t frames = reference > 0 && args.has("--upscale") && !args.neuralDenoiser() ? std::max(divUp(reference, paths), 1u) : 0;
  std::unique_ptr<Capture> capture = std::make_unique<Capture>();
  if (!capture->init(dir,
                     std::move(*path),
                     args.number("--capture-warmup", 60),
                     reference,
                     frames,
                     args.has("--capture-oracle"),
                     args.number("--capture-path-samples", 0)) ||
      !capture->withRenderReference(args.number("--capture-render-reference", 0), args.has("--capture-pixel-filter"))) {
    return nullptr;
  }
  if (const char* jitter = args.value("--capture-jitter")) {
    if (!capture->withJitter(jitter)) {
      return nullptr;
    }
  }
  return capture;
}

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

std::array<float, 2> frameJitter(uint32_t frame) {
  const uint32_t index = frame % 16 + 1;
  return {halton(index, 2) - 0.5f, halton(index, 3) - 0.5f};
}

RestirSettings restirSettings() {
  return {
      .enabled = true,
      .pathEnabled = true,
      .pathNeighbors = 3,
      .pathTemporal = true,
      .candidates = 8,
      .neighbors = 3,
      .temporal = true,
      .radius = 30.0f,
  };
}

struct ViewState {
  float position[3] = {};
  float forward[3] = {};
  uint32_t size[2] = {};
  uint32_t mode = 0;
  Lighting lighting;
  CameraSettings camera;
  uint32_t maxDepth = 0;
  BistroLocation location = BistroLocation::Exterior;
  RestirSettings restir;
  bool lightTree = false;
  bool upscale = false;

  bool operator==(const ViewState&) const = default;

  // the reservoirs and the denoiser history stay valid when only the camera, its exposure or the ReSTIR settings change
  [[nodiscard]] bool historyCompatible(const ViewState& other) const {
    ViewState v = *this;
    memcpy(v.position, other.position, sizeof(v.position));
    memcpy(v.forward, other.forward, sizeof(v.forward));
    v.restir = other.restir;
    v.camera = other.camera;
    return v == other;
  }
};

struct UpscaleState {
  VariantId variant = VariantId::NvidiaDlss;
  lvk::Dimensions target = {};
  Size source;
  std::unique_ptr<Upscaler> upscaler;
  lvk::Holder<lvk::TextureHandle> output;
  lvk::Holder<lvk::TextureHandle> depth;
  lvk::Holder<lvk::TextureHandle> motion;
  bool hasGuides = false;
  lvk::Holder<lvk::TextureHandle> guides[3];
  std::vector<std::array<float, 2>> jitterPattern;

  [[nodiscard]] uint32_t guideIndex(uint32_t slot) const {
    return hasGuides ? guides[slot].index() : 0;
  }
  [[nodiscard]] std::array<float, 2> jitter(uint32_t frame) const {
    if (jitterPattern.empty()) {
      return {};
    }
    return jitterPattern[frame % jitterPattern.size()];
  }
};

std::unique_ptr<UpscaleState> createUpscaleState(lvk::IContext* ctx,
                                                 const UpscalerDevice& device,
                                                 VariantId variant,
                                                 lvk::Dimensions target,
                                                 bool native,
                                                 bool guides) {
  const Size targetSize = {target.width, target.height};
  const std::optional<SourceSettings> settings =
      device.querySourceSettings(variant, targetSize, lvk::Format_RGBA_F16, OptimizationType::HighPerformance);
  if (!settings) {
    return nullptr;
  }
  const Size source = native ? targetSize : Size{.width = targetSize.width / 2, .height = targetSize.height / 2};
  LLOGL("[restir] %s: %ux%u -> %ux%u\n",
        variant == VariantId::NvidiaDlss ? "NvidiaDlss" : "NvidiaDlssRayReconstruction",
        source.width,
        source.height,
        target.width,
        target.height);
  const std::optional<SuperResEngine> engine = device.createEngine({
      .variant = variant,
      .targetFormat = lvk::Format_RGBA_F16,
      .sourceColorFormat = lvk::Format_RGBA_F32,
      .sourceDepthFormat = lvk::Format_R_F32,
      .maxSourceSize = source,
      .targetSize = targetSize,
  });
  if (!engine) {
    return nullptr;
  }
  std::unique_ptr<UpscaleState> state = std::make_unique<UpscaleState>();
  state->upscaler = device.createUpscaler(*engine);
  if (!state->upscaler) {
    return nullptr;
  }
  const auto image = [ctx](lvk::Format format, Size size, const char* debugName) {
    return ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = format,
        .dimensions = {size.width, size.height, 1},
        .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
        .debugName = debugName,
    });
  };
  state->variant = variant;
  state->target = target;
  state->source = source;
  state->output = image(lvk::Format_RGBA_F16, targetSize, "restir: upscaled image");
  state->depth = image(lvk::Format_R_F32, source, "restir: upscaler depth");
  state->motion = image(lvk::Format_RG_F16, source, "restir: upscaler motion vectors");
  state->hasGuides = variant == VariantId::NvidiaDlssRayReconstruction || guides;
  if (state->hasGuides) {
    state->guides[0] = image(lvk::Format_RGBA_F16, source, "restir: diffuse albedo guide");
    state->guides[1] = image(lvk::Format_RGBA_F16, source, "restir: specular albedo guide");
    state->guides[2] = image(lvk::Format_RGBA_F16, source, "restir: normal and roughness guide");
  }
  state->jitterPattern = engine->optimalJitterPattern(source, targetSize);
  return state;
}

bool isSrgb(lvk::Format format) {
  return format == lvk::Format_RGBA_SRGB8 || format == lvk::Format_BGRA_SRGB8;
}

bool dumpFilm(lvk::IContext* ctx, lvk::BufferHandle film, lvk::Dimensions dims, uint32_t accumulated, const char* path) {
  ctx->wait({});
  const size_t w = dims.width;
  const size_t h = dims.height;
  std::vector<float> pixels(w * h * 4);
  downloadBuffer(ctx, film, pixels.data(), pixels.size() * sizeof(float), 0);
  const float scale = 1.0f / (float(accumulated) + 1.0f);
  FILE* f = fopen(path, "wb");
  if (!f) {
    LLOGW("Cannot write the HDR dump `%s`\n", path);
    return false;
  }
  fprintf(f, "PF\n%zu %zu\n-1.0\n", w, h);
  std::vector<float> row(w * 3);
  for (size_t y = h; y-- > 0;) {
    for (size_t x = 0; x != w; x++) {
      for (size_t c = 0; c != 3; c++) {
        row[x * 3 + c] = pixels[(y * w + x) * 4 + c] * scale;
      }
    }
    fwrite(row.data(), sizeof(float), row.size(), f);
  }
  fclose(f);
  LLOGL("[restir] wrote %s after %u samples\n", path, accumulated + 1);
  return true;
}

} // namespace

VULKAN_APP_MAIN {
  // NGX needs its device extensions before the context is created
  lvk::ContextConfig contextConfig = {
      .enableValidationGpuAV = false,
      .maxRayRecursionDepth = 1,
  };
  for (int i = 1; i + 1 < argc; i++) {
    if (!strcmp(argv[i], "--device")) {
      contextConfig.deviceName = argv[i + 1];
    }
    // without native VK_ARM_tensors and VK_ARM_data_graph the data graph runs on the Arm ML emulation layers
    if (!strcmp(argv[i], "--denoiser") && !strcmp(argv[i + 1], "oidn-graph")) {
      contextConfig.layers[0] = "VK_LAYER_ML_Graph_Emulation";
      contextConfig.layers[1] = "VK_LAYER_ML_Tensor_Emulation";
    }
  }
  {
    const std::vector<const char*> ngxExtensions = getNgxDeviceExtensions(contextConfig);
    for (size_t i = 0; i != ngxExtensions.size() && i < LVK_ARRAY_NUM_ELEMENTS(contextConfig.extensionsDevice); i++) {
      contextConfig.extensionsDevice[i] = ngxExtensions[i];
    }
  }
  const VulkanAppConfig cfg{
      .width = 1920,
      .height = 1080,
      .resizable = true,
      .contextConfig = contextConfig,
  };
  VULKAN_APP_DECLARE(app, cfg);

  const Arguments args = {std::vector<std::string>(argv, argv + argc)};
  lvk::IContext* ctx = app.ctx_.get();

  if (!ctx->supportsRayQuery()) {
    LLOGW("ARM_005_NeuralPathTracing needs VK_KHR_ray_query\n");
    VULKAN_APP_EXIT();
  }
  setRayTracingPipelinesEnabled(ctx->supportsRayTracingPipeline());
  const ShaderLibrary shaders(ctx, ctx->supportsOpacityMicromap());
  const ContentRoot content = {
      .root = app.folderContentRoot_,
      .loadFile = [&app](const char* path) { return app.loadFile(path); },
  };

  SpectralTables tables;
  EnvironmentMap bistroEnv;
  {
    if (!tables.init(ctx, shaders)) {
      VULKAN_APP_EXIT();
    }
    std::optional<RgbImage> sky = decodeRgbF32(app.loadFile((app.folderContentRoot_ + kBistroSky).c_str()));
    if (!sky) {
      LLOGW("Cannot load `%s`. Run `deploy_content.py` first.\n", kBistroSky);
      VULKAN_APP_EXIT();
    }
    sky->convertToLinearSrgb();
    const std::optional<std::vector<vec3>> rgb = bistroSkyToEquirect(*sky, kBistroSkyWidth, kBistroSkyWidth / 2, kBistroSkySupersampling);
    if (!rgb || !bistroEnv.init(ctx, shaders, kBistroSkyWidth, kBistroSkyWidth / 2, *rgb)) {
      VULKAN_APP_EXIT();
    }
  }
  lvk::Holder<lvk::SamplerHandle> materialSampler = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .maxAnisotropic = 16,
      .debugName = "restir: material sampler",
  });
  {
    lvk::ICommandBuffer& cmd = ctx->acquireCommandBuffer();
    tables.record(cmd);
    bistroEnv.record(cmd);
    ctx->submit(cmd);
  }

  BistroLocation location = args.is("--scene", "interior") ? BistroLocation::Interior : BistroLocation::Exterior;
  std::unique_ptr<GpuScene> scene = std::make_unique<GpuScene>();
  if (!scene->load(ctx, shaders, content, location)) {
    LLOGW("Cannot load the Bistro. Run `deploy_content.py` first.\n");
    VULKAN_APP_EXIT();
  }
  std::optional<BistroLocation> pending;

  Wavefront wavefront;
  PhysicalCamera physical;
  PhysicalSky sky;
  if (!wavefront.init(ctx, shaders) || !physical.init(ctx, shaders) || !sky.init(ctx, shaders)) {
    VULKAN_APP_EXIT();
  }
  const lvk::Format swapchainFormat = ctx->getSwapchainFormat();
  lvk::Holder<lvk::ShaderModuleHandle> filmVert = shaders.createModule("film.vert", lvk::Stage_Vert, "restir: film (vert)");
  lvk::Holder<lvk::ShaderModuleHandle> filmFrag = shaders.createModule("film.frag", lvk::Stage_Frag, "restir: film (frag)");
  lvk::Holder<lvk::RenderPipelineHandle> film = ctx->createRenderPipeline({
      .smVert = filmVert,
      .smFrag = filmFrag,
      .color = {{.format = swapchainFormat}},
      .cullMode = lvk::CullMode_None,
      .debugName = "restir: film",
  });
  if (!film.valid()) {
    VULKAN_APP_EXIT();
  }

  Preset settings = preset(location, args);
  initialCamera(app, location, args);
  std::unique_ptr<Capture> capture = captureFromArguments(args);
  if (args.has("--capture") && !capture) {
    VULKAN_APP_EXIT();
  }
  const bool reconstructedReference = args.has("--reference") && args.has("--upscale") && !args.neuralDenoiser();
  const bool reference = args.has("--reference") && !reconstructedReference;

  std::unique_ptr<UpscalerDevice> upscalerDevice = std::make_unique<UpscalerDevice>();
  if (!upscalerDevice->init(ctx, getenv("LVK_DLSS_DIR"))) {
    upscalerDevice = nullptr;
  }
  std::optional<VariantId> upscale =
      args.has("--upscale")
          ? std::optional<VariantId>(args.neuralDenoiser() ? VariantId::NvidiaDlss : VariantId::NvidiaDlssRayReconstruction)
          : std::nullopt;
  const auto available = [&upscalerDevice](VariantId id) { return upscalerDevice && upscalerDevice->variant(id); };
  if (upscale && !available(*upscale)) {
    LLOGW("[restir] WARNING: the requested upscaler is not available, rendering at native resolution\n");
  }
  std::unique_ptr<UpscaleState> upscaleState;

  std::unique_ptr<PathRecorder> recorder;
  if (const char* path = args.value("--record-path")) {
    recorder = std::make_unique<PathRecorder>();
    if (!recorder->open(path)) {
      LLOGW("Cannot write the camera path `%s`\n", path);
      VULKAN_APP_EXIT();
    }
  }

  Indirect indirect = args.is("--indirect", "radiance-cache") ? Indirect::RadianceCache : Indirect::RestirPt;
  uint32_t pathsNative = args.number("--paths", 1);
  uint32_t pathsUpscaled = args.number("--paths", 4);
  const bool showUI = !args.has("--no-ui");
  const bool profile = args.has("--profile");
  const char* dumpHdr = args.value("--dump-hdr");
  const std::optional<uint32_t> warmupFrames = args.value("--spp") ? std::optional<uint32_t>(args.number("--spp", 0)) : std::nullopt;
  const float textureLodScale = args.value("--texture-lod-bias") ? std::exp2(std::strtof(args.value("--texture-lod-bias"), nullptr)) : 1.0f;
  // the neural denoiser (Intel Open Image Denoise fine-tuned on this path tracer) at render resolution, before DLSS super resolution
  bool neural = args.neuralDenoiser();
#if defined(LVK_NPT_WITH_NEURAL)
  const bool hasNeural = true;
  const NeuralBackend neuralBackend = args.is("--denoiser", "oidn-graph") ? NeuralBackend::DataGraph : NeuralBackend::CooperativeMatrix;
  const char* neuralDump = args.value("--denoiser-dump");
  const uint32_t neuralDumpFrame = args.number("--denoiser-dump-frame", 120);
  const uint32_t exitFrame = args.number("--exit-frame", 0);
  uint32_t frames = 0;
  std::unique_ptr<NeuralDenoiser> denoiser;
  lvk::Dimensions denoiserSize = {};
  bool denoiserFailed = false;
  uint32_t neuralFrames = 0;
#else
  const bool hasNeural = false;
  if (neural) {
    LLOGW("[restir] the neural denoiser needs a build with LVK_WITH_TENSORS\n");
  }
#endif

  lvk::Holder<lvk::TextureHandle> hdr;
  lvk::Dimensions hdrSize = {};
  uint32_t accumulated = 0;
  std::optional<ViewState> lastView;
  const uint32_t maxDepth = kDefaultMaxDepth;
  const float d65Norm = d65Normalization();
  uint32_t mode = 0;
  const RestirSettings restir = restirSettings();
  std::optional<std::array<std::array<float, 4>, 4>> prevCamera;
  uint32_t frameSeed = 0;
  bool accumulate = reference;
  bool denoise = !reference;
  const bool lightTree = true;
  uint32_t readyFrames = 0;
  float profileTime = 0.0f;
  const bool encodeSrgb = !isSrgb(swapchainFormat);
  bool lightsReady = false;

  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    if (pending) {
      ctx->wait({});
      upscaleState = nullptr;
      std::unique_ptr<GpuScene> next = std::make_unique<GpuScene>();
      if (next->load(ctx, shaders, content, *pending)) {
        scene = std::move(next);
        initialCamera(app, *pending, args);
        settings = preset(*pending, args);
        lightsReady = false;
      }
      pending = std::nullopt;
    }
    if (!scene->update(ctx)) {
      LLOGW("Cannot update the scene\n");
    }
    if (recorder) {
      recorder->update(deltaSeconds, app.positioner_.getPosition(), cameraForward(app));
    }

    const lvk::TextureHandle swapchain = views[0].colorTexture;
    const lvk::Dimensions dims = ctx->getDimensions(swapchain);
    const std::optional<VariantId> variant = upscale && available(*upscale) && !accumulate ? upscale : std::nullopt;
    if (!variant || (upscaleState && (upscaleState->target.width != dims.width || upscaleState->target.height != dims.height ||
                                      upscaleState->variant != *variant))) {
      if (upscaleState) {
        ctx->wait({});
      }
      upscaleState = nullptr;
    }
    if (variant && !upscaleState && upscalerDevice) {
      upscaleState = createUpscaleState(ctx, *upscalerDevice, *variant, dims, reconstructedReference, neural);
      if (!upscaleState) {
        LLOGW("Cannot create the upscaler\n");
        upscale = std::nullopt;
      }
    }
    const lvk::Dimensions render = upscaleState ? lvk::Dimensions{upscaleState->source.width, upscaleState->source.height, 1} : dims;
    if (!hdr.valid() || hdrSize.width != render.width || hdrSize.height != render.height) {
      if (hdr.valid()) {
        ctx->wait({});
      }
      hdr = ctx->createTexture({
          .type = lvk::TextureType_2D,
          .format = lvk::Format_RGBA_F32,
          .dimensions = {std::max(render.width, 1u), std::max(render.height, 1u), 1},
          .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
          .debugName = "restir: HDR image",
      });
      hdrSize = render;
    }

    const lvk::Framebuffer framebuffer = {.color = {{.texture = swapchain}}};
    const uint32_t remaining = scene->streamer.numRemaining();
    const bool upscaled = upscaleState != nullptr;
    {
      int sceneIndex = scene->location == BistroLocation::Interior ? 1 : 0;
      int modeIndex = int(mode);
      Rendering rendering = accumulate ? Rendering::Reference : denoise ? Rendering::Denoised : Rendering::Raw;
      int paths = int(upscaled ? pathsUpscaled : pathsNative);
      app.imgui_->beginFrame(framebuffer);
      if (showUI) {
        ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_Once);
        ImGui::Begin("ReSTIR PT", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Combo("Scene", &sceneIndex, "Bistro exterior\0Bistro interior\0");
        ImGui::Combo("View", &modeIndex, kModes, (int)LVK_ARRAY_NUM_ELEMENTS(kModes));
        if (ImGui::BeginCombo("Rendering", renderingName(rendering))) {
          for (const Rendering r : kRenderings) {
            if (ImGui::Selectable(renderingName(r), r == rendering)) {
              rendering = r;
            }
          }
          ImGui::EndCombo();
        }
        const char* upscalerNames[] = {"Native resolution", "NVIDIA DLSS Ray Reconstruction", "OIDN + NVIDIA DLSS"};
        const int upscaler = !upscale ? 0 : neural ? 2 : 1;
        if (ImGui::BeginCombo("Upscaling", upscalerNames[upscaler])) {
          if (ImGui::Selectable(upscalerNames[0], upscaler == 0)) {
            upscale = std::nullopt;
          }
          if (available(VariantId::NvidiaDlssRayReconstruction) && ImGui::Selectable(upscalerNames[1], upscaler == 1)) {
            upscale = VariantId::NvidiaDlssRayReconstruction;
            neural = false;
          }
          if (hasNeural && available(VariantId::NvidiaDlss) && ImGui::Selectable(upscalerNames[2], upscaler == 2)) {
            upscale = VariantId::NvidiaDlss;
            neural = true;
#if defined(LVK_NPT_WITH_NEURAL)
            denoiserFailed = false;
#endif
          }
          ImGui::EndCombo();
        }
        if (ImGui::BeginCombo("Indirect", indirectName(indirect))) {
          for (const Indirect i : kIndirects) {
            if (ImGui::Selectable(indirectName(i), i == indirect)) {
              indirect = i;
            }
          }
          ImGui::EndCombo();
        }
        if (ImGui::BeginCombo("Sky", skySourceName(settings.lighting.skySource))) {
          for (const SkySource s : kSkySources) {
            if (ImGui::Selectable(skySourceName(s), s == settings.lighting.skySource)) {
              settings.lighting.skySource = s;
            }
          }
          ImGui::EndCombo();
        }
        if (settings.lighting.skySource == SkySource::Physical) {
          ImGui::SliderFloat("Sun elevation", &settings.lighting.sky.elevationDegrees, 0.0f, 90.0f);
          ImGui::SliderFloat("Sun azimuth", &settings.lighting.sky.azimuthDegrees, -180.0f, 180.0f);
        }
        ImGui::SliderInt("Paths per pixel", &paths, 1, 16);
        float ev = settings.camera.exposureCompensation;
        if (ImGui::SliderFloat("Exposure (EV)", &ev, -4.0f, 4.0f, "%.2f")) {
          settings.camera.exposureCompensation = std::round(ev * 3.0f) / 3.0f;
        }
        const LensPrescription* lens = settings.camera.lensPrescription();
        const float widest = lens ? lens->maxAperture : 1.0f;
        settings.camera.fNumber = std::max(settings.camera.fNumber, widest);
        ImGui::SliderFloat("f-number", &settings.camera.fNumber, widest, 22.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
        ImGui::Separator();
        ImGui::Text("%u triangles, %u alpha tested", scene->numTriangles, scene->numTriangles - scene->numOpaque);
        ImGui::Text("%u samples per pixel", accumulated);
        if (remaining > 0) {
          ImGui::Text("loading textures: %u materials left", remaining);
        }
        ImGui::End();
        scene->streamer.drawLoadingProgress();
        app.drawFPS();
      }
      mode = uint32_t(modeIndex);
      accumulate = rendering == Rendering::Reference;
      denoise = rendering == Rendering::Denoised;
      if (upscaled) {
        pathsUpscaled = uint32_t(std::max(paths, 1));
      } else {
        pathsNative = uint32_t(std::max(paths, 1));
      }
      const BistroLocation selected = sceneIndex ? BistroLocation::Interior : BistroLocation::Exterior;
      if (selected != scene->location) {
        pending = selected;
      }
    }

    const std::optional<CameraPose> pose = capture ? std::optional<CameraPose>(capture->pose()) : std::nullopt;
    const vec3 forward = pose ? vec3(pose->forward[0], pose->forward[1], pose->forward[2]) : cameraForward(app);
    const vec3 right = glm::normalize(glm::cross(forward, vec3(0.0f, 1.0f, 0.0f)));
    const vec3 up = glm::cross(right, forward);
    const float aspect = float(render.width) / float(std::max(render.height, 1u));
    const float tanHalfFov = std::tan(glm::radians(45.0f) * 0.5f);
    const uint32_t frameMode = remaining > 0 ? kPreviewMode : mode;
    const vec3 position = pose ? vec3(pose->position[0], pose->position[1], pose->position[2]) : app.positioner_.getPosition();
    CameraSettings viewCamera = settings.camera;
    viewCamera.iso = 0.0f;
    viewCamera.shutter = 0.0f;
    viewCamera.autoExposure = false;
    viewCamera.centerWeightedMetering = false;
    viewCamera.exposureCompensation = 0.0f;
    const ViewState view = {
        .position = {position.x, position.y, position.z},
        .forward = {forward.x, forward.y, forward.z},
        .size = {render.width, render.height},
        .mode = mode,
        .lighting = settings.lighting,
        .camera = viewCamera,
        .maxDepth = maxDepth,
        .location = scene->location,
        .restir = restir,
        .lightTree = lightTree,
        .upscale = upscaled,
    };
    const EnvironmentMap& env = settings.lighting.skySource == SkySource::Physical ? sky.env : bistroEnv;
    const uint32_t pathPasses = upscaled ? pathsUpscaled : pathsNative;
    const bool rayReconstruction = upscaleState && upscaleState->hasGuides;
    const bool pathTracedInput = capture && capture->pathTracedInput();
    const bool renderReference = capture && capture->renderReference();
    const bool pathTraced = accumulate || reconstructedReference || pathTracedInput || renderReference;
    const bool rawInput = capture && capture->rawInput();
    const PortalBuffers* portals = scene->portals ? &*scene->portals : nullptr;

    std::array<float, 2> jitter = frameJitter(frameSeed);
    if (upscaleState) {
      const std::optional<std::array<float, 2>> captured = capture ? capture->jitter() : std::nullopt;
      jitter = captured ? *captured : upscaleState->jitter(capture && (pathTracedInput || renderReference) ? capture->frame() : frameSeed);
    }

    FrameConstants constants = {
        .vertices = scene->geometry.vertices,
        .indices = scene->geometry.indices,
        .materials = scene->geometry.materials,
        .params = scene->geometry.params,
        .cdf = scene->lights.cdfAddress,
        .stats = scene->lights.statsAddress,
        .cie = tables.cieAddress,
        .rgbToSpectrum = tables.tableAddress,
        .envPyramid = env.compensatedAddress,
        .envPyramidFull = env.fullAddress,
        .cameraState = physical.stateAddress,
        .envInfo = env.infoAddress,
        .skyState = sky.stateAddress,
        .lightNodes = scene->lightTree.nodesAddress,
        .lightLeafOf = scene->lightTree.leafOfAddress,
        .camPos = {position.x, position.y, position.z, tanHalfFov},
        .camForward = {forward.x, forward.y, forward.z, aspect},
        .camRight = {right.x, right.y, right.z, 0.0f},
        .camUp = {up.x, up.y, up.z, 0.0f},
        .size = {render.width, render.height},
        .envBase = {env.base[0], env.base[1]},
        .outImage = hdr.index(),
        .tlas = scene->tlas.index(),
        .envTexture = env.texture.index(),
        .mode = frameMode,
        .envScale = settings.lighting.skySource == SkySource::Off ? 0.0f : kBistroSkyLux,
        .emissionScale = kLampNits,
        .sceneScale = scene->geometry.sceneScale,
        .linearSampler = materialSampler.index(),
        .numTriangles = scene->geometry.numTriangles,
        .maxDepth = maxDepth,
        .d65Norm = d65Norm,
        .cameraModel = settings.camera.lens ? 1u : 0u,
        .imagingRatio = settings.camera.imagingRatio(),
        .pinholeWeight = settings.camera.pinholeWeight(),
        .filmDiagonal = kFilmDiagonal,
        .autofocus = settings.camera.autofocus && settings.camera.lens ? 1u : 0u,
        .autoExposure = settings.camera.autoExposure ? 1u : 0u,
        .exposureCompensation = settings.camera.exposureCompensation,
        .shutter = settings.camera.shutter,
        .deltaSeconds = deltaSeconds,
        .skyModel = settings.lighting.skySource == SkySource::Physical ? 1u : 0u,
        .meterMode = settings.camera.centerWeightedMetering ? 1u : 0u,
        .frameSeed = frameSeed,
        .noJitter = 0,
        .lightLeaves = lightTree && scene->lightTree.count > 0 ? scene->lightTree.size : 0,
        .lightCount = scene->lightTree.count,
        .lensRetries = accumulate ? 1u : 16u,
        .upscale = upscaled ? 1u : 0u,
        .depthImage = upscaleState ? upscaleState->depth.index() : 0u,
        .motionImage = upscaleState ? upscaleState->motion.index() : 0u,
        .jitter = {jitter[0], jitter[1]},
        .upscaleNear = kUpscaleNear,
        .upscaleFar = kUpscaleFar,
        .frameJitter = denoise && !accumulate ? 1u : 0u,
        .coneScale = accumulate || renderReference ? 0.125f : std::max(textureLodScale / std::sqrt(float(pathPasses)), 0.125f),
        .portalLo = {scene->portalBounds[0][0], scene->portalBounds[0][1], scene->portalBounds[0][2], scene->portalBounds[0][3]},
        .portalHi = {scene->portalBounds[1][0], scene->portalBounds[1][1], scene->portalBounds[1][2], scene->portalBounds[1][3]},
        .portalCount = portals ? portals->count : 0u,
        .portalGroupCount = portals ? portals->groupCount : 0u,
        .portals = portals ? ctx->gpuAddress(portals->triangles) : 0u,
        .portalGroups = portals ? ctx->gpuAddress(portals->groups) : 0u,
        .diffuseAlbedoImage = upscaleState ? upscaleState->guideIndex(0) : 0u,
        .specularAlbedoImage = upscaleState ? upscaleState->guideIndex(1) : 0u,
        .normalRoughnessImage = upscaleState ? upscaleState->guideIndex(2) : 0u,
        .denoiseGuides = rayReconstruction ? 1u : 0u,
        .cacheEnabled = pathTraced ? 0u : 1u,
        .fireflyLimit = rayReconstruction && !reconstructedReference && !rawInput ? 1u : 0u,
        .pixelFilter = capture && capture->pixelFilter() ? 1u : 0u,
        .mapEnabled = !pathTraced && portals && portals->texelCount > 0 ? 1u : 0u,
        .mapTexelCount = portals ? portals->texelCount : 0u,
        .mapGroups = portals ? ctx->gpuAddress(portals->mapGroups) : 0u,
        .mapGrid = portals ? ctx->gpuAddress(portals->mapGrid) : 0u,
        .mapTexels = portals ? ctx->gpuAddress(portals->mapTexels) : 0u,
    };
    const bool resized = wavefront.prepare(constants);
    const lvk::TextureHandle shown = upscaleState && !rawInput ? lvk::TextureHandle(upscaleState->output) : lvk::TextureHandle(hdr);
    const FilmPush filmPush = {
        .image = shown.index(),
        .tonemap = frameMode == 0 || frameMode == 3 ? 1u : 0u,
        .exposure = 1.0f,
        .encodeSrgb = encodeSrgb ? 1u : 0u,
    };

    lvk::ICommandBuffer& cmd = ctx->acquireCommandBuffer();
    bool historyValid = !resized && remaining == 0 && lastView && lastView->historyCompatible(view);
    bool changed = resized || remaining > 0 || !lastView || !(*lastView == view);
    if (scene->recordLights(cmd)) {
      lightsReady = remaining == 0;
      barrierComputeToRayTracing(cmd);
      changed = true;
      historyValid = false;
    }
    if (scene->recordOpacity(cmd)) {
      lightsReady = lightsReady && remaining == 0;
      changed = true;
      historyValid = false;
    }
    if (physical.record(cmd, settings.camera, tables.cieAddress)) {
      changed = true;
    }
    if (settings.lighting.skySource == SkySource::Physical && sky.record(cmd, settings.lighting.sky, tables.cieAddress)) {
      changed = true;
      historyValid = false;
    }
    lastView = view;
    if (changed || !(accumulate || renderReference)) {
      accumulated = 0;
    }
    constants.accumulated = accumulated;
    constants.sampleIndex = accumulate ? accumulated + (capture ? capture->sampleOffset() : 0u) : frameSeed;
    accumulated = accumulated == UINT32_MAX ? accumulated : accumulated + 1;
    const std::array<std::array<float, 4>, 4> currentCamera = {{
        {constants.camPos[0], constants.camPos[1], constants.camPos[2], constants.camPos[3]},
        {constants.camForward[0], constants.camForward[1], constants.camForward[2], constants.camForward[3]},
        {constants.camRight[0], constants.camRight[1], constants.camRight[2], constants.camRight[3]},
        {constants.camUp[0], constants.camUp[1], constants.camUp[2], constants.camUp[3]},
    }};
    const std::array<std::array<float, 4>, 4> prev = prevCamera ? *prevCamera : currentCamera;
    RestirSettings frameRestir = restir;
    frameRestir.enabled = restir.enabled && !pathTraced;
    frameRestir.pathEnabled = restir.pathEnabled && indirect == Indirect::RestirPt && !pathTraced;
    RestirFrame restirFrame = {
        .settings = frameRestir,
        .denoise = denoise && !rayReconstruction,
        .pathPasses = pathPasses,
        .denoiseIterations = kDenoiseIterations,
        .denoiseChannel = 0,
        .historyValid = historyValid && prevCamera.has_value(),
        .cameraMoved = prev != currentCamera,
        .stillAccumulation = !upscaled,
    };
    memcpy(restirFrame.prevCamPos, prev[0].data(), sizeof(restirFrame.prevCamPos));
    memcpy(restirFrame.prevCamForward, prev[1].data(), sizeof(restirFrame.prevCamForward));
    memcpy(restirFrame.prevCamRight, prev[2].data(), sizeof(restirFrame.prevCamRight));
    memcpy(restirFrame.prevCamUp, prev[3].data(), sizeof(restirFrame.prevCamUp));
    prevCamera = currentCamera;
    frameSeed = remaining > 0 || !lightsReady ? 0 : frameSeed + 1;
    if (upscaleState && upscaleState->hasGuides) {
      lvk::TextureHandle guides[] = {upscaleState->guides[0], upscaleState->guides[1], upscaleState->guides[2]};
      cmd.cmdTransitionToGeneral(guides, traceStage());
    }
    std::function<void(lvk::ICommandBuffer&)> afterResolve;
#if defined(LVK_NPT_WITH_NEURAL)
    const bool runDenoiser = neural && upscaleState && upscaleState->hasGuides && !accumulate && !pathTraced && !rawInput;
    if (runDenoiser && !denoiserFailed && (!denoiser || denoiserSize.width != render.width || denoiserSize.height != render.height)) {
      ctx->wait({});
      denoiser = std::make_unique<NeuralDenoiser>();
      const std::string neuralModel = args.value("--denoiser-model")
                                          ? std::string(args.value("--denoiser-model"))
                                          : app.folderContentRoot_ + "src/neural/oidn/oidn-" + std::to_string(render.width) + "x" +
                                                std::to_string((render.height + 15) / 16 * 16) + ".vgf";
      if (!denoiser->init(ctx, shaders, neuralModel.c_str(), render.width, render.height, neuralBackend, args.has("--denoiser-profile"))) {
        LLOGW("[restir] cannot create the neural denoiser\n");
        denoiser = nullptr;
        denoiserFailed = true;
      }
      denoiserSize = render;
    }
    if (runDenoiser && denoiser) {
      afterResolve = [&](lvk::ICommandBuffer& c) {
        denoiser->record(c, wavefront.accumulatedFilm(), constants.accumulated, upscaleState->guides[0], upscaleState->guides[1],
                         upscaleState->guides[2]);
      };
    }
#endif
    wavefront.record(cmd,
                     constants,
                     hdr,
                     upscaleState ? lvk::TextureHandle(upscaleState->depth) : lvk::TextureHandle(),
                     upscaleState ? lvk::TextureHandle(upscaleState->motion) : lvk::TextureHandle(),
                     restirFrame,
                     afterResolve);
    if (upscaleState && !rawInput) {
      UpscaleState& u = *upscaleState;
      const std::optional<DenoiseGuides> guides =
          u.variant == VariantId::NvidiaDlssRayReconstruction ? std::optional<DenoiseGuides>(DenoiseGuides{
                            .diffuseAlbedo = u.guides[0], .specularAlbedo = u.guides[1], .normalsRoughness = u.guides[2]})
                      : std::nullopt;
      u.upscaler->execute(cmd,
                          {
                              .target = u.output,
                              .sourceColor = hdr,
                              .sourceDepth = u.depth,
                              .motionVectors = u.motion,
                              .motionVectorScale = {float(u.source.width), float(u.source.height)},
                              .cameraJitter = jitter,
                              .exposureScale = 1.0f,
                              .preExposure = 1.0f,
                              .denoiseGuides = guides,
                          },
                          deltaSeconds,
                          !restirFrame.historyValid);
    }
    {
      lvk::TextureHandle sampled[] = {shown};
      cmd.cmdBeginRendering({.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                            framebuffer,
                            {.sampledImages = sampled});
      cmd.cmdBindRenderPipeline(film);
      cmd.cmdPushConstants(filmPush);
      cmd.cmdDraw(3);
      app.imgui_->endFrame(cmd);
      cmd.cmdEndRendering();
    }
    ctx->submit(cmd, swapchain);
#if defined(LVK_NPT_WITH_NEURAL)
    if (runDenoiser && denoiser && neuralDump && ++neuralFrames == neuralDumpFrame) {
      denoiser->dump(neuralDump);
      dumpFilm(ctx, wavefront.accumulatedFilm(), render, constants.accumulated, (std::string(neuralDump) + ".film.pfm").c_str());
      app.requestExit();
    }
#endif

    const bool ready = remaining == 0 && lightsReady;
    readyFrames = ready ? readyFrames + 1 : 0;
    constexpr uint32_t kProfileFrames = 200;
    if (profile && readyFrames > 50) {
      profileTime += deltaSeconds;
      if (readyFrames == 50 + kProfileFrames) {
        LLOGL("[restir] %ux%u: %.2f ms per frame over %u frames\n", dims.width, dims.height, profileTime * 1000.0f / kProfileFrames, kProfileFrames);
      }
    }
    if (capture && ready) {
      const uint32_t before = capture->frame();
      FrameCamera camera = {
          .right = {constants.camRight[0], constants.camRight[1], constants.camRight[2]},
          .up = {constants.camUp[0], constants.camUp[1], constants.camUp[2]},
          .tanHalfFov = constants.camPos[3],
          .aspect = constants.camForward[3],
          .jitter = {constants.jitter[0], constants.jitter[1]},
          .exposure = 0.0f,
      };
      const auto readExposure = [&]() {
        ctx->wait({});
        downloadBuffer(ctx, physical.state, &camera.exposure, sizeof(float), kCameraStateExposureOffset);
      };
      const lvk::BufferHandle filmBuffer = wavefront.accumulatedFilm();
      bool ok = true;
      if (capture->denoisedReference()) {
        if (!upscaleState) {
          LLOGW("The denoised reference needs DLSS ray reconstruction\n");
          ok = false;
        } else {
          if (capture->denoisedReferenceDue()) {
            readExposure();
          }
          ok = capture->denoisedReferenceFrame(ctx, upscaleState->output, dims, camera);
        }
      } else if (capture->reference() || capture->renderReference()) {
        ok = capture->referenceFrame(ctx, filmBuffer, render, constants.accumulated, camera);
      } else if (!upscaleState || !upscaleState->hasGuides) {
        LLOGW("--capture needs --upscale for the inputs\n");
        ok = false;
      } else {
        const InputTextures textures = {
            .source = render,
            .target = dims,
            .diffuseAlbedo = upscaleState->guides[0],
            .specularAlbedo = upscaleState->guides[1],
            .normalRoughness = upscaleState->guides[2],
            .depth = upscaleState->depth,
            .motion = upscaleState->motion,
            .output = upscaleState->output,
        };
        readExposure();
        ok = capture->inputFrame(ctx, filmBuffer, textures, camera);
      }
      if (capture->frame() != before) {
        accumulated = 0;
      }
      if (!ok || capture->done()) {
        app.requestExit();
      }
    }
    if (exitFrame && ++frames == exitFrame) {
      app.requestExit();
    }
    if (dumpHdr && warmupFrames && readyFrames + 1 == *warmupFrames) {
      dumpFilm(ctx, wavefront.accumulatedFilm(), render, constants.accumulated, dumpHdr);
      app.requestExit();
    }
  });

  ctx->wait({});
  scene->streamer.cancel();
  upscaleState = nullptr;
  upscalerDevice = nullptr;

  VULKAN_APP_EXIT();
}
