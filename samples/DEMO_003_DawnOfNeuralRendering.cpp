/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 Dawn of Neural Rendering: one cinematic that brings together the neural techniques of the ARM_* samples on the Bistro. Dawn, still dark:
 the camera walks from the big linden tree on the square along the street and through the covered passage, stops at the Vespa at the
 door of the bistro, looks around and goes in. Einar sits at the bar drinking from a bottle; he raises his head, puts the bottle down,
 stands up and walks straight at the camera, which steps aside and, as he passes, follows him from behind. He walks out, the sun rises,
 he stops and looks up at the clouds.

 The world is the street of the pbrt-v4 Bistro with the interior of the OBJ Bistro, as ARM_005_NeuralPathTracing builds it (its loader
 is compiled in), scaled by 0.85 to the size of people. Einar is the body of ARM_007_NeuralMotion (`src/einar`), his motion generated
 by the integer MotionBricks network of `src/neural/motion/motion.bin` through the key poses of `src/dawn/dawn_scenario.bin`. His head,
 eyes, hat and hair are those of ARM_006_NeuralSkin, skinned with the weights of the body vertices they replace (`model` 2 in
 `einar_body.bin`) and rendered with its real-time skin and hair (subsurface scattering denoised by `src/neural/skin/skin_denoise.bin`),
 lit by the sun, the nearest lamp and the Neural Light Grid; `--skin-network cm|compute|graph` picks how the network runs, `--no-skin`
 keeps the head of the body. DLSS (ray reconstruction by default, `--upscaler dlss|rr`) upscales on NVIDIA, NSS elsewhere
 (`--upscaler nss`, `--nss-cm` on cooperative matrices), TAA without either; `--timings` logs the GPU time of the stages. The lighting,
 the volumetric light and the sky cover of the puddles trace rays with ray tracing pipelines where the device has them, `--ray-queries`
 traces them with ray queries in compute shaders instead. `--gi probes` lights the scene with the same probes blended trilinearly
 (without their networks, as classic irradiance probes), `--gi reference` with path-traced indirect light accumulated per pixel.

 The first stage: the scene, the camera track, the timeline and the animation, with plain shading. `--time T` starts at T seconds,
 `--pause` paused, `--no-music` silent, `--camera X Y Z TX TY TZ` a fixed camera, `--dump-camera FILE` writes the camera of every 1/60 s and
 exits, `--free` with a free camera (WASD), `--no-ui` hides the UI.
*/

#include "VulkanApp.h"

#include "DawnOfNeuralRendering/Body.h"
#include "DawnOfNeuralRendering/BottleShading.h"
#include "DawnOfNeuralRendering/CloudSky.h"
#include "DawnOfNeuralRendering/Lighting.h"
#include "DawnOfNeuralRendering/PostProcess.h"
#include "DawnOfNeuralRendering/Puddles.h"
#include "DawnOfNeuralRendering/SceneShading.h"
#include "DawnOfNeuralRendering/Story.h"
#include "DawnOfNeuralRendering/Transparency.h"
#include "DawnOfNeuralRendering/Upscaling.h"

#define MINIAUDIO_IMPLEMENTATION
#include "DawnOfNeuralRendering/Music.h"

using namespace dawn;

enum Timestamp : uint32_t {
  Timestamp_Begin = 0,
  Timestamp_SkinPrepare,
  Timestamp_GBuffer,
  Timestamp_SkinRaster,
  Timestamp_Clouds,
  Timestamp_Lighting,
  Timestamp_SkinShade,
  Timestamp_End,
  Timestamp_Count,
};

float halton(uint32_t i, uint32_t base) {
  float f = 1.0f;
  float r = 0.0f;
  for (; i; i /= base) {
    f /= float(base);
    r += f * float(i % base);
  }
  return r;
}

constexpr uint32_t kMaxTextures = 2048;
constexpr float kCutDistance = 0.5f;
constexpr float kMeterSnapSeconds = 1000.0f;
constexpr float kMaxTimeStep = 0.5f;
constexpr float kMusicFadeSeconds = 4.0f;
constexpr float kCameraFov = 55.0f;
constexpr float kCameraNear = 0.05f;
constexpr float kCameraFar = 400.0f;
constexpr float kInteriorEV = 0.8f;
constexpr float kInteriorBlend = 1.5f;
constexpr float kCaptureWarmup = 30.0f;
constexpr float kCaptureRate = 60.0f;
constexpr uint32_t kJitterPhases = 8;
const vec3 kGridMin = vec3(-24.0f, -1.0f, -22.0f);
const vec3 kGridMax = vec3(40.0f, 16.0f, 34.0f);
constexpr float kGridSpacing = 2.5f;
constexpr uint32_t kGridLevels = 2;

struct Options {
  float time = 0.0f;
  bool isFree = false;
  bool isPaused = false;
  bool hasMusic = true;
  bool hasUI = true;
  bool isTAA = true;
  bool hasSkin = true;
  bool hasTimings = false;
  bool isNssCooperative = false;
  bool hasFixedCamera = false;
  bool hasRayTracingPipelines = true;
  CameraPose fixedCamera;
  UpscaleMode upscaleMode = UpscaleMode_RayReconstruction;
  float renderScale = 0.0f;
  skin::Inference skinInference = skin::Inference_CooperativeMatrix;
  uint32_t captureFirst = 0;
  uint32_t captureCount = 0;
  std::string captureFolder;
  std::string cameraDump;
  const char* deviceName = nullptr;
  float bloom = 0.025f;
  GiMode giMode = GiMode_Neural;
};

Options parseOptions(int argc, char* argv[]) {
  Options o;
  for (int i = 1; i < argc; i++) {
    const auto is = [&](const char* name, int numValues) { return !strcmp(argv[i], name) && i + numValues < argc; };
    if (is("--time", 1)) {
      o.time = float(atof(argv[++i]));
    } else if (is("--dump-camera", 1)) {
      o.cameraDump = argv[++i];
    } else if (is("--camera", 6)) {
      o.fixedCamera = {vec3(float(atof(argv[i + 1])), float(atof(argv[i + 2])), float(atof(argv[i + 3]))),
                       vec3(float(atof(argv[i + 4])), float(atof(argv[i + 5])), float(atof(argv[i + 6])))};
      o.hasFixedCamera = true;
      i += 6;
    } else if (is("--bloom", 1)) {
      o.bloom = float(atof(argv[++i]));
    } else if (is("--no-taa", 0)) {
      o.isTAA = false;
      o.upscaleMode = UpscaleMode_TAA;
    } else if (is("--upscaler", 1)) {
      const char* name = argv[++i];
      o.upscaleMode = !strcmp(name, "dlss")  ? UpscaleMode_DLSS
                      : !strcmp(name, "rr")  ? UpscaleMode_RayReconstruction
                      : !strcmp(name, "nss") ? UpscaleMode_NSS
                                             : UpscaleMode_TAA;
    } else if (is("--nss-cm", 0)) {
      o.isNssCooperative = true;
    } else if (is("--no-skin", 0)) {
      o.hasSkin = false;
    } else if (is("--timings", 0)) {
      o.hasTimings = true;
    } else if (is("--capture", 3)) {
      o.captureFirst = uint32_t(atoi(argv[i + 1]));
      o.captureCount = uint32_t(atoi(argv[i + 2]));
      o.captureFolder = argv[i + 3];
      i += 3;
    } else if (is("--skin-network", 1)) {
      const char* name = argv[++i];
      o.skinInference = !strcmp(name, "graph")     ? skin::Inference_DataGraph
                        : !strcmp(name, "compute") ? skin::Inference_Compute
                                                   : skin::Inference_CooperativeMatrix;
    } else if (is("--device", 1)) {
      o.deviceName = argv[++i];
    } else if (is("--render-scale", 1)) {
      o.renderScale = float(atof(argv[++i]));
    } else if (is("--no-music", 0)) {
      o.hasMusic = false;
    } else if (is("--pause", 0)) {
      o.isPaused = true;
    } else if (is("--free", 0)) {
      o.isFree = true;
    } else if (is("--ray-queries", 0)) {
      o.hasRayTracingPipelines = false;
    } else if (is("--gi", 1)) {
      const char* name = argv[++i];
      o.giMode = !strcmp(name, "probes") ? GiMode_Probes : !strcmp(name, "reference") ? GiMode_Reference : GiMode_Neural;
    } else if (is("--no-ui", 0)) {
      o.hasUI = false;
    }
  }
  return o;
}

bool isDlss(UpscaleMode mode) {
  return mode == UpscaleMode_DLSS || mode == UpscaleMode_RayReconstruction;
}

bool generateMotion(VulkanApp& app, const HeroBody& body, MotionModel& model, HeroMotion& hero) {
  lvk::IContext* ctx = app.ctx_.get();
  const std::string content = app.folderContentRoot_;
  MotionScenario scenario;
  if (!loadMotionModel(app.loadFile((content + "/src/neural/motion/motion.bin").c_str()), model) ||
      !loadMotionScenario(app.loadFile((content + "/src/dawn/dawn_scenario.bin").c_str()), scenario)) {
    LLOGW("Cannot load motion.bin or dawn_scenario.bin\n");
    return false;
  }
  MotionPipelines pipelines;
  MotionCooperative stages[MotionEngine::kNumStages];
  MotionGraph graphs[MotionEngine::kNumStages];
  IMotionRuntime* runtimes[MotionEngine::kNumStages] = {};
  const bool hasCooperative = pipelines.create(ctx, model.array("EXP"));
  for (uint32_t i = 0; i != MotionEngine::kNumStages; i++) {
    if (hasCooperative) {
      stages[i].create(ctx, model.programs[i], pipelines);
      runtimes[i] = &stages[i];
    } else if (graphs[i].create(ctx, model.programs[i], model.array("EXP"))) {
      runtimes[i] = &graphs[i];
    } else {
      LLOGW("The network needs VK_KHR_cooperative_matrix with int8 matrices or VK_ARM_data_graph\n");
      return false;
    }
  }
  const double start = glfwGetTime();
  if (!hero.generate(ctx, model, scenario, runtimes) || hero.retarget.getNumJoints() != body.getNumJoints()) {
    LLOGW("Cannot generate Hero's motion\n");
    return false;
  }
  const std::vector<Vertex> face = HeroMotion::getFace(body.vertices, skin::kHiddenModel);
  const float mouthMiss = hero.getMouthMiss(body.pivots);
  const float penetration = hero.getFacePenetration(body.pivots, face);
  hero.reachMouth(body.pivots, face);
  LLOGL("Hero: the bottle misses the mouth by %.1f cm, %.1f cm after reaching, goes %.1f cm into the face, %.1f cm after reaching\n",
        100.0f * mouthMiss,
        100.0f * hero.getMouthMiss(body.pivots),
        100.0f * penetration,
        100.0f * hero.getFacePenetration(body.pivots, face));
  LLOGL("Hero: %u frames from %zu key poses in %.2f s\n", hero.numFrames(), scenario.targets.size(), glfwGetTime() - start);
  hero.settleRelease(body.pivots);
  return true;
}

void dumpCamera(const char* path, const Story& story, const HeroMotion& hero, const HeadMotion& head) {
  FILE* file = fopen(path, "w");
  for (float t = 0.0f; file && t < story.duration; t += 1.0f / 60.0f) {
    const CameraPose pose = sampleStory(story, hero, t);
    const float firstPerson = getFirstPerson(story, t);
    const HeadOffset offset = head.sample(t, firstPerson, glm::mix(0.5f, 1.0f, firstPerson));
    const vec3 look = pose.target - pose.position;
    fprintf(file,
            "%f %f %f %f %f %f %f %f %f %f %f %f\n",
            t,
            pose.position.x,
            pose.position.y,
            pose.position.z,
            offset.position.x,
            offset.position.y,
            glm::degrees(offset.yaw),
            glm::degrees(offset.pitch),
            glm::degrees(offset.roll),
            firstPerson,
            glm::degrees(atan2f(look.x, look.z)),
            glm::degrees(atan2f(look.y, glm::length(vec2(look.x, look.z)))));
  }
  if (file) {
    fclose(file);
  }
}

UpscaleMode initUpscaling(Upscaling& upscaling, VulkanApp& app, const Options& options) {
  lvk::IContext* ctx = app.ctx_.get();
  const uint32_t width = uint32_t(app.width_);
  const uint32_t height = uint32_t(app.height_);
  UpscaleMode mode = options.upscaleMode;
  if (isDlss(mode)) {
    const float scale = options.renderScale > 0.0f ? options.renderScale : Upscaling::getRenderScale(height);
    if (!upscaling.initDlss(ctx, width, height, scale, getenv("LVK_DLSS_DIR"))) {
      LLOGW("DLSS is not available, upscaling with NSS\n");
      mode = UpscaleMode_NSS;
    } else if (!upscaling.isAvailable(mode)) {
      mode = upscaling.isAvailable(UpscaleMode_RayReconstruction) ? UpscaleMode_RayReconstruction : UpscaleMode_DLSS;
    }
  }
  if (mode == UpscaleMode_NSS && !upscaling.initNss(ctx, app, width, height, options.isNssCooperative)) {
    LLOGW("NSS is not available, rendering at native resolution with TAA\n");
    mode = UpscaleMode_TAA;
  }
  if (isDlss(mode)) {
    const npt::Size source = upscaling.getSourceSize();
    LLOGL("DLSS: %ux%u -> %ux%u, %s\n",
          source.width,
          source.height,
          width,
          height,
          mode == UpscaleMode_RayReconstruction ? "ray reconstruction" : "super resolution");
  }
  return mode;
}

struct Controls {
  bool isPlaying = true;
  bool isFree = false;
  bool isTAA = true;
  UpscaleMode upscaleMode = UpscaleMode_TAA;
  float time = 0.0f;
  float speed = 1.0f;
  float exposureEV = 0.0f;
  float bloom = 0.0f;
  float musicVolume = 1.0f;
  float lookSensitivity = 4.0f;
  float moveSpeed = 3.0f;
};

void drawControls(Controls& c,
                  const Story& story,
                  const Upscaling& upscaling,
                  const SunPosition& sun,
                  const SkyModel& sky,
                  const vec3& camera,
                  const mat4& view) {
  ImGui::SetNextWindowPos({10, 10}, ImGuiCond_Once);
  ImGui::Begin("Dawn of Neural Rendering", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
  if (ImGui::Button(c.isPlaying ? "Pause" : "Play", ImVec2(6.0f * ImGui::GetFrameHeight(), 0.0f))) {
    c.isPlaying = !c.isPlaying;
  }
  ImGui::SameLine();
  ImGui::Checkbox("Free camera", &c.isFree);
  ImGui::SameLine();
  if (c.upscaleMode == UpscaleMode_NSS) {
    ImGui::TextUnformatted("NSS");
  } else if (upscaling.isUpscaling()) {
    const char* names[] = {"TAA", "DLSS", "DLSS Ray Reconstruction"};
    if (ImGui::BeginCombo("##upscaler", names[c.upscaleMode])) {
      for (const UpscaleMode mode : {UpscaleMode_DLSS, UpscaleMode_RayReconstruction}) {
        if (upscaling.isAvailable(mode) && ImGui::Selectable(names[mode], mode == c.upscaleMode)) {
          c.upscaleMode = mode;
        }
      }
      ImGui::EndCombo();
    }
  } else {
    ImGui::Checkbox("TAA", &c.isTAA);
  }
  ImGui::SliderFloat("Time", &c.time, 0.0f, story.duration, "%.1f s");
  ImGui::SliderFloat("Speed", &c.speed, 0.1f, 4.0f, "%.1fx");
  ImGui::SliderFloat("Exposure", &c.exposureEV, -4.0f, 4.0f, "%+.1f EV");
  ImGui::SliderFloat("Bloom", &c.bloom, 0.0f, 0.2f, "%.3f");
  ImGui::SliderFloat("Music", &c.musicVolume, 0.0f, 1.0f, "%.2f");
  if (c.isFree) {
    ImGui::SliderFloat("Look sensitivity", &c.lookSensitivity, 0.5f, 16.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Move speed", &c.moveSpeed, 0.2f, 20.0f, "%.1f m/s", ImGuiSliderFlags_Logarithmic);
  }
  ImGui::Text("Sun elevation %.1f deg, sun %.0f lx", glm::degrees(sun.elevation), sky.sunIlluminance.g);
  const vec3 lookAt = camera - vec3(view[0][2], view[1][2], view[2][2]);
  ImGui::Text("Camera %.2f %.2f %.2f %.2f %.2f %.2f", camera.x, camera.y, camera.z, lookAt.x, lookAt.y, lookAt.z);
  ImGui::End();
}

void drawGridProgress(const LightGrid& grid) {
  const ImVec2 size(ImGui::GetIO().DisplaySize.x, 32.0f);
  ImDrawList* drawList = ImGui::GetBackgroundDrawList();
  drawList->AddRectFilled(ImVec2(0, 0), size, ImGui::GetColorU32(ImGuiCol_FrameBg));
  drawList->AddRectFilled(ImVec2(0, 0), ImVec2(size.x * grid.getProgress(), size.y), ImGui::GetColorU32(ImGuiCol_PlotHistogram));
  char text[96] = {};
  snprintf(text,
           sizeof(text),
           grid.isBaked() ? "Lighting the Neural Light Grid... %.0f%%" : "Baking the Neural Light Grid... %.0f%%",
           100.0f * grid.getProgress());
  const ImVec2 textSize = ImGui::CalcTextSize(text);
  drawList->AddText(ImVec2(0.5f * (size.x - textSize.x), 0.5f * (size.y - textSize.y)), ImGui::GetColorU32(ImGuiCol_Text), text);
}

void saveCapture(lvk::IContext* ctx, lvk::TextureHandle texture, float exposure, float compensation, const std::string& path) {
  const lvk::Dimensions size = ctx->getDimensions(texture);
  std::vector<uint16_t> pixels(size_t(size.width) * size.height * 4);
  ctx->download(texture, {.dimensions = {size.width, size.height}}, pixels.data());
  FILE* file = fopen(path.c_str(), "wb");
  if (!file) {
    return;
  }
  const uint32_t header[2] = {size.width, size.height};
  const float exposures[2] = {exposure, compensation};
  fwrite(header, sizeof(header), 1, file);
  fwrite(exposures, sizeof(exposures), 1, file);
  fwrite(pixels.data(), sizeof(uint16_t), pixels.size(), file);
  fclose(file);
}

void require(bool isOk, const char* message) {
  if (!isOk) {
    LLOGW("%s\n", message);
    fflush(stdout);
    std::terminate();
  }
}

VULKAN_APP_MAIN {
  const Options options = parseOptions(argc, argv);
  lvk::ContextConfig contextConfig = {.enableValidationGpuAV = false,
                                      .deviceName = options.deviceName,
                                      .layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"},
                                      .initialMaxTextures = kMaxTextures};
  if (isDlss(options.upscaleMode)) {
    const std::vector<const char*> ngxExtensions = npt::getNgxDeviceExtensions(contextConfig);
    for (size_t i = 0; i != ngxExtensions.size() && i < LVK_ARRAY_NUM_ELEMENTS(contextConfig.extensionsDevice); i++) {
      contextConfig.extensionsDevice[i] = ngxExtensions[i];
    }
  }
  const VulkanAppConfig cfg{
      .width = 1920,
      .height = 1080,
      .initialCameraPos = bistro(3950, 3000, kEyeOutside),
      .initialCameraTarget = bistro(3600, 2250, 1.7f),
      .contextConfig = contextConfig,
  };
  VULKAN_APP_DECLARE(app, cfg);
  lvk::IContext* ctx = app.ctx_.get();
  const std::string content = app.folderContentRoot_;

  const npt::ContentRoot contentRoot = {.root = app.folderContentRoot_,
                                        .loadFile = [&app](const char* path) { return app.loadFile(path); }};
  BistroWorld world;
  require(world.load(ctx, contentRoot), "Cannot load the Bistro");

  HeroBody body;
  MotionModel motionModel;
  HeroMotion hero;
  require(body.load(ctx, app, options.hasSkin), "Cannot load Hero from src/einar");
  require(world.numIndices / 3 < kBodyTriangleBase, "The Bistro has too many triangles for the hero's ray tracing index");
  require(world.createDynamicTLAS(ctx, body.getInstance(ctx, {})), "Cannot create the TLAS with the hero");
  require(generateMotion(app, body, motionModel, hero), "Cannot animate Hero");
  const Story story = withFaceShot(makeStory(hero), hero);
  hero.turnHead(sampleStory(story, hero, story.looksUp, false).position, hero.getKeyFrame("look"), hero.getKeyFrame("stand"));
  const std::vector<FootStep> footSteps = findFootSteps(hero, body.pivots, story.heroStart);
  LLOGL("Hero: %zu foot steps\n", footSteps.size());
  LLOGL(
      "Story: inside at %.2f s, Hero looks up at %.2f s, stands up at %.2f s, the camera follows at %.2f s, out at %.2f s, the end at "
      "%.2f s\n",
      story.walk.getDuration(),
      story.looksUp,
      story.standUp,
      story.attach,
      story.exitTime,
      story.duration);
  HeadMotion head;
  head.build([&](float t) { return sampleStory(story, hero, t, false).position; }, story.duration);
  if (!options.cameraDump.empty()) {
    dumpCamera(options.cameraDump.c_str(), story, hero, head);
    VULKAN_APP_EXIT();
  }

  lvk::Holder<lvk::BufferHandle> bufFrame = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = sizeof(FrameData),
      .debugName = "Buffer: frame",
  });
  lvk::Holder<lvk::BufferHandle> bufBakeFrame = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = sizeof(FrameData),
      .debugName = "Buffer: NLG bake frame",
  });
  lvk::Holder<lvk::SamplerHandle> sampler = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .wrapU = lvk::SamplerWrap_Repeat,
      .wrapV = lvk::SamplerWrap_Repeat,
      .maxAnisotropic = 8,
      .debugName = "Sampler: materials",
  });

  Upscaling upscaling;
  Controls controls = {
      .isPlaying = !options.isPaused,
      .isFree = options.isFree,
      .isTAA = options.isTAA,
      .upscaleMode = initUpscaling(upscaling, app, options),
      .time = options.time,
      .bloom = options.bloom,
  };
  require(upscaling.createPipeline(kCodeComputeBindless), "Cannot create the upscaler inputs pipeline");
  const npt::Size renderSize = upscaling.isUpscaling() ? upscaling.getSourceSize()
                                                       : npt::Size{.width = uint32_t(app.width_), .height = uint32_t(app.height_)};
  GBuffer gbuffer;
  require(gbuffer.create(ctx, renderSize.width, renderSize.height, uint32_t(app.width_), uint32_t(app.height_)),
          "Cannot create the G-buffer");

  LightGrid lightGrid;
  require(lightGrid.loadGenerator(app.loadFile((content + "/src/neural/nlg/nlg.bin").c_str())), "Cannot load src/neural/nlg/nlg.bin");
  lightGrid.build(world, kGridMin, kGridMax, kGridSpacing, kGridLevels);
  lightGrid.setGiMode(options.giMode);
  require(lightGrid.create(ctx, lightGrid.getShaderPrefix(ShaderPrefix_Compute), content + "/nlg_dawn.bake"),
          "Cannot create the Neural Light Grid");
  SceneRayTracing rayTracing;
  require(rayTracing.create(ctx, lightGrid, options.hasRayTracingPipelines), "Cannot create the ray tracing shaders");
  LLOGL("Ray tracing: %s\n", rayTracing.isAvailable() ? "pipelines" : "ray queries in compute shaders");

  Transparency transparency;
  require(transparency.create(
              ctx, app.loadFile((content + "/src/neural/dfaoit/dfaoit-16x16.bin").c_str()), gbuffer.width, gbuffer.height, lightGrid),
          "Cannot create DFAOIT from src/neural/dfaoit/dfaoit-16x16.bin");
  LLOGL("Glass: %u triangles, DFAOIT %s\n",
        world.numIndices / 3 - world.firstTransparentTriangle,
        transparency.isNeural() ? "network on int8 cooperative matrices" : "with an analytic tail (no int8 cooperative matrices)");

  skin::SkinRenderer skinRenderer;
  if (options.hasSkin) {
    require(skinRenderer.init(ctx,
                              app,
                              body.vertices,
                              body.pivots.data(),
                              lightGrid.getShaderPrefix(ShaderPrefix_Compute),
                              kCodeGridProbes,
                              options.skinInference,
                              rayTracing.isAvailable()) &&
                skinRenderer.createTargets(gbuffer.width, gbuffer.height),
            "Cannot create the skin and hair of Hero from src/einar");
  }

  CloudSky cloudSky;
  require(cloudSky.load(ctx, app.loadFile((content + "/src/nvdb/clouds.nvdb").c_str()), getCloudPlaces()) &&
              cloudSky.createPipelines(ctx, std::string(kCodeComputeBindless) + kCodeFrame + kCodeSkyGLSL),
          "Cannot load the neural clouds from src/nvdb/clouds.nvdb");
  cloudSky.finishLoading(ctx);
  {
    const double decodeStart = glfwGetTime();
    cloudSky.decode(ctx);
    LLOGL("Clouds: %zu decoded by the network in %.2f s\n", cloudSky.getNumClouds(), glfwGetTime() - decodeStart);
  }
  const uint32_t cloudsWidth = (gbuffer.width + 1) / 2;
  const uint32_t cloudsHeight = (gbuffer.height + 1) / 2;
  lvk::Holder<lvk::TextureHandle> texClouds = ctx->createTexture({
      .format = lvk::Format_RGBA_F16,
      .dimensions = {cloudsWidth, cloudsHeight, 1},
      .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
      .debugName = "Texture: clouds",
  });
  lvk::Holder<lvk::TextureHandle> texCloudDistance = ctx->createTexture({
      .format = lvk::Format_RGBA_F16,
      .dimensions = {cloudsWidth, cloudsHeight, 1},
      .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
      .debugName = "Texture: cloud distance",
  });

  SceneShading sceneShading;
  Lighting lighting;
  Puddles puddles;
  BottleShading bottleShading;
  PostProcess post;
  require(sceneShading.create(ctx), "Cannot create the scene pipeline");
  require(lighting.create(ctx, rayTracing, lightGrid, gbuffer.width, gbuffer.height), "Cannot create the lighting pipeline");
  LampShadows lampShadows;
  require(lampShadows.create(ctx, rayTracing, lightGrid, world.numShadowLamps, world.numKeyShadowLamps),
          "Cannot create the lamp shadow maps");
  {
    const FrameData bakeFrame = {.sampler0 = sampler.index()};
    ctx->upload(bufFrame, &bakeFrame, sizeof(bakeFrame));
    lampShadows.bake(ctx, world.getRefs(ctx, bufFrame, lightGrid.getAddress(ctx), false));
  }
  require(puddles.create(ctx, rayTracing, lightGrid, kGridMin, kGridMax), "Cannot create the puddles");
  require(bottleShading.create(ctx, lightGrid), "Cannot create the bottle");
  require(post.create(ctx, rayTracing, lightGrid), "Cannot create the post-processing pipelines");
  GlassReflections glass;
  require(glass.create(ctx, rayTracing, lightGrid, gbuffer.width, gbuffer.height), "Cannot create the glass reflections");

  Music music;
  if (options.hasMusic && !music.load(app.loadFile((content + "/src/dawn/dawn_music.flac").c_str()))) {
    LLOGW("No music: cannot load or play src/dawn/dawn_music.flac\n");
  }
  {
    const SunPosition end = getSun(story, story.duration);
    SkyModel bakeSky;
    bakeSky.compute(end.skyElevation, end.azimuth, kTurbidity, kGroundAlbedo);
    bakeSky.sunDirection = DawnSky::getSunDirection(end);
    const FrameData bakeFrame = {
        .sky = getSkyFrame(bakeSky, vec3(0.0f)),
        .worldScale = kWorldScale,
        .lampNits = kLampNits,
        .sampler0 = sampler.index(),
    };
    ctx->upload(bufBakeFrame, &bakeFrame, sizeof(bakeFrame));
  }
  if (controls.isFree) {
    const CameraPose pose = sampleStory(story, hero, controls.time);
    app.positioner_.lookAt(pose.position, pose.target, vec3(0.0f, 1.0f, 0.0f));
  }

  DawnSky dawnSky;
  float endTime = 0.0f;
  bool wasFree = controls.isFree;
  uint32_t frameIndex = 0;
  uint32_t numLoadedFrames = 0;
  bool hasHistory = false;
  bool hasResolvedHistory = false;
  float previousTime = 0.0f;
  mat4 previousViewProj = mat4(1.0f);
  vec3 previousCameraPosition = vec3(0.0f);
  std::vector<mat4> joints;
  GPUStageTimer gpuTimer;
  gpuTimer.create(ctx, Timestamp_Count);
  const float captureTime = controls.time;

  app.run([&](ldr::Span<const RenderView> views, float wallSeconds) {
    const float deltaSeconds = options.captureCount ? 1.0f / kCaptureRate : wallSeconds;
    world.update(ctx);
    const bool isTexturing = world.streamer.numRemaining() > 0;
    const bool isLoading = isTexturing || !lightGrid.isConverged();
    if (controls.isPlaying && !isLoading) {
      controls.time = std::min(controls.time + deltaSeconds * controls.speed, story.duration);
    }
    if (options.captureCount && controls.isPlaying) {
      const float captured = float(int64_t(numLoadedFrames) - int64_t(options.captureFirst)) + kCaptureWarmup;
      controls.time = captureTime + std::max(captured, 0.0f) / kCaptureRate;
    }
    const float time = controls.time;
    endTime = time >= story.duration ? endTime + (controls.isPlaying ? deltaSeconds : 0.0f) : 0.0f;
    music.update(time + endTime,
                 controls.isPlaying && !isLoading,
                 controls.musicVolume * glm::clamp(1.0f - endTime / kMusicFadeSeconds, 0.0f, 1.0f));

    const bool isFree = controls.isFree;
    const CameraPose pose = options.hasFixedCamera ? options.fixedCamera : sampleStory(story, hero, time);
    if (isFree && !wasFree) {
      app.positioner_.lookAt(pose.position, pose.target, vec3(0.0f, 1.0f, 0.0f));
    }
    wasFree = isFree;
    app.positioner_.mouseSpeed_ = controls.lookSensitivity;
    app.positioner_.maxSpeed_ = controls.moveSpeed;
    const float firstPerson = getFirstPerson(story, time);
    const bool isSteady = options.hasFixedCamera || isFaceShot(story, time);
    const HeadOffset offset = isSteady ? HeadOffset{} : head.sample(time, firstPerson, glm::mix(0.5f, 1.0f, firstPerson));
    const vec3 forward = glm::normalize(pose.target - pose.position);
    const vec3 right = glm::normalize(glm::cross(forward, vec3(0.0f, 1.0f, 0.0f)));
    const vec3 eye = pose.position + right * offset.position.x + vec3(0.0f, offset.position.y, 0.0f);
    const mat4 shake = glm::rotate(mat4(1.0f), offset.roll, vec3(0.0f, 0.0f, 1.0f)) *
                       glm::rotate(mat4(1.0f), offset.pitch, vec3(1.0f, 0.0f, 0.0f)) *
                       glm::rotate(mat4(1.0f), offset.yaw, vec3(0.0f, 1.0f, 0.0f));
    const vec3 cameraPosition = isFree ? app.camera_.getPosition() : eye;
    const mat4 view = isFree ? app.camera_.getViewMatrix() : shake * glm::lookAt(eye, eye + forward, vec3(0.0f, 1.0f, 0.0f));
    const mat4 proj = glm::perspective(glm::radians(kCameraFov), views[0].aspectRatio, kCameraNear, kCameraFar);

    const bool isUpscaling = upscaling.isUpscaling();
    const bool isTAA = controls.isTAA;
    const uint32_t jitterPhase = frameIndex % kJitterPhases + 1;
    const vec2 jitter = isUpscaling ? upscaling.getJitter(frameIndex)
                        : isTAA     ? vec2(halton(jitterPhase, 2), halton(jitterPhase, 3)) - 0.5f
                                    : vec2(0.0f);
    float measuredExposure = 0.0f;
    memcpy(&measuredExposure, ctx->getMappedPtr(gbuffer.exposure), sizeof(measuredExposure));
    const float preExposure = measuredExposure > 0.0f ? measuredExposure : 1.0f;
    const mat4 jitterMatrix = glm::translate(mat4(1.0f), vec3(2.0f * jitter.x / gbuffer.width, 2.0f * jitter.y / gbuffer.height, 0.0f));
    const mat4 viewProjUnjittered = proj * view;
    const mat4 viewProj = jitterMatrix * viewProjUnjittered;
    const bool isCut = glm::distance(cameraPosition, previousCameraPosition) > kCutDistance;
    const bool isContinuous = hasHistory && fabsf(time - previousTime) < kMaxTimeStep && !isCut;
    const bool isResolvedHistoryValid = isContinuous && hasResolvedHistory;
    const mat4 previousViewProjFrame = hasHistory ? previousViewProj : viewProjUnjittered;
    const mat4 viewProjInverse = mat4(glm::inverse(glm::dmat4(viewProj)));
    const mat4 reprojection = mat4(glm::dmat4(previousViewProj) * glm::inverse(glm::dmat4(viewProj)));
    const glm::dmat4 projRotation = glm::dmat4(proj) * glm::dmat4(glm::dmat3(glm::dmat4(view)));
    const mat4 skyRays = mat4(glm::inverse(glm::dmat4(jitterMatrix) * projRotation));
    previousCameraPosition = cameraPosition;
    previousViewProj = viewProjUnjittered;
    previousTime = time;
    hasHistory = true;
    hasResolvedHistory = isTAA || isUpscaling;

    const SunPosition sun = getSun(story, time);
    dawnSky.update(sun);
    const SkyModel& sky = dawnSky.sky;
    const float heroFrame = (time - story.heroStart) * 30.0f;
    hero.getJoints(heroFrame, body.pivots, joints);
    const mat4 bottle = hero.getBottle(heroFrame, joints, body.pivots);
    const vec3 headAnchor = body.getHead(joints);

    const FrameData frameData = {
        .viewProj = viewProj,
        .viewProjInverse = viewProjInverse,
        .viewProjUnjittered = viewProjUnjittered,
        .previousViewProj = previousViewProjFrame,
        .skyRays = skyRays,
        .camera = vec4(cameraPosition, 0.0f),
        .sky = getSkyFrame(sky, dawnSky.cloudSun),
        .worldScale = kWorldScale,
        .lampNits = kLampNits,
        .preExposure = preExposure,
        .sampler0 = sampler.index(),
        .frameIndex = frameIndex++,
        .mipBias = isUpscaling ? log2f(float(gbuffer.width) / float(gbuffer.outputWidth)) : 0.0f,
        .body = body.getTextures(),
        .skyCover = puddles.getSkyCover(),
        .glass = glass.getFrame(gbuffer.depth, lighting.getVisibility()),
        .texLampShadows = lampShadows.getFillTexture().index(),
        .numShadowLamps = lampShadows.getNumLamps(),
        .texKeyLampShadows = lampShadows.getKeyTexture().index(),
        .numKeyShadowLamps = lampShadows.getNumKeyLamps(),
    };
    const SceneRefs scene = world.getRefs(ctx, bufFrame, lightGrid.getAddress(ctx), false);
    const SceneRefs sceneWithHero = world.getRefs(ctx, bufFrame, lightGrid.getAddress(ctx), true);
    lvk::ICommandBuffer& updates = ctx->acquireCommandBuffer();
    updates.cmdUpdateBuffer(bufFrame, 0, sizeof(frameData), &frameData);
    bottleShading.update(updates, bottle, time, hero.getBottleFill(heroFrame));
    puddles.update(updates, footSteps, time);
    body.update(updates, joints);
    gpuTimer.beginFrame(updates, frameIndex);
    const lvk::SubmitHandle updatesSubmit = ctx->submit(updates);
    lvk::SubmitHandle probesSubmit;
    if (!isTexturing) {
      lvk::ICommandBuffer& probes = ctx->acquireCommandBuffer(true);
      lightGrid.record(ctx, probes, scene, ctx->gpuAddress(bufBakeFrame), frameIndex, sky.sunDirection, updatesSubmit);
      probesSubmit = ctx->submit(probes);
    }
    lvk::ICommandBuffer& raster = ctx->acquireCommandBuffer();
    const skin::SkinFrameInput skinInput = {
        .view = view,
        .proj = proj,
        .previousViewProj = previousViewProjFrame,
        .jitter = jitter,
        .anchor = headAnchor,
        .joints = body.getJoints(),
        .frameIndex = frameIndex,
        .scale = preExposure,
        .lights = skinRenderer.pickLights(world.lamps, headAnchor, sky.sunDirection, sky.sunIlluminance),
        .sceneFrame = scene.frame,
        .nlg = scene.nlg,
        .nlgLighting = lightGrid.getLighting(),
        .worldVertices = scene.vertices,
        .worldIndices = scene.indices,
        .worldMaterials = scene.materials,
        .worldParams = scene.params,
        .worldTLAS = scene.tlas,
        .worldSampler = sampler.index(),
        .isHistoryValid = isContinuous,
    };
    if (options.hasSkin) {
      skinRenderer.prepare(raster, skinInput, gbuffer.depth);
    }
    gpuTimer.timestamp(raster, Timestamp_SkinPrepare);

    if (!isTexturing) {
      puddles.recordSkyCover(raster, scene);
    }
    raster.cmdBeginRendering(GBuffer::renderPass(), gbuffer.framebuffer(), {.sampledImages = {puddles.getSkyCoverTexture()}});
    raster.cmdBindViewport(gbuffer.getViewport());
    raster.cmdBindScissorRect(gbuffer.getScissor());
    raster.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
    sceneShading.draw(ctx, raster, world, bufFrame, puddles.getRippleBuffer());
    body.draw(ctx, raster, bufFrame);
    raster.cmdEndRendering();
    gpuTimer.timestamp(raster, Timestamp_GBuffer);
    ctx->submit(raster);

    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    if (options.hasSkin) {
      skinRenderer.updateProbeLighting(buffer, skinInput);
      skinRenderer.rasterize(buffer, gbuffer);
    }
    gpuTimer.timestamp(buffer, Timestamp_SkinRaster);
    cloudSky.updateLight(buffer, sky.sunDirection, frameIndex);
    cloudSky.march(buffer,
                   scene.frame,
                   texClouds,
                   texCloudDistance,
                   cloudsWidth,
                   cloudsHeight,
                   2.0f * tanf(0.5f * glm::radians(kCameraFov)) / float(cloudsHeight));
    gpuTimer.timestamp(buffer, Timestamp_Clouds);
    body.updateRayTracing(ctx, buffer, joints);
    world.updateDynamicTLAS(buffer, body.getInstance(ctx, joints));
    lighting.record(buffer,
                    gbuffer,
                    sceneWithHero,
                    texClouds,
                    lightGrid.getLighting(),
                    lampShadows.getKeyTexture(),
                    lampShadows.getFillTexture(),
                    probesSubmit,
                    isContinuous,
                    2.0f * tanf(0.5f * glm::radians(kCameraFov)) / float(gbuffer.height));
    gpuTimer.timestamp(buffer, Timestamp_Lighting);
    if (options.hasSkin) {
      skinRenderer.shade(buffer, gbuffer, gbuffer.hdr, 1.0f);
    }
    for (uint32_t layer = 0; layer != kGlassLayers; layer++) {
      glass.beginSurfaces(buffer, gbuffer.depth, layer);
      transparency.drawGlassSurfaces(
          buffer, scene, world.indices, world.firstTransparentTriangle * 3, world.numIndices - world.firstTransparentTriangle * 3, layer);
      bottleShading.drawGlassSurface(ctx, buffer, scene, layer);
      glass.endSurfaces(buffer);
    }
    glass.trace(buffer, sceneWithHero, lightGrid.getLighting());
    lvk::TextureHandle glassTextures[kGlassSampledTextures];
    glass.getSampledTextures(lighting.getVisibility(), glassTextures);
    buffer.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}},
                                             .depth = {.loadOp = lvk::LoadOp_Load, .storeOp = lvk::StoreOp_Store}},
                             lvk::Framebuffer{.color = {{.texture = gbuffer.hdr}}, .depthStencil = {.texture = gbuffer.depth}},
                             {.sampledImages = {glassTextures, kGlassSampledTextures}, .buffers = {lightGrid.getLighting()}});
    buffer.cmdBindViewport(gbuffer.getViewport());
    buffer.cmdBindScissorRect(gbuffer.getScissor());
    buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = false});
    bottleShading.draw(ctx, buffer, scene);
    buffer.cmdEndRendering();
    gpuTimer.timestamp(buffer, Timestamp_SkinShade);

    transparency.render(ctx,
                        buffer,
                        gbuffer,
                        scene,
                        world.indices,
                        world.firstTransparentTriangle * 3,
                        world.numIndices - world.firstTransparentTriangle * 3,
                        gbuffer.hdr,
                        glass,
                        lighting.getVisibility(),
                        preExposure);
    post.recordAtmosphere(buffer,
                          gbuffer,
                          sceneWithHero,
                          world.interiorMin,
                          world.interiorMax,
                          transparency.getOutput(),
                          lightGrid.getLighting(),
                          preExposure);
    if (isUpscaling) {
      upscaling.record(
          buffer,
          controls.upscaleMode,
          {
              .previousFromCamera = mat4(glm::dmat4(previousViewProjFrame) * glm::translate(glm::dmat4(1.0), glm::dvec3(cameraPosition))),
              .cameraFromClip = mat4(glm::inverse(projRotation)),
              .camera = vec4(cameraPosition, 1.0f),
              .color = gbuffer.composite,
              .depth = gbuffer.depth,
              .motion = gbuffer.motion,
              .diffuse = gbuffer.diffuse,
              .normal = gbuffer.normal,
              .specular = gbuffer.specular,
              .cloudDistance = texCloudDistance,
              .jitter = jitter,
              .nearPlane = kCameraNear,
              .farPlane = kCameraFar,
              .fovY = glm::radians(kCameraFov),
              .preExposure = preExposure,
              .deltaSeconds = deltaSeconds,
              .reset = !isResolvedHistoryValid,
          });
    }
    const lvk::TextureHandle resolved = isUpscaling ? upscaling.getOutput()
                                        : isTAA
                                            ? post.recordTemporal(ctx, buffer, gbuffer, reprojection, frameIndex, isResolvedHistoryValid)
                                            : lvk::TextureHandle(gbuffer.composite);
    const lvk::TextureHandle metered = isUpscaling ? lvk::TextureHandle(gbuffer.composite) : resolved;
    const float meterSeconds = !isContinuous ? kMeterSnapSeconds : controls.isPlaying ? deltaSeconds : 1.0f;
    post.recordMeter(ctx, buffer, gbuffer, metered, meterSeconds, preExposure);
    post.recordBloom(buffer, gbuffer, resolved);

    const vec3 insideBy = glm::min(cameraPosition - world.interiorMin, world.interiorMax - cameraPosition);
    const float interiorEV = kInteriorEV * glm::smoothstep(0.0f, kInteriorBlend, std::min(insideBy.x, std::min(insideBy.y, insideBy.z)));
    const float compensation = exp2f(controls.exposureEV + interiorEV) / preExposure;
    const lvk::Framebuffer framebuffer = {.color = {{.texture = ctx->getCurrentSwapchainTexture()}}};
    post.beginPresent(ctx, buffer, gbuffer, framebuffer, resolved, compensation, controls.bloom);
    app.imgui_->beginFrame(framebuffer);
    if (options.hasUI) {
      drawControls(controls, story, upscaling, sun, sky, cameraPosition, view);
      world.streamer.drawLoadingProgress();
      if (!isTexturing && !lightGrid.isConverged()) {
        drawGridProgress(lightGrid);
      }
    }
    app.drawFPS();
    app.imgui_->endFrame(buffer);
    buffer.cmdEndRendering();
    gpuTimer.timestamp(buffer, Timestamp_End);
    const lvk::SubmitHandle submitted = ctx->submit(buffer, ctx->getCurrentSwapchainTexture());
    lightGrid.finishFrame(ctx, probesSubmit.empty() ? submitted : probesSubmit);

    const uint32_t captureIndex = numLoadedFrames - options.captureFirst;
    const bool isCapturing = options.captureCount && !isLoading && numLoadedFrames >= options.captureFirst &&
                             captureIndex < options.captureCount;
    numLoadedFrames += isLoading ? 0 : 1;
    if (isCapturing) {
      ctx->wait(submitted);
      float exposure = 0.0f;
      memcpy(&exposure, ctx->getMappedPtr(gbuffer.exposure), sizeof(exposure));
      char name[64];
      snprintf(name, sizeof(name), "/frame_%04u.bin", captureIndex);
      saveCapture(ctx, resolved, exposure, compensation, options.captureFolder + name);
      if (captureIndex + 1 == options.captureCount) {
        app.requestExit();
      }
    }
    gpuTimer.endFrame(ctx);
    if (options.hasTimings && gpuTimer.isMeasuring && frameIndex % 120 == 0) {
      LLOGL(
          "GPU ms: frame %.2f, skin prepare %.2f, G-buffer %.2f, probes wait and skin raster %.2f, clouds %.2f, lighting %.2f, skin "
          "shading "
          "%.2f, rest %.2f\n",
          gpuTimer.frameTime,
          gpuTimer.stageTime[Timestamp_SkinPrepare],
          gpuTimer.stageTime[Timestamp_GBuffer],
          gpuTimer.stageTime[Timestamp_SkinRaster],
          gpuTimer.stageTime[Timestamp_Clouds],
          gpuTimer.stageTime[Timestamp_Lighting],
          gpuTimer.stageTime[Timestamp_SkinShade],
          gpuTimer.stageTime[Timestamp_End]);
    }
  });

  world.streamer.cancel();
  VULKAN_APP_EXIT();
}
