/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Wavefront.h"

#include <algorithm>
#include <cstring>

#include <minilog/minilog.h>

namespace npt {

namespace {

constexpr uint64_t kPathReservoirSize = 64;
constexpr uint64_t kGSampleSize = 52;
constexpr uint64_t kSurfaceSize = 32;
constexpr uint64_t kReservoirSize = 32;
constexpr uint64_t kRayItemSize = 148;
constexpr uint64_t kHitItemSize = 20;
constexpr uint64_t kMissItemSize = 4;
constexpr uint64_t kShadowItemSize = 112;
constexpr uint32_t kMapProbes = 1u << 16;
constexpr uint64_t kMapBins = 64;
constexpr uint64_t kMapEntrySize = 16;
constexpr uint32_t kNegativeOneBits = 0xBF800000u;
constexpr uint32_t kCacheCapacity = 1u << 21;
constexpr uint64_t kPixelSize = 16;
constexpr size_t kTraceArgsOffset = 20;
constexpr size_t kHitArgsOffset = 32;
constexpr size_t kMissArgsOffset = 44;
constexpr size_t kShadowArgsOffset = 56;
constexpr size_t kCountersSize = 80;

const char* kWaveLabels[] = {"Bounce 0", "Bounce 1", "Bounce 2", "Bounce 3", "Bounce 4", "Bounce 5", "Bounce 6", "Bounce 7"};

constexpr uint32_t kColorCyan = 0x00ffffff;
constexpr uint32_t kColorYellow = 0xffff00ff;
constexpr uint32_t kColorOrange = 0xff8000ff;
constexpr uint32_t kColorGreen = 0x00ff00ff;
constexpr uint32_t kColorWhite = 0xffffffff;
constexpr uint32_t kColorBlue = 0x0000ffff;
constexpr uint32_t kColorRed = 0xff0000ff;
constexpr uint32_t kColorPurple = 0x8000ffff;
constexpr uint32_t kColorMagenta = 0xff00ffff;

constexpr uint64_t rayCapacity(uint64_t pixels) {
  return pixels + pixels / 2 + kMapProbes;
}

struct DenoiseConstants {
  uint64_t gCur = 0;
  uint64_t gPrev = 0;
  uint64_t illumination = 0;
  uint64_t historyCur = 0;
  uint64_t historyPrev = 0;
  uint64_t momentsCur = 0;
  uint64_t momentsPrev = 0;
  uint64_t ping = 0;
  uint64_t pong = 0;
  uint64_t filter = 0;
  uint64_t specular = 0;
  uint64_t illuminationSpec = 0;
  uint64_t historySpecCur = 0;
  uint64_t historySpecPrev = 0;
  uint64_t momentsSpecCur = 0;
  uint64_t momentsSpecPrev = 0;
  uint64_t pingSpec = 0;
  uint64_t pongSpec = 0;
  uint64_t stillCur = 0;
  uint64_t stillPrev = 0;
  uint64_t guide = 0;
  float prevCamPos[4] = {};
  float prevCamForward[4] = {};
  float prevCamRight[4] = {};
  float prevCamUp[4] = {};
  uint32_t enabled = 0;
  uint32_t historyValid = 0;
  uint32_t cameraMoved = 0;
  uint32_t iterations = 0;
  uint32_t debugChannel = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(DenoiseConstants) == 256);

struct RestirConstants {
  uint64_t surfaceCur = 0;
  uint64_t surfacePrev = 0;
  uint64_t initial = 0;
  uint64_t temporal = 0;
  uint64_t finalCur = 0;
  uint64_t finalPrev = 0;
  uint64_t pathRis = 0;
  uint64_t pathTemporal = 0;
  uint64_t pathFinalCur = 0;
  uint64_t pathFinalPrev = 0;
  float prevCamPos[4] = {};
  float prevCamForward[4] = {};
  float prevCamRight[4] = {};
  float prevCamUp[4] = {};
  uint32_t enabled = 0;
  uint32_t candidates = 0;
  uint32_t neighbors = 0;
  uint32_t temporalReuse = 0;
  uint32_t historyValid = 0;
  uint32_t cameraMoved = 0;
  float radius = 0.0f;
  uint32_t pathEnabled = 0;
  uint32_t pathNeighbors = 0;
  uint32_t pathTemporalReuse = 0;
  uint32_t pad0 = 0;
  uint32_t pad1 = 0;
};

static_assert(sizeof(RestirConstants) == 192);

struct WavePush {
  uint64_t frame = 0;
  uint32_t wave = 0;
  uint32_t stage = 0;
  uint32_t pathPass = 0;
  uint32_t pathPasses = 0;
};

static_assert(sizeof(WavePush) == 24);

void copy4(float dst[4], const float src[4]) {
  memcpy(dst, src, 4 * sizeof(float));
}

struct Queues {
  uint64_t pixels = 0;
  lvk::Holder<lvk::BufferHandle> rays0;
  lvk::Holder<lvk::BufferHandle> rays1;
  lvk::Holder<lvk::BufferHandle> hits;
  lvk::Holder<lvk::BufferHandle> misses;
  lvk::Holder<lvk::BufferHandle> shadows;
  lvk::Holder<lvk::BufferHandle> radiance;
  lvk::Holder<lvk::BufferHandle> split;
  lvk::Holder<lvk::BufferHandle> accum;
  lvk::Holder<lvk::BufferHandle> surfaces[2];
  lvk::Holder<lvk::BufferHandle> initial;
  lvk::Holder<lvk::BufferHandle> temporal;
  lvk::Holder<lvk::BufferHandle> finals[2];
  lvk::Holder<lvk::BufferHandle> pathRis;
  lvk::Holder<lvk::BufferHandle> pathTemporal;
  lvk::Holder<lvk::BufferHandle> pathFinals[2];
  lvk::Holder<lvk::BufferHandle> g[2];
  lvk::Holder<lvk::BufferHandle> illumination;
  lvk::Holder<lvk::BufferHandle> history[2];
  lvk::Holder<lvk::BufferHandle> moments[2];
  lvk::Holder<lvk::BufferHandle> ping;
  lvk::Holder<lvk::BufferHandle> pong;
  lvk::Holder<lvk::BufferHandle> filter;
  lvk::Holder<lvk::BufferHandle> specular;
  lvk::Holder<lvk::BufferHandle> illuminationSpec;
  lvk::Holder<lvk::BufferHandle> historySpec[2];
  lvk::Holder<lvk::BufferHandle> momentsSpec[2];
  lvk::Holder<lvk::BufferHandle> pingSpec;
  lvk::Holder<lvk::BufferHandle> pongSpec;
  lvk::Holder<lvk::BufferHandle> still[2];
  lvk::Holder<lvk::BufferHandle> guide;
};

struct RadianceCache {
  lvk::Holder<lvk::BufferHandle> keys;
  lvk::Holder<lvk::BufferHandle> frames;
  lvk::Holder<lvk::BufferHandle> accum;
  lvk::Holder<lvk::BufferHandle> resolved;
  uint64_t addresses[4] = {};
  uint32_t frame = 0;
  bool cleared = false;
  lvk::Holder<lvk::ComputePipelineHandle> resolve;
};

struct PortalLightField {
  uint32_t texels = 0;
  lvk::Holder<lvk::BufferHandle> map;
  lvk::Holder<lvk::BufferHandle> cdf;
  lvk::Holder<lvk::BufferHandle> probes;
  uint64_t addresses[3] = {};
  uint32_t probeBase = 0;
  uint32_t probeCount = 0;
  bool cleared = false;
};

} // namespace

struct Wavefront::Impl {
  lvk::IContext* ctx = nullptr;
  RadianceCache cache;
  std::unique_ptr<PortalLightField> lightField;
  lvk::Holder<lvk::ComputePipelineHandle> portalProbe;
  lvk::Holder<lvk::ComputePipelineHandle> portalResolve;
  lvk::Holder<lvk::ComputePipelineHandle> portalCdf;
  std::unique_ptr<Queues> queues;
  lvk::Holder<lvk::BufferHandle> counters;
  lvk::Holder<lvk::BufferHandle> frame;
  uint64_t frameAddress = 0;
  lvk::Holder<lvk::ComputePipelineHandle> camera;
  lvk::Holder<lvk::ComputePipelineHandle> args;
  lvk::Holder<lvk::ComputePipelineHandle> shade;
  lvk::Holder<lvk::ComputePipelineHandle> miss;
  lvk::Holder<lvk::ComputePipelineHandle> resolve;
  lvk::Holder<lvk::ComputePipelineHandle> meter;
  lvk::Holder<lvk::ComputePipelineHandle> expose;
  lvk::Holder<lvk::ShaderModuleHandle> traceModules[4];
  lvk::Holder<lvk::ShaderModuleHandle> shadowModules[4];
  lvk::Holder<lvk::RayTracingPipelineHandle> trace;
  lvk::Holder<lvk::RayTracingPipelineHandle> shadow;
  // without ray tracing pipelines (e.g. Mali GPUs), the trace and shadow waves run as compute shaders with ray queries
  bool rayQueryTrace = false;
  lvk::Holder<lvk::ComputePipelineHandle> traceQuery;
  lvk::Holder<lvk::ComputePipelineHandle> shadowQuery;
  lvk::Holder<lvk::BufferHandle> restir;
  uint64_t restirAddress = 0;
  lvk::Holder<lvk::ComputePipelineHandle> diInitial;
  lvk::Holder<lvk::ComputePipelineHandle> diTemporal;
  lvk::Holder<lvk::ComputePipelineHandle> diSpatial;
  lvk::Holder<lvk::ComputePipelineHandle> diShade;
  lvk::Holder<lvk::ComputePipelineHandle> ptTemporal;
  lvk::Holder<lvk::ComputePipelineHandle> ptSpatial;
  lvk::Holder<lvk::ComputePipelineHandle> ptShade;
  lvk::Holder<lvk::ComputePipelineHandle> dnPrepare;
  lvk::Holder<lvk::ComputePipelineHandle> dnTemporal;
  lvk::Holder<lvk::ComputePipelineHandle> dnVariance;
  lvk::Holder<lvk::ComputePipelineHandle> dnAtrous;
  lvk::Holder<lvk::ComputePipelineHandle> dnGuide;
  lvk::Holder<lvk::ComputePipelineHandle> dnRemodulate;
  lvk::Holder<lvk::ComputePipelineHandle> dnStill;
  lvk::Holder<lvk::BufferHandle> denoise;
  uint64_t denoiseAddress = 0;
  uint32_t parity = 0;

  lvk::Holder<lvk::RayTracingPipelineHandle> createTracePipeline(const ShaderLibrary& shaders,
                                                                 lvk::Holder<lvk::ShaderModuleHandle> (&stages)[4],
                                                                 const char* prefix,
                                                                 const char* debugName) const {
    const std::string name(prefix);
    stages[0] = shaders.createModule((name + ".rgen").c_str(), lvk::Stage_RayGen, debugName);
    stages[1] = shaders.createModule((name + ".rmiss").c_str(), lvk::Stage_Miss, debugName);
    stages[2] = shaders.createModule((name + ".rchit").c_str(), lvk::Stage_ClosestHit, debugName);
    stages[3] = shaders.createModule((name + ".rahit").c_str(), lvk::Stage_AnyHit, debugName);
    for (const lvk::Holder<lvk::ShaderModuleHandle>& module : stages) {
      if (!module.valid()) {
        return {};
      }
    }
    return ctx->createRayTracingPipeline({
        .smRayGen = {lvk::ShaderModuleHandle(stages[0])},
        .smMiss = {lvk::ShaderModuleHandle(stages[1])},
        .hitGroups = {lvk::RayTracingHitGroupDesc{.smClosestHit = stages[2], .smAnyHit = stages[3]}},
        .opacityMicromaps = shaders.opacityMicromaps(),
        .debugName = debugName,
    });
  }

  void traceWave(lvk::ICommandBuffer& cmd,
                 lvk::RayTracingPipelineHandle pipeline,
                 lvk::ComputePipelineHandle query,
                 const WavePush& push,
                 size_t argsOffset) const {
    if (rayQueryTrace) {
      cmd.cmdBindComputePipeline(query);
      cmd.cmdPushConstants(push);
      cmd.cmdDispatchIndirect(counters, argsOffset);
      barrierComputeToCompute(cmd);
      return;
    }
    cmd.cmdBindRayTracingPipeline(pipeline);
    cmd.cmdPushConstants(push);
    cmd.cmdTraceRaysIndirect(counters, argsOffset);
    barrierRayTracingToCompute(cmd);
  }

  void recordWaves(lvk::ICommandBuffer& cmd, uint32_t waves, uint32_t pathPass, uint32_t pathPasses) const {
    for (uint32_t wave = 0; wave != waves; wave++) {
      const WavePush push[3] = {
          {.frame = frameAddress, .wave = wave, .stage = 0, .pathPass = pathPass, .pathPasses = pathPasses},
          {.frame = frameAddress, .wave = wave, .stage = 1, .pathPass = pathPass, .pathPasses = pathPasses},
          {.frame = frameAddress, .wave = wave, .stage = 2, .pathPass = pathPass, .pathPasses = pathPasses},
      };
      cmd.cmdPushDebugGroupLabel(wave < LVK_ARRAY_NUM_ELEMENTS(kWaveLabels) ? kWaveLabels[wave] : "Bounce 8+", kColorBlue);
      cmd.cmdBindComputePipeline(args);
      cmd.cmdPushConstants(push[0]);
      cmd.cmdDispatch({1, 1, 1});
      barrierComputeToRayTracing(cmd);
      cmd.cmdPushDebugGroupLabel("Trace", kColorRed);
      traceWave(cmd, trace, traceQuery, push[0], kTraceArgsOffset);
      cmd.cmdPopDebugGroupLabel();
      cmd.cmdBindComputePipeline(args);
      cmd.cmdPushConstants(push[1]);
      cmd.cmdDispatch({1, 1, 1});
      barrierComputeToCompute(cmd);
      cmd.cmdPushDebugGroupLabel("Shade", kColorPurple);
      cmd.cmdBindComputePipeline(shade);
      cmd.cmdPushConstants(push[0]);
      cmd.cmdDispatchIndirect(counters, kHitArgsOffset);
      cmd.cmdBindComputePipeline(miss);
      cmd.cmdPushConstants(push[0]);
      cmd.cmdDispatchIndirect(counters, kMissArgsOffset);
      barrierComputeToCompute(cmd);
      cmd.cmdPopDebugGroupLabel();
      cmd.cmdBindComputePipeline(args);
      cmd.cmdPushConstants(push[2]);
      cmd.cmdDispatch({1, 1, 1});
      barrierComputeToRayTracing(cmd);
      cmd.cmdPushDebugGroupLabel("Shadow rays", kColorMagenta);
      traceWave(cmd, shadow, shadowQuery, push[0], kShadowArgsOffset);
      cmd.cmdPopDebugGroupLabel();
      cmd.cmdPopDebugGroupLabel();
    }
  }
};

Wavefront::Wavefront() : impl_(std::make_unique<Impl>()) {}

Wavefront::~Wavefront() = default;

bool Wavefront::init(lvk::IContext* ctx, const ShaderLibrary& shaders) {
  Impl& w = *impl_;
  w.ctx = ctx;
  w.counters = createStorageBuffer(ctx, kCountersSize, nullptr, "Buffer: wavefront queue counters", lvk::BufferUsageBits_Indirect);
  w.frame = createStorageBuffer(ctx, sizeof(FrameConstants), nullptr, "Buffer: frame constants");
  w.restir = createStorageBuffer(ctx, sizeof(RestirConstants), nullptr, "Buffer: ReSTIR constants");
  w.denoise = createStorageBuffer(ctx, sizeof(DenoiseConstants), nullptr, "Buffer: denoiser constants");
  w.frameAddress = ctx->gpuAddress(w.frame);
  w.restirAddress = ctx->gpuAddress(w.restir);
  w.denoiseAddress = ctx->gpuAddress(w.denoise);

  w.shade = shaders.createCompute("shade.comp", "restir: shade hits", true);
  w.diInitial = shaders.createCompute("di_initial.comp", "restir: DI initial candidates", true);
  w.diTemporal = shaders.createCompute("di_temporal.comp", "restir: DI temporal reuse", true);
  w.diSpatial = shaders.createCompute("di_spatial.comp", "restir: DI spatial reuse", true);
  w.diShade = shaders.createCompute("di_shade.comp", "restir: DI shade", true);
  w.ptTemporal = shaders.createCompute("pt_temporal.comp", "restir: PT temporal reuse", true);
  w.ptSpatial = shaders.createCompute("pt_spatial.comp", "restir: PT spatial reuse", true);
  w.ptShade = shaders.createCompute("pt_shade.comp", "restir: PT shade", true);
  w.portalProbe = shaders.createCompute("portal_probe.comp", "restir: window probes", true);
  w.rayQueryTrace = !rayTracingPipelinesEnabled();
  if (w.rayQueryTrace) {
    w.traceQuery = shaders.createCompute("trace_rq.comp", "restir: trace (ray query)", true);
    w.shadowQuery = shaders.createCompute("shadow_rq.comp", "restir: shadow rays (ray query)", true);
    w.args = shaders.createCompute("queue_args_rq.comp", "restir: queue arguments");
  } else {
    w.trace = w.createTracePipeline(shaders, w.traceModules, "trace", "restir: trace");
    w.shadow = w.createTracePipeline(shaders, w.shadowModules, "shadow", "restir: shadow rays");
    w.args = shaders.createCompute("queue_args.comp", "restir: queue arguments");
  }
  w.camera = shaders.createCompute("camera.comp", "restir: camera rays");
  w.miss = shaders.createCompute("miss.comp", "restir: shade misses");
  w.resolve = shaders.createCompute("resolve.comp", "restir: accumulate film");
  w.meter = shaders.createCompute("meter.comp", "restir: exposure meter");
  w.expose = shaders.createCompute("expose.comp", "restir: expose film");
  w.dnPrepare = shaders.createCompute("dn_prepare.comp", "restir: denoise prepare");
  w.dnTemporal = shaders.createCompute("dn_temporal.comp", "restir: denoise temporal");
  w.dnVariance = shaders.createCompute("dn_variance.comp", "restir: denoise variance");
  w.dnAtrous = shaders.createCompute("dn_atrous.comp", "restir: denoise a-trous");
  w.dnGuide = shaders.createCompute("dn_guide.comp", "restir: denoise guide");
  w.dnRemodulate = shaders.createCompute("dn_remodulate.comp", "restir: denoise remodulate");
  w.dnStill = shaders.createCompute("dn_still.comp", "restir: still camera accumulation");
  w.portalResolve = shaders.createCompute("portal_resolve.comp", "restir: window light field resolve");
  w.portalCdf = shaders.createCompute("portal_cdf.comp", "restir: window light field CDF");

  const uint64_t capacity = kCacheCapacity;
  w.cache.keys = createStorageBuffer(ctx, capacity * 4, nullptr, "Buffer: radiance cache keys");
  w.cache.frames = createStorageBuffer(ctx, capacity * 4, nullptr, "Buffer: radiance cache frames");
  w.cache.accum = createStorageBuffer(ctx, capacity * 64, nullptr, "Buffer: radiance cache accumulation");
  w.cache.resolved = createStorageBuffer(ctx, capacity * 32, nullptr, "Buffer: radiance cache radiance");
  w.cache.resolve = shaders.createCompute("cache_resolve.comp", "restir: radiance cache resolve");
  w.cache.addresses[0] = ctx->gpuAddress(w.cache.keys);
  w.cache.addresses[1] = ctx->gpuAddress(w.cache.frames);
  w.cache.addresses[2] = ctx->gpuAddress(w.cache.accum);
  w.cache.addresses[3] = ctx->gpuAddress(w.cache.resolved);

  const lvk::ComputePipelineHandle pipelines[] = {
      w.shade,      w.diInitial,   w.diTemporal, w.diSpatial,    w.diShade,  w.ptTemporal,  w.ptSpatial,     w.ptShade,
      w.portalProbe, w.camera,     w.args,       w.miss,         w.resolve,  w.meter,       w.expose,        w.dnPrepare,
      w.dnTemporal, w.dnVariance,  w.dnAtrous,   w.dnGuide,      w.dnRemodulate, w.dnStill, w.portalResolve, w.portalCdf,
      w.cache.resolve,
  };
  for (const lvk::ComputePipelineHandle& p : pipelines) {
    if (!p.valid()) {
      LLOGW("Wavefront: cannot create a compute pipeline\n");
      return false;
    }
  }
  const bool hasTrace = w.rayQueryTrace ? w.traceQuery.valid() && w.shadowQuery.valid() : w.trace.valid() && w.shadow.valid();
  if (!hasTrace) {
    LLOGW("Wavefront: cannot create the ray tracing pipelines\n");
    return false;
  }
  return w.counters.valid() && w.frame.valid() && w.restir.valid() && w.denoise.valid() && w.cache.keys.valid() && w.cache.frames.valid() &&
         w.cache.accum.valid() && w.cache.resolved.valid();
}

lvk::BufferHandle Wavefront::accumulatedFilm() const {
  return impl_->queues ? lvk::BufferHandle(impl_->queues->accum) : lvk::BufferHandle();
}

bool Wavefront::prepare(FrameConstants& constants) {
  Impl& w = *impl_;
  lvk::IContext* ctx = w.ctx;
  const uint64_t pixels = uint64_t(constants.size[0]) * uint64_t(constants.size[1]);
  const bool resized = !w.queues || w.queues->pixels != pixels;
  if (resized) {
    w.queues = nullptr;
    const uint64_t n = std::max<uint64_t>(pixels, 1);
    const uint64_t wide = std::max<uint64_t>(rayCapacity(pixels), 1);
    std::unique_ptr<Queues> q = std::make_unique<Queues>();
    q->pixels = pixels;
    q->rays0 = createStorageBuffer(ctx, wide * kRayItemSize, nullptr, "Buffer: ray queue 0");
    q->rays1 = createStorageBuffer(ctx, wide * kRayItemSize, nullptr, "Buffer: ray queue 1");
    q->hits = createStorageBuffer(ctx, wide * kHitItemSize, nullptr, "Buffer: hit queue");
    q->misses = createStorageBuffer(ctx, wide * kMissItemSize, nullptr, "Buffer: miss queue");
    q->shadows = createStorageBuffer(ctx, wide * kShadowItemSize, nullptr, "Buffer: shadow ray queue");
    q->radiance = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: frame radiance");
    q->split = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: split path radiance");
    q->accum = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: accumulated radiance");
    q->surfaces[0] = createStorageBuffer(ctx, n * kSurfaceSize, nullptr, "Buffer: primary surfaces 0");
    q->surfaces[1] = createStorageBuffer(ctx, n * kSurfaceSize, nullptr, "Buffer: primary surfaces 1");
    q->initial = createStorageBuffer(ctx, n * kReservoirSize, nullptr, "Buffer: initial reservoirs");
    q->temporal = createStorageBuffer(ctx, n * kReservoirSize, nullptr, "Buffer: temporal reservoirs");
    q->finals[0] = createStorageBuffer(ctx, n * kReservoirSize, nullptr, "Buffer: final reservoirs 0");
    q->finals[1] = createStorageBuffer(ctx, n * kReservoirSize, nullptr, "Buffer: final reservoirs 1");
    q->pathRis = createStorageBuffer(ctx, n * kPathReservoirSize, nullptr, "Buffer: path resampling");
    q->pathTemporal = createStorageBuffer(ctx, n * kPathReservoirSize, nullptr, "Buffer: path temporal reservoirs");
    q->pathFinals[0] = createStorageBuffer(ctx, n * kPathReservoirSize, nullptr, "Buffer: path reservoirs 0");
    q->pathFinals[1] = createStorageBuffer(ctx, n * kPathReservoirSize, nullptr, "Buffer: path reservoirs 1");
    q->g[0] = createStorageBuffer(ctx, n * kGSampleSize, nullptr, "Buffer: denoiser G-buffer 0");
    q->g[1] = createStorageBuffer(ctx, n * kGSampleSize, nullptr, "Buffer: denoiser G-buffer 1");
    q->illumination = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: demodulated illumination");
    q->history[0] = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: denoiser history 0");
    q->history[1] = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: denoiser history 1");
    q->moments[0] = createStorageBuffer(ctx, n * 8, nullptr, "Buffer: denoiser moments 0");
    q->moments[1] = createStorageBuffer(ctx, n * 8, nullptr, "Buffer: denoiser moments 1");
    q->ping = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: denoiser ping");
    q->pong = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: denoiser pong");
    q->filter = createStorageBuffer(ctx, n * 8, nullptr, "Buffer: denoiser filter G-buffer");
    q->specular = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: specular radiance");
    q->illuminationSpec = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: demodulated specular");
    q->historySpec[0] = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: specular history 0");
    q->historySpec[1] = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: specular history 1");
    q->momentsSpec[0] = createStorageBuffer(ctx, n * 8, nullptr, "Buffer: specular moments 0");
    q->momentsSpec[1] = createStorageBuffer(ctx, n * 8, nullptr, "Buffer: specular moments 1");
    q->pingSpec = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: specular ping");
    q->pongSpec = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: specular pong");
    q->still[0] = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: still camera accumulation 0");
    q->still[1] = createStorageBuffer(ctx, n * kPixelSize, nullptr, "Buffer: still camera accumulation 1");
    q->guide = createStorageBuffer(ctx, n * 8, nullptr, "Buffer: denoiser guide luminance");
    w.queues = std::move(q);
  }
  const Queues& q = *w.queues;
  constants.rays0 = ctx->gpuAddress(q.rays0);
  constants.rays1 = ctx->gpuAddress(q.rays1);
  constants.hits = ctx->gpuAddress(q.hits);
  constants.misses = ctx->gpuAddress(q.misses);
  constants.shadows = ctx->gpuAddress(q.shadows);
  constants.radiance = ctx->gpuAddress(q.radiance);
  constants.splitRadiance = ctx->gpuAddress(q.split);
  constants.rayCapacity = uint32_t(rayCapacity(q.pixels));
  constants.accum = ctx->gpuAddress(q.accum);
  constants.counters = ctx->gpuAddress(w.counters);
  constants.restir = w.restirAddress;
  constants.denoise = w.denoiseAddress;
  w.cache.frame++;
  constants.cacheFrame = w.cache.frame;
  constants.cacheCapacity = kCacheCapacity;
  constants.cacheKeys = w.cache.addresses[0];
  constants.cacheFrames = w.cache.addresses[1];
  constants.cacheAccum = w.cache.addresses[2];
  constants.cacheResolved = w.cache.addresses[3];
  const uint32_t texels = constants.mapTexelCount;
  if (texels > 0 && (!w.lightField || w.lightField->texels != texels)) {
    std::unique_ptr<PortalLightField> l = std::make_unique<PortalLightField>();
    l->texels = texels;
    l->map = createStorageBuffer(ctx, uint64_t(texels) * kMapBins * kMapEntrySize, nullptr, "Buffer: window light field");
    l->cdf = createStorageBuffer(ctx, uint64_t(texels) * 4, nullptr, "Buffer: window light field texel CDF");
    l->probes = createStorageBuffer(ctx, uint64_t(kMapProbes) * kMapEntrySize, nullptr, "Buffer: window light field probes");
    l->addresses[0] = ctx->gpuAddress(l->map);
    l->addresses[1] = ctx->gpuAddress(l->cdf);
    l->addresses[2] = ctx->gpuAddress(l->probes);
    w.lightField = std::move(l);
  }
  if (w.lightField && texels > 0) {
    PortalLightField& l = *w.lightField;
    const uint32_t entries = uint32_t(std::min<uint64_t>(uint64_t(texels) * kMapBins, UINT32_MAX));
    l.probeCount = std::min(kMapProbes, entries);
    constants.mapProbeCount = l.probeCount;
    constants.mapProbeBase = l.probeBase;
    l.probeBase = (l.probeBase + l.probeCount) % entries;
    constants.map = l.addresses[0];
    constants.mapCdf = l.addresses[1];
    constants.mapProbes = l.addresses[2];
  } else {
    constants.mapEnabled = 0;
  }
  return resized;
}

void Wavefront::record(lvk::ICommandBuffer& cmd,
                       const FrameConstants& constants,
                       lvk::TextureHandle image,
                       lvk::TextureHandle depth,
                       lvk::TextureHandle motion,
                       const RestirFrame& restir,
                       const std::function<void(lvk::ICommandBuffer&)>& afterResolve) {
  Impl& w = *impl_;
  w.parity ^= 1;
  if (!w.queues) {
    return;
  }
  const Queues& q = *w.queues;
  const uint32_t cur = w.parity;
  const uint32_t prev = cur ^ 1;
  const bool enabled = restir.settings.enabled && constants.mode == 0;
  const bool pathEnabled = restir.settings.pathEnabled && constants.mode == 0;
  const bool denoise = restir.denoise && constants.mode == 0;
  const bool upscaleInputs = depth.valid() && motion.valid();
  lvk::IContext* ctx = w.ctx;

  DenoiseConstants dn = {
      .gCur = ctx->gpuAddress(q.g[cur]),
      .gPrev = ctx->gpuAddress(q.g[prev]),
      .illumination = ctx->gpuAddress(q.illumination),
      .historyCur = ctx->gpuAddress(q.history[cur]),
      .historyPrev = ctx->gpuAddress(q.history[prev]),
      .momentsCur = ctx->gpuAddress(q.moments[cur]),
      .momentsPrev = ctx->gpuAddress(q.moments[prev]),
      .ping = ctx->gpuAddress(q.ping),
      .pong = ctx->gpuAddress(q.pong),
      .filter = ctx->gpuAddress(q.filter),
      .specular = ctx->gpuAddress(q.specular),
      .illuminationSpec = ctx->gpuAddress(q.illuminationSpec),
      .historySpecCur = ctx->gpuAddress(q.historySpec[cur]),
      .historySpecPrev = ctx->gpuAddress(q.historySpec[prev]),
      .momentsSpecCur = ctx->gpuAddress(q.momentsSpec[cur]),
      .momentsSpecPrev = ctx->gpuAddress(q.momentsSpec[prev]),
      .pingSpec = ctx->gpuAddress(q.pingSpec),
      .pongSpec = ctx->gpuAddress(q.pongSpec),
      .stillCur = ctx->gpuAddress(q.still[cur]),
      .stillPrev = ctx->gpuAddress(q.still[prev]),
      .guide = ctx->gpuAddress(q.guide),
      .enabled = denoise ? 1u : 0u,
      .historyValid = restir.historyValid ? 1u : 0u,
      .cameraMoved = restir.cameraMoved ? 1u : 0u,
      .iterations = restir.denoiseIterations,
      .debugChannel = restir.denoiseChannel,
  };
  copy4(dn.prevCamPos, restir.prevCamPos);
  copy4(dn.prevCamForward, restir.prevCamForward);
  copy4(dn.prevCamRight, restir.prevCamRight);
  copy4(dn.prevCamUp, restir.prevCamUp);

  RestirConstants rc = {
      .surfaceCur = ctx->gpuAddress(q.surfaces[cur]),
      .surfacePrev = ctx->gpuAddress(q.surfaces[prev]),
      .initial = ctx->gpuAddress(q.initial),
      .temporal = ctx->gpuAddress(q.temporal),
      .finalCur = ctx->gpuAddress(q.finals[cur]),
      .finalPrev = ctx->gpuAddress(q.finals[prev]),
      .pathRis = ctx->gpuAddress(q.pathRis),
      .pathTemporal = ctx->gpuAddress(q.pathTemporal),
      .pathFinalCur = ctx->gpuAddress(q.pathFinals[cur]),
      .pathFinalPrev = ctx->gpuAddress(q.pathFinals[prev]),
      .enabled = enabled ? 1u : 0u,
      .candidates = restir.settings.candidates,
      .neighbors = restir.settings.neighbors,
      .temporalReuse = restir.settings.temporal ? 1u : 0u,
      .historyValid = restir.historyValid ? 1u : 0u,
      .cameraMoved = restir.cameraMoved ? 1u : 0u,
      .radius = restir.settings.radius,
      .pathEnabled = pathEnabled ? 1u : 0u,
      .pathNeighbors = restir.settings.pathNeighbors,
      .pathTemporalReuse = restir.settings.pathTemporal ? 1u : 0u,
  };
  copy4(rc.prevCamPos, restir.prevCamPos);
  copy4(rc.prevCamForward, restir.prevCamForward);
  copy4(rc.prevCamRight, restir.prevCamRight);
  copy4(rc.prevCamUp, restir.prevCamUp);

  barrierShadersToTransfer(cmd);
  cmd.cmdFillBuffer(w.counters, 0, kWholeSize, 0);
  cmd.cmdFillBuffer(q.radiance, 0, kWholeSize, 0);
  cmd.cmdFillBuffer(q.split, 0, kWholeSize, 0);
  cmd.cmdFillBuffer(q.specular, 0, kWholeSize, 0);
  cmd.cmdFillBuffer(q.surfaces[cur], 0, kWholeSize, UINT32_MAX);
  cmd.cmdFillBuffer(q.pathRis, 0, kWholeSize, 0);
  cmd.cmdFillBuffer(q.g[cur], 0, kWholeSize, 0);
  const bool cacheEnabled = constants.cacheEnabled != 0;
  if (!restir.historyValid || (!cacheEnabled && !w.cache.cleared)) {
    cmd.cmdFillBuffer(w.cache.keys, 0, kWholeSize, 0);
    cmd.cmdFillBuffer(w.cache.frames, 0, kWholeSize, 0);
    cmd.cmdFillBuffer(w.cache.accum, 0, kWholeSize, 0);
    cmd.cmdFillBuffer(w.cache.resolved, 0, kWholeSize, 0);
    w.cache.cleared = !cacheEnabled;
  }
  const bool mapEnabled = constants.mapEnabled != 0 && constants.mode == 0;
  if (w.lightField && (!restir.historyValid || (!mapEnabled && !w.lightField->cleared))) {
    cmd.cmdFillBuffer(w.lightField->map, 0, kWholeSize, 0);
    cmd.cmdFillBuffer(w.lightField->cdf, 0, kWholeSize, 0);
    cmd.cmdFillBuffer(w.lightField->probes, 0, kWholeSize, kNegativeOneBits);
    w.lightField->cleared = !mapEnabled;
  }
  const uint32_t probeGroups = (w.lightField && mapEnabled) ? divUp(w.lightField->probeCount, 64) : 0;
  const bool hasProbes = w.lightField && mapEnabled;
  cmd.cmdUpdateBuffer(w.frame, 0, sizeof(FrameConstants), &constants);
  cmd.cmdUpdateBuffer(w.restir, 0, sizeof(RestirConstants), &rc);
  cmd.cmdUpdateBuffer(w.denoise, 0, sizeof(DenoiseConstants), &dn);
  if (upscaleInputs) {
    cmd.cmdClearColorImage(depth, {.float32 = {1.0f, 1.0f, 1.0f, 1.0f}});
    cmd.cmdClearColorImage(motion, {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}});
  }
  barrierTransferToShaders(cmd);

  const WavePush push0 = {.frame = w.frameAddress, .wave = 0, .stage = 0, .pathPass = 0, .pathPasses = 1};
  if (cacheEnabled) {
    cmd.cmdPushDebugGroupLabel("Radiance cache", kColorCyan);
    cmd.cmdBindComputePipeline(w.cache.resolve);
    cmd.cmdPushConstants(push0);
    cmd.cmdDispatch({divUp(kCacheCapacity, 256), 1, 1});
    barrierComputeToCompute(cmd);
    cmd.cmdPopDebugGroupLabel();
  }
  if (hasProbes) {
    cmd.cmdPushDebugGroupLabel("Window light field", kColorCyan);
    cmd.cmdBindComputePipeline(w.portalResolve);
    cmd.cmdPushConstants(push0);
    cmd.cmdDispatch({probeGroups, 1, 1});
    barrierComputeToCompute(cmd);
    cmd.cmdBindComputePipeline(w.portalCdf);
    cmd.cmdPushConstants(push0);
    cmd.cmdDispatch({1, 1, 1});
    barrierComputeToCompute(cmd);
    cmd.cmdPopDebugGroupLabel();
  }
  {
    lvk::TextureHandle storage[] = {image, depth, motion};
    cmd.cmdTransitionToGeneral(ldr::Span<lvk::TextureHandle>(storage, upscaleInputs ? 3u : 1u), traceStage());
  }

  const uint32_t pathPasses = constants.mode == 0 ? std::max(restir.pathPasses, 1u) : 1u;
  const lvk::Dimensions groups = {divUp(constants.size[0], 8), divUp(constants.size[1], 8), 1};
  const uint32_t waves = constants.mode == 0 ? constants.maxDepth + 1 : 1;
  for (uint32_t pathPass = 0; pathPass != pathPasses; pathPass++) {
    const WavePush push = {.frame = w.frameAddress, .wave = 0, .stage = 0, .pathPass = pathPass, .pathPasses = pathPasses};
    if (pathPass > 0) {
      barrierShadersToTransfer(cmd);
      cmd.cmdFillBuffer(w.counters, 0, kWholeSize, 0);
      barrierTransferToShaders(cmd);
    }
    cmd.cmdPushDebugGroupLabel("Camera rays", kColorCyan);
    cmd.cmdBindComputePipeline(w.camera);
    cmd.cmdPushConstants(push);
    cmd.cmdDispatch(groups);
    if (pathPass == 0 && hasProbes) {
      cmd.cmdBindComputePipeline(w.portalProbe);
      cmd.cmdPushConstants(push);
      cmd.cmdDispatch({probeGroups, 1, 1});
    }
    barrierComputeToCompute(cmd);
    cmd.cmdPopDebugGroupLabel();
    w.recordWaves(cmd, waves, pathPass, pathPasses);
  }

  const auto pushFor = [&w, pathPasses](uint32_t wave, uint32_t stage) -> WavePush {
    return {.frame = w.frameAddress, .wave = wave, .stage = stage, .pathPass = 0, .pathPasses = pathPasses};
  };
  const auto pass = [&cmd, &groups](const char* label, uint32_t color, lvk::ComputePipelineHandle pipeline, const WavePush& push) {
    cmd.cmdPushDebugGroupLabel(label, color);
    cmd.cmdBindComputePipeline(pipeline);
    cmd.cmdPushConstants(push);
    cmd.cmdDispatch(groups);
    barrierComputeToCompute(cmd);
    cmd.cmdPopDebugGroupLabel();
  };
  if (enabled) {
    cmd.cmdPushDebugGroupLabel("ReSTIR DI", kColorYellow);
    pass("DI initial", kColorYellow, w.diInitial, pushFor(0, 0));
    pass("DI temporal", kColorYellow, w.diTemporal, pushFor(0, 0));
    pass("DI spatial", kColorYellow, w.diSpatial, pushFor(0, 0));
    pass("DI shade", kColorYellow, w.diShade, pushFor(0, 0));
    cmd.cmdPopDebugGroupLabel();
  }
  if (pathEnabled) {
    cmd.cmdPushDebugGroupLabel("ReSTIR PT", kColorOrange);
    pass("PT temporal", kColorOrange, w.ptTemporal, pushFor(0, 0));
    pass("PT spatial", kColorOrange, w.ptSpatial, pushFor(0, 0));
    pass("PT shade", kColorOrange, w.ptShade, pushFor(0, 0));
    cmd.cmdPopDebugGroupLabel();
  }
  if (denoise) {
    cmd.cmdPushDebugGroupLabel("Denoise", kColorGreen);
    pass("Denoise prepare", kColorGreen, w.dnPrepare, pushFor(0, 0));
    const auto perChannel = [&cmd, &groups, &pushFor](lvk::ComputePipelineHandle pipeline, uint32_t wave) {
      cmd.cmdBindComputePipeline(pipeline);
      for (uint32_t channel = 0; channel != 2; channel++) {
        cmd.cmdPushConstants(pushFor(wave, channel << 4));
        cmd.cmdDispatch(groups);
      }
      barrierComputeToCompute(cmd);
    };
    cmd.cmdPushDebugGroupLabel("Denoise temporal", kColorGreen);
    perChannel(w.dnTemporal, 0);
    cmd.cmdPopDebugGroupLabel();
    cmd.cmdPushDebugGroupLabel("Denoise variance", kColorGreen);
    perChannel(w.dnVariance, 0);
    cmd.cmdPopDebugGroupLabel();
    cmd.cmdPushDebugGroupLabel("Denoise atrous", kColorGreen);
    for (uint32_t iteration = 0; iteration != restir.denoiseIterations; iteration++) {
      perChannel(w.dnGuide, iteration);
      perChannel(w.dnAtrous, iteration);
    }
    cmd.cmdPopDebugGroupLabel();
    pass("Denoise remodulate", kColorGreen, w.dnRemodulate, pushFor(0, restir.denoiseIterations & 1));
    if (restir.stillAccumulation) {
      pass("Still accumulation", kColorGreen, w.dnStill, pushFor(0, 0));
    }
    cmd.cmdPopDebugGroupLabel();
  }
  cmd.cmdPushDebugGroupLabel("Resolve and exposure", kColorWhite);
  cmd.cmdBindComputePipeline(w.resolve);
  cmd.cmdPushConstants(pushFor(0, 0));
  cmd.cmdDispatch(groups);
  barrierComputeToCompute(cmd);
  if (afterResolve) {
    cmd.cmdPopDebugGroupLabel();
    afterResolve(cmd);
    cmd.cmdPushDebugGroupLabel("Exposure", kColorWhite);
  }
  cmd.cmdBindComputePipeline(w.meter);
  cmd.cmdPushConstants(pushFor(0, 0));
  cmd.cmdDispatch({1, 1, 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(w.expose);
  cmd.cmdPushConstants(pushFor(0, 0));
  cmd.cmdDispatch(groups);
  cmd.cmdPopDebugGroupLabel();
}

} // namespace npt
