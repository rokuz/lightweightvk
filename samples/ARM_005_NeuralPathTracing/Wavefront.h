/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "Common.h"

namespace npt {

constexpr uint32_t kDenoiseIterations = 5;

// the per-frame constants of `shaders/wavefront.glsl`, scalar layout
struct FrameConstants {
  uint64_t vertices = 0;
  uint64_t indices = 0;
  uint64_t materials = 0;
  uint64_t params = 0;
  uint64_t cdf = 0;
  uint64_t stats = 0;
  uint64_t rays0 = 0;
  uint64_t rays1 = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t shadows = 0;
  uint64_t counters = 0;
  uint64_t radiance = 0;
  uint64_t accum = 0;
  uint64_t cie = 0;
  uint64_t rgbToSpectrum = 0;
  uint64_t envPyramid = 0;
  uint64_t envPyramidFull = 0;
  uint64_t cameraState = 0;
  uint64_t envInfo = 0;
  uint64_t skyState = 0;
  uint64_t restir = 0;
  uint64_t lightNodes = 0;
  uint64_t lightLeafOf = 0;
  uint64_t denoise = 0;
  float camPos[4] = {};
  float camForward[4] = {};
  float camRight[4] = {};
  float camUp[4] = {};
  uint32_t size[2] = {};
  uint32_t envBase[2] = {};
  uint32_t outImage = 0;
  uint32_t tlas = 0;
  uint32_t envTexture = 0;
  uint32_t mode = 0;
  float envScale = 0.0f;
  float emissionScale = 0.0f;
  float sceneScale = 0.0f;
  uint32_t linearSampler = 0;
  uint32_t sampleIndex = 0;
  uint32_t numTriangles = 0;
  uint32_t maxDepth = 0;
  uint32_t accumulated = 0;
  float d65Norm = 0.0f;
  uint32_t cameraModel = 0;
  float imagingRatio = 0.0f;
  float pinholeWeight = 0.0f;
  float filmDiagonal = 0.0f;
  uint32_t autofocus = 0;
  uint32_t autoExposure = 0;
  float exposureCompensation = 0.0f;
  float shutter = 0.0f;
  float deltaSeconds = 0.0f;
  uint32_t skyModel = 0;
  uint32_t meterMode = 0;
  uint32_t frameSeed = 0;
  uint32_t noJitter = 0;
  uint32_t lightLeaves = 0;
  uint32_t lightCount = 0;
  uint32_t lensRetries = 0;
  uint32_t upscale = 0;
  uint32_t depthImage = 0;
  uint32_t motionImage = 0;
  float jitter[2] = {};
  float upscaleNear = 0.0f;
  float upscaleFar = 0.0f;
  uint32_t frameJitter = 0;
  float coneScale = 0.0f;
  float portalLo[4] = {};
  float portalHi[4] = {};
  uint32_t portalCount = 0;
  uint32_t portalGroupCount = 0;
  uint64_t portals = 0;
  uint64_t portalGroups = 0;
  uint32_t diffuseAlbedoImage = 0;
  uint32_t specularAlbedoImage = 0;
  uint32_t normalRoughnessImage = 0;
  uint32_t denoiseGuides = 0;
  uint32_t cacheEnabled = 0;
  uint32_t cacheFrame = 0;
  uint32_t cacheCapacity = 0;
  uint32_t fireflyLimit = 0;
  uint64_t cacheKeys = 0;
  uint64_t cacheFrames = 0;
  uint64_t cacheAccum = 0;
  uint64_t cacheResolved = 0;
  uint32_t rayCapacity = 0;
  uint32_t pixelFilter = 0;
  uint64_t splitRadiance = 0;
  uint32_t mapEnabled = 0;
  uint32_t mapTexelCount = 0;
  uint32_t mapProbeCount = 0;
  uint32_t mapProbeBase = 0;
  uint64_t mapGroups = 0;
  uint64_t mapGrid = 0;
  uint64_t mapTexels = 0;
  uint64_t map = 0;
  uint64_t mapCdf = 0;
  uint64_t mapProbes = 0;
};

static_assert(sizeof(FrameConstants) == 632);

struct RestirSettings {
  bool enabled = true;
  bool pathEnabled = true;
  uint32_t pathNeighbors = 0;
  bool pathTemporal = true;
  uint32_t candidates = 0;
  uint32_t neighbors = 0;
  bool temporal = true;
  float radius = 0.0f;

  bool operator==(const RestirSettings&) const = default;
};

struct RestirFrame {
  RestirSettings settings = {};
  bool denoise = false;
  uint32_t pathPasses = 1;
  uint32_t denoiseIterations = kDenoiseIterations;
  uint32_t denoiseChannel = 0;
  bool historyValid = false;
  bool cameraMoved = false;
  float prevCamPos[4] = {};
  float prevCamForward[4] = {};
  float prevCamRight[4] = {};
  float prevCamUp[4] = {};
  bool stillAccumulation = false;
};

// the wavefront path tracer: camera rays, bounces as trace/shade/shadow waves over queues, ReSTIR DI and PT, the radiance cache, the
// window light field, the denoiser, and the film resolve with metering and exposure
class Wavefront final {
 public:
  Wavefront();
  ~Wavefront();
  Wavefront(const Wavefront&) = delete;
  Wavefront& operator=(const Wavefront&) = delete;

  bool init(lvk::IContext* ctx, const ShaderLibrary& shaders);

  // the accumulated linear film (16 bytes per pixel), or an empty handle before the first `prepare()`
  [[nodiscard]] lvk::BufferHandle accumulatedFilm() const;

  // (re)creates the queues for `constants.size` and fills in the buffer addresses; returns true when the queues were recreated
  bool prepare(FrameConstants& constants);

  // `depth` and `motion` are the upscaler inputs (both empty when the frame is not upscaled)
  void record(lvk::ICommandBuffer& cmd,
              const FrameConstants& constants,
              lvk::TextureHandle image,
              lvk::TextureHandle depth,
              lvk::TextureHandle motion,
              const RestirFrame& restir,
              const std::function<void(lvk::ICommandBuffer&)>& afterResolve = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace npt
