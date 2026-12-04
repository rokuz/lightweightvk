/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Camera.h"

#include <algorithm>
#include <bit>
#include <cmath>

#include <minilog/minilog.h>

#include "CameraData.h"

namespace npt {

namespace {

constexpr uint64_t kCameraStateSize = 64 * 16 + 16 * 16 + 3 * 16 + 95 * 16 + 8 * 4 + 64 * 4;
constexpr uint32_t kPupilBounds = 64;
constexpr uint32_t kPupilSamplesPerThread = 256;
constexpr uint32_t kAutofocusPupilSamplesPerThread = 32;

static_assert(sizeof(SpectrumPoint) == 8);
static_assert(sizeof(LensElement) == 16);

struct SensorPush {
  uint64_t data = 0;
  uint64_t cie = 0;
  uint64_t cam = 0;
  uint32_t curves[3][2] = {};
  uint32_t swatchOffset = 0;
  uint32_t swatchPairs = 0;
  float whiteBalance = 0.0f;
  uint32_t pad = 0;
};
static_assert(sizeof(SensorPush) == 64);

struct LensPush {
  uint64_t prescription = 0;
  uint64_t cam = 0;
  uint32_t count = 0;
  float fNumber = 0.0f;
  float focusDistance = 0.0f;
  float filmDiagonal = 0.0f;
  uint32_t autofocus = 0;
  uint32_t pad = 0;
};
static_assert(sizeof(LensPush) == 40);

struct PupilPush {
  uint64_t cam = 0;
  float filmDiagonal = 0.0f;
  uint32_t samplesPerThread = 0;
  uint32_t stage = 0;
  uint32_t pad = 0;
};
static_assert(sizeof(PupilPush) == 24);

void pushPairs(std::vector<float>& data, const std::vector<SpectrumPoint>& pairs, uint32_t out[2]) {
  out[0] = uint32_t(data.size());
  for (const SpectrumPoint& p : pairs) {
    data.push_back(p.lambda);
    data.push_back(p.value);
  }
  out[1] = uint32_t(pairs.size());
}

} // namespace

const LensPrescription* CameraSettings::lensPrescription() const {
  return lens && *lens < kLenses.size() ? &kLenses[*lens] : nullptr;
}

const SensorCurves* CameraSettings::sensorCurves() const {
  return sensor && *sensor < kSensors.size() ? &kSensors[*sensor] : nullptr;
}

bool PhysicalCamera::init(lvk::IContext* ctx, const ShaderLibrary& shaders) {
  std::vector<float> data;
  for (const float* table : {kCieSLambda, kCieS0, kCieS1, kCieS2}) {
    data.insert(data.end(), table, table + 107);
  }
  swatchOffset_ = uint32_t(data.size());
  const size_t swatchPairs = kSwatches[0].size();
  for (const std::vector<SpectrumPoint>& swatch : kSwatches) {
    if (swatch.size() != swatchPairs) {
      LLOGW("PhysicalCamera: swatch spectra must share wavelengths\n");
      return false;
    }
  }
  for (const std::vector<SpectrumPoint>& swatch : kSwatches) {
    for (const SpectrumPoint& p : swatch) {
      data.push_back(p.lambda);
      data.push_back(p.value);
    }
  }
  swatchPairs_ = uint32_t(swatchPairs);
  lenses_.clear();
  for (const LensPrescription& lens : kLenses) {
    if (lens.elements.size() > kMaxLensElements) {
      LLOGW("PhysicalCamera: lens has too many elements\n");
      return false;
    }
    const uint32_t offset = uint32_t(data.size());
    for (const LensElement& e : lens.elements) {
      data.push_back(e.curvatureRadius);
      data.push_back(e.thickness);
      data.push_back(e.eta);
      data.push_back(e.apertureDiameter);
    }
    lenses_.push_back({.offset = offset, .count = uint32_t(lens.elements.size())});
  }
  sensors_.clear();
  for (const SensorCurves& sensor : kSensors) {
    SensorRanges ranges;
    pushPairs(data, sensor.r, ranges.curves[0]);
    pushPairs(data, sensor.g, ranges.curves[1]);
    pushPairs(data, sensor.b, ranges.curves[2]);
    sensors_.push_back(ranges);
  }

  data_ = createStorageBuffer(ctx, data.size() * sizeof(float), data.data(), "Buffer: camera sensors, swatches and lenses");
  const std::vector<uint8_t> zeros(kCameraStateSize, 0);
  state = createStorageBuffer(ctx, zeros.size(), zeros.data(), "Buffer: camera state");
  if (!data_.valid() || !state.valid()) {
    LLOGW("PhysicalCamera: cannot create buffers\n");
    return false;
  }
  dataAddress_ = ctx->gpuAddress(data_);
  stateAddress = ctx->gpuAddress(state);

  sensorPipe_ = shaders.createCompute("sensor_setup.comp", "restir: sensor setup");
  lensPipe_ = shaders.createCompute("lens_setup.comp", "restir: lens setup");
  pupilPipe_ = shaders.createCompute("exit_pupil.comp", "restir: exit pupil bounds");
  if (!sensorPipe_.valid() || !lensPipe_.valid() || !pupilPipe_.valid()) {
    LLOGW("PhysicalCamera: cannot create compute pipelines\n");
    return false;
  }
  appliedSensor_.reset();
  appliedLens_.reset();
  return true;
}

bool PhysicalCamera::record(lvk::ICommandBuffer& cmd, const CameraSettings& settings, uint64_t cie) {
  const SensorKey sensorKey = {.sensor = settings.sensor, .whiteBalanceBits = std::bit_cast<uint32_t>(settings.whiteBalance)};
  const LensKey lensKey = {
      .lens = settings.lens,
      .fNumberBits = std::bit_cast<uint32_t>(settings.fNumber),
      .focusDistanceBits = std::bit_cast<uint32_t>(settings.focusDistance),
      .autofocus = settings.autofocus,
  };
  const bool sensorDirty = appliedSensor_ != sensorKey;
  std::optional<LensRange> lens;
  if (settings.lens && *settings.lens < lenses_.size()) {
    lens = lenses_[*settings.lens];
  }
  const bool lensChanged = lens.has_value() && appliedLens_ != lensKey;
  const bool lensDirty = lensChanged || (lens.has_value() && settings.autofocus);
  if (!sensorDirty && !lensDirty) {
    return false;
  }
  cmd.cmdBarrier({
      .srcStages = lvk::PipelineStageBits_Compute,
      .srcAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite,
      .dstStages = lvk::PipelineStageBits_Compute,
      .dstAccess = lvk::AccessBits_ShaderRead | lvk::AccessBits_ShaderWrite,
  });
  if (sensorDirty) {
    SensorPush push = {
        .data = dataAddress_,
        .cie = cie,
        .cam = stateAddress,
        .swatchOffset = swatchOffset_,
        .swatchPairs = swatchPairs_,
        .whiteBalance = settings.sensor && settings.whiteBalance <= 0.0f ? 6500.0f : std::fmax(settings.whiteBalance, 0.0f),
    };
    if (settings.sensor && *settings.sensor < sensors_.size()) {
      const SensorRanges& ranges = sensors_[*settings.sensor];
      for (uint32_t i = 0; i != 3; i++) {
        push.curves[i][0] = ranges.curves[i][0];
        push.curves[i][1] = ranges.curves[i][1];
      }
    }
    cmd.cmdBindComputePipeline(sensorPipe_);
    cmd.cmdPushConstants(push);
    cmd.cmdDispatch({1, 1, 1});
    appliedSensor_ = sensorKey;
  }
  if (lens && lensDirty) {
    cmd.cmdBindComputePipeline(lensPipe_);
    cmd.cmdPushConstants(LensPush{
        .prescription = dataAddress_ + uint64_t(lens->offset) * 4,
        .cam = stateAddress,
        .count = lens->count,
        .fNumber = settings.fNumber,
        .focusDistance = settings.focusDistance,
        .filmDiagonal = kFilmDiagonal,
        .autofocus = settings.autofocus ? 1u : 0u,
    });
    cmd.cmdDispatch({1, 1, 1});
    barrierComputeToCompute(cmd);
    cmd.cmdBindComputePipeline(pupilPipe_);
    cmd.cmdPushConstants(PupilPush{
        .cam = stateAddress,
        .filmDiagonal = kFilmDiagonal,
        .samplesPerThread = settings.autofocus ? kAutofocusPupilSamplesPerThread : kPupilSamplesPerThread,
        .stage = 0,
    });
    cmd.cmdDispatch({kPupilBounds, 1, 1});
    barrierComputeToCompute(cmd);
    cmd.cmdPushConstants(PupilPush{
        .cam = stateAddress,
        .filmDiagonal = kFilmDiagonal,
        .samplesPerThread = kAutofocusPupilSamplesPerThread,
        .stage = 1,
    });
    cmd.cmdDispatch({kPupilBounds, 1, 1});
    appliedLens_ = lensKey;
  }
  barrierComputeToAll(cmd);
  return sensorDirty || lensChanged;
}

} // namespace npt
