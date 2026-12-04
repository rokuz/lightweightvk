/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "Common.h"

// defined in `CameraData.h`
struct LensPrescription;
struct SensorCurves;

namespace npt {

constexpr float kFilmDiagonal = 0.04327f;
constexpr size_t kMaxLensElements = 16;
constexpr float kSaturationExposure = 78.0f;
constexpr float kLensTransmission = 0.65f * 4.0f / 3.14159265358979323846f;
constexpr uint64_t kCameraStateExposureOffset = 64 * 16 + 16 * 16 + 3 * 16 + 95 * 16 + 7 * 4;

struct CameraSettings {
  std::optional<size_t> lens;
  std::optional<size_t> sensor;
  float iso = 0.0f;
  float shutter = 0.0f;
  float fNumber = 0.0f;
  float focusDistance = 0.0f;
  bool autofocus = false;
  float whiteBalance = 0.0f;
  bool autoExposure = false;
  bool centerWeightedMetering = false;
  float exposureCompensation = 0.0f;

  [[nodiscard]] float imagingRatio() const {
    return shutter * iso / kSaturationExposure * kLensTransmission;
  }
  [[nodiscard]] float pinholeWeight() const {
    return 3.14159265358979323846f / (4.0f * fNumber * fNumber);
  }
  // entries of `kLenses` / `kSensors`, or nullptr
  [[nodiscard]] const LensPrescription* lensPrescription() const;
  [[nodiscard]] const SensorCurves* sensorCurves() const;

  bool operator==(const CameraSettings&) const = default;
};

// spectral sensor response and realistic lens setup (pbrt-v4 `RealisticCamera`) computed on the GPU into the camera state buffer
class PhysicalCamera final {
 public:
  [[nodiscard]] bool init(lvk::IContext* ctx, const ShaderLibrary& shaders);
  // returns true when the sensor or the lens prescription changed
  bool record(lvk::ICommandBuffer& cmd, const CameraSettings& settings, uint64_t cie);

  lvk::Holder<lvk::BufferHandle> state;
  uint64_t stateAddress = 0;

 private:
  struct SensorKey {
    std::optional<size_t> sensor;
    uint32_t whiteBalanceBits = 0;
    bool operator==(const SensorKey&) const = default;
  };
  struct LensKey {
    std::optional<size_t> lens;
    uint32_t fNumberBits = 0;
    uint32_t focusDistanceBits = 0;
    bool autofocus = false;
    bool operator==(const LensKey&) const = default;
  };
  struct LensRange {
    uint32_t offset = 0;
    uint32_t count = 0;
  };
  struct SensorRanges {
    uint32_t curves[3][2] = {};
  };

  lvk::Holder<lvk::BufferHandle> data_;
  uint64_t dataAddress_ = 0;
  std::vector<LensRange> lenses_;
  std::vector<SensorRanges> sensors_;
  uint32_t swatchOffset_ = 0;
  uint32_t swatchPairs_ = 0;
  lvk::Holder<lvk::ComputePipelineHandle> sensorPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> lensPipe_;
  lvk::Holder<lvk::ComputePipelineHandle> pupilPipe_;
  std::optional<SensorKey> appliedSensor_;
  std::optional<LensKey> appliedLens_;
};

} // namespace npt
