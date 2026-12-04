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
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <lvk/LVK.h>

namespace npt {

struct CameraPose {
  std::array<float, 3> position = {};
  std::array<float, 3> forward = {};
  bool operator==(const CameraPose&) const = default;
};

// Catmull-Rom spline through camera keys (one "px py pz tx ty tz" line per key, separated by commas or whitespace)
class CameraPath final {
 public:
  [[nodiscard]] static std::optional<CameraPath> parse(std::string_view text, uint32_t framesPerKey);
  [[nodiscard]] static std::optional<CameraPath> load(const char* path, uint32_t framesPerKey);

  [[nodiscard]] uint32_t len() const;
  [[nodiscard]] bool isEmpty() const {
    return keys_.empty();
  }
  [[nodiscard]] CameraPose pose(uint32_t frame) const;

  bool operator==(const CameraPath&) const = default;

 private:
  using Key = std::array<std::array<float, 3>, 2>; // position, target
  [[nodiscard]] Key key(int64_t index) const;

  std::vector<Key> keys_;
  uint32_t framesPerKey_ = 0;
};

// float -> IEEE half bits, clamped to the finite half range; NaN and infinities become 0
[[nodiscard]] uint16_t half(float value);
[[nodiscard]] float halfToF32(uint16_t bits);

struct FrameCamera {
  std::array<float, 3> right = {};
  std::array<float, 3> up = {};
  float tanHalfFov = 0.0f;
  float aspect = 0.0f;
  std::array<float, 2> jitter = {};
  float exposure = 0.0f;
};

struct InputTextures {
  lvk::Dimensions source;
  lvk::Dimensions target;
  lvk::TextureHandle diffuseAlbedo;
  lvk::TextureHandle specularAlbedo;
  lvk::TextureHandle normalRoughness;
  lvk::TextureHandle depth;
  lvk::TextureHandle motion;
  lvk::TextureHandle output;
};

// Writes training data (inputs, references and their camera logs) for the Python training pipeline
class Capture final {
 public:
  Capture() = default;
  ~Capture();
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  Capture(Capture&& other) noexcept;
  Capture& operator=(Capture&& other) noexcept;

  bool init(const char* dir,
            CameraPath path,
            uint32_t warmup,
            uint32_t referenceSamples,
            uint32_t referenceFrames,
            bool oracle,
            uint32_t pathSamples);
  bool withRenderReference(uint32_t samples, bool pixelFilter);
  bool withJitter(const char* path);

  [[nodiscard]] bool renderReference() const {
    return !reference() && renderSamples_ > 0;
  }
  [[nodiscard]] bool pixelFilter() const {
    return renderReference() && pixelFilter_;
  }
  [[nodiscard]] std::optional<std::array<float, 2>> jitter() const;
  [[nodiscard]] bool reference() const {
    return referenceSamples_ > 0;
  }
  [[nodiscard]] uint32_t totalFrames() const;
  [[nodiscard]] bool pathTracedInput() const {
    return !reference() && !renderReference() && pathSamples_ > 0;
  }
  [[nodiscard]] bool rawInput() const {
    return !reference() && !oracle_;
  }
  [[nodiscard]] bool denoisedReference() const {
    return reference() && referenceFrames_ > 0;
  }
  [[nodiscard]] bool denoisedReferenceDue() const {
    return denoisedReference() && held_ + 1 >= referenceFrames_;
  }
  [[nodiscard]] uint32_t frame() const {
    return frame_;
  }
  [[nodiscard]] uint32_t sampleOffset() const {
    return frame_ * referenceSamples_;
  }
  [[nodiscard]] bool done() const {
    return frame_ >= path_.len();
  }
  [[nodiscard]] CameraPose pose() const {
    return path_.pose(frame_);
  }

  // these wait for the device to be idle before downloading
  bool inputFrame(lvk::IContext* ctx, lvk::BufferHandle film, const InputTextures& textures, const FrameCamera& camera);
  bool denoisedReferenceFrame(lvk::IContext* ctx, lvk::TextureHandle output, lvk::Dimensions dims, const FrameCamera& camera);
  bool referenceFrame(lvk::IContext* ctx, lvk::BufferHandle film, lvk::Dimensions dims, uint32_t accumulated, const FrameCamera& camera);

 private:
  bool film(lvk::IContext* ctx, lvk::BufferHandle film, lvk::Dimensions dims, float scale, const std::string& name) const;
  bool texture(lvk::IContext* ctx, lvk::TextureHandle texture, lvk::Dimensions dims, size_t texel, const std::string& name) const;
  bool record(const CameraPose& pose, const FrameCamera& camera, uint32_t samples);

  std::filesystem::path dir_;
  CameraPath path_;
  uint32_t warmup_ = 0;
  uint32_t referenceSamples_ = 0;
  uint32_t referenceFrames_ = 0;
  bool oracle_ = false;
  uint32_t pathSamples_ = 0;
  uint32_t renderSamples_ = 0;
  bool pixelFilter_ = false;
  std::vector<std::array<float, 2>> jitters_;
  uint32_t held_ = 0;
  uint32_t sample_ = 0;
  uint32_t frame_ = 0;
  FILE* log_ = nullptr;
};

} // namespace npt
