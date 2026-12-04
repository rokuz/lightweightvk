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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <glm/glm.hpp>

namespace npt {

// row-major 3x3 matrix
using Matrix3d = std::array<std::array<double, 3>, 3>;

struct RgbImage {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<glm::vec3> pixels;
  std::optional<std::array<float, 8>> chromaticities;

  // matrix from the image primaries (its `chromaticities` attribute) to linear sRGB
  [[nodiscard]] std::optional<Matrix3d> toLinearSrgbMatrix() const;
  void convertToLinearSrgb();
};

// single part scanline OpenEXR with full resolution 32-bit float R, G and B channels, uncompressed, ZIPS or ZIP
[[nodiscard]] std::optional<RgbImage> decodeRgbF32(const uint8_t* bytes, size_t size);
[[nodiscard]] std::optional<RgbImage> decodeRgbF32(const std::vector<uint8_t>& bytes);

} // namespace npt
