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
#include <optional>
#include <vector>

#include <glm/glm.hpp>

#include "Exr.h"

namespace npt {

constexpr const char* kBistroSky = "src/pbrt-v4-bistro/textures/sky.exr";
constexpr double kBistroSkyRotateZDegrees = -10.0;
constexpr double kBistroSkyRotateXDegrees = -90.0;
constexpr double kGroundAlbedo = 0.2;

// pbrt-v4 equal-area octahedral mapping (Clarberg 2008)
[[nodiscard]] glm::dvec3 equalAreaSquareToSphere(const glm::dvec2& p);
[[nodiscard]] glm::dvec2 equalAreaSphereToSquare(const glm::dvec3& d);
// scene direction to the direction in the Bistro sky map (inverse of the `Rotate` transforms of the pbrt scene)
[[nodiscard]] glm::dvec3 sceneToBistroSky(const glm::dvec3& d);
[[nodiscard]] glm::dvec3 equirectDirection(double u, double v);

// resamples the square equal-area Bistro sky into a `width` x `height` equirectangular map; nullopt if the map is not square
[[nodiscard]] std::optional<std::vector<glm::vec3>> bistroSkyToEquirect(const RgbImage& image,
                                                                        uint32_t width,
                                                                        uint32_t height,
                                                                        uint32_t supersampling);
// replaces black texels with a diffuse ground of albedo `kGroundAlbedo` lit by the upper hemisphere
void fillGround(std::vector<glm::vec3>& pixels, uint32_t width, uint32_t height);

} // namespace npt
