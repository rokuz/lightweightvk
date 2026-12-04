/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "PbrtSky.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <minilog/minilog.h>

namespace npt {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kPiOver2 = kPi / 2.0;
constexpr double kPiOver4 = kPi / 4.0;

// same as Rust `f64::to_radians()`
double toRadians(double degrees) {
  return degrees * (kPi / 180.0);
}

glm::dvec3 rotateX(const glm::dvec3& d, double degrees) {
  const double s = std::sin(toRadians(degrees));
  const double c = std::cos(toRadians(degrees));
  return {d.x, c * d.y - s * d.z, s * d.y + c * d.z};
}

glm::dvec3 rotateZ(const glm::dvec3& d, double degrees) {
  const double s = std::sin(toRadians(degrees));
  const double c = std::cos(toRadians(degrees));
  return {c * d.x - s * d.y, s * d.x + c * d.y, d.z};
}

glm::dvec3 texel(const RgbImage& image, int64_t x, int64_t y) {
  const int64_t w = image.width;
  const int64_t h = image.height;
  const size_t cx = size_t(std::clamp<int64_t>(x, 0, w - 1));
  const size_t cy = size_t(std::clamp<int64_t>(y, 0, h - 1));
  const size_t index = cy * image.width + cx;
  return index < image.pixels.size() ? glm::dvec3(image.pixels[index]) : glm::dvec3(0.0);
}

glm::dvec3 bilinear(const RgbImage& image, const glm::dvec2& p) {
  const double x = p.x * double(image.width) - 0.5;
  const double y = p.y * double(image.height) - 0.5;
  const double x0 = std::floor(x);
  const double y0 = std::floor(y);
  const double fx = x - x0;
  const double fy = y - y0;
  const int64_t xi = int64_t(x0);
  const int64_t yi = int64_t(y0);
  glm::dvec3 out(0.0);
  out += (1.0 - fx) * (1.0 - fy) * texel(image, xi, yi);
  out += fx * (1.0 - fy) * texel(image, xi + 1, yi);
  out += (1.0 - fx) * fy * texel(image, xi, yi + 1);
  out += fx * fy * texel(image, xi + 1, yi + 1);
  return out;
}

} // namespace

glm::dvec3 equalAreaSquareToSphere(const glm::dvec2& p) {
  const double u = 2.0 * p.x - 1.0;
  const double v = 2.0 * p.y - 1.0;
  const double up = std::abs(u);
  const double vp = std::abs(v);
  const double signedDistance = 1.0 - (up + vp);
  const double r = 1.0 - std::abs(signedDistance);
  const double phi = (r == 0.0 ? 1.0 : (vp - up) / r + 1.0) * kPiOver4;
  const double z = std::copysign(1.0 - r * r, signedDistance);
  const double cosPhi = std::copysign(std::cos(phi), u);
  const double sinPhi = std::copysign(std::sin(phi), v);
  const double s = r * std::sqrt(std::max(2.0 - r * r, 0.0));
  return {cosPhi * s, sinPhi * s, z};
}

glm::dvec2 equalAreaSphereToSquare(const glm::dvec3& d) {
  const double x = std::abs(d.x);
  const double y = std::abs(d.y);
  const double z = std::abs(d.z);
  const double r = std::sqrt(std::max(1.0 - z, 0.0));
  const double a = std::max(x, y);
  const double b = a == 0.0 ? 0.0 : std::min(x, y) / a;
  double phi = std::atan(b) / kPiOver2;
  if (x < y) {
    phi = 1.0 - phi;
  }
  double v = phi * r;
  double u = r - v;
  if (d.z < 0.0) {
    std::swap(u, v);
    u = 1.0 - u;
    v = 1.0 - v;
  }
  return {(std::copysign(u, d.x) + 1.0) * 0.5, (std::copysign(v, d.y) + 1.0) * 0.5};
}

glm::dvec3 sceneToBistroSky(const glm::dvec3& d) {
  return rotateX(rotateZ(d, -kBistroSkyRotateZDegrees), -kBistroSkyRotateXDegrees);
}

glm::dvec3 equirectDirection(double u, double v) {
  const double phi = 2.0 * kPi * (u - 0.5);
  const double theta = kPi * v;
  const double s = std::sin(theta);
  return {s * std::cos(phi), std::cos(theta), s * std::sin(phi)};
}

std::optional<std::vector<glm::vec3>> bistroSkyToEquirect(const RgbImage& image, uint32_t width, uint32_t height, uint32_t supersampling) {
  if (image.width != image.height || image.width == 0) {
    LLOGW("pbrt sky: equal-area maps must be square\n");
    return std::nullopt;
  }
  const uint32_t n = std::max(supersampling, 1u);
  const double weight = 1.0 / double(n * n);
  std::vector<glm::vec3> out;
  out.reserve(size_t(width) * height);
  for (uint32_t y = 0; y != height; y++) {
    for (uint32_t x = 0; x != width; x++) {
      glm::dvec3 sum(0.0);
      for (uint32_t sy = 0; sy != n; sy++) {
        for (uint32_t sx = 0; sx != n; sx++) {
          const double u = (double(x) + (double(sx) + 0.5) / double(n)) / double(width);
          const double v = (double(y) + (double(sy) + 0.5) / double(n)) / double(height);
          const glm::dvec3 light = sceneToBistroSky(equirectDirection(u, v));
          sum += bilinear(image, equalAreaSphereToSquare(light)) * weight;
        }
      }
      out.push_back(glm::vec3(sum));
    }
  }
  return out;
}

void fillGround(std::vector<glm::vec3>& pixels, uint32_t width, uint32_t height) {
  glm::dvec3 irradiance(0.0);
  for (uint32_t y = 0; y != height; y++) {
    for (uint32_t x = 0; x != width; x++) {
      const double u = (double(x) + 0.5) / double(width);
      const double v = (double(y) + 0.5) / double(height);
      const double up = equirectDirection(u, v).y;
      if (up <= 0.0) {
        continue;
      }
      const double solidAngle = 2.0 * kPi / double(width) * kPi / double(height) * std::sin(kPi * v);
      const size_t index = size_t(y) * width + x;
      if (index < pixels.size()) {
        irradiance += glm::dvec3(pixels[index]) * up * solidAngle;
      }
    }
  }
  const glm::vec3 ground = glm::vec3(kGroundAlbedo * irradiance / kPi);
  for (glm::vec3& p : pixels) {
    if (p.x <= 0.0f && p.y <= 0.0f && p.z <= 0.0f) {
      p = ground;
    }
  }
}

} // namespace npt
