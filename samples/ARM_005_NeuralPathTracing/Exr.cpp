/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Exr.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include <minilog/minilog.h>
#include <stb/stb_image.h>

namespace npt {

namespace {

constexpr uint8_t kMagic[4] = {0x76, 0x2f, 0x31, 0x01};
constexpr uint32_t kTiledFlag = 0x200;
constexpr uint32_t kMultiPartFlag = 0x1000;
constexpr int32_t kPixelFloat = 2;
constexpr uint8_t kCompressionNone = 0;
constexpr uint8_t kCompressionZips = 2;
constexpr uint8_t kCompressionZip = 3;

constexpr double kSrgbChromaticities[8] = {0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290};

double determinant(const Matrix3d& m) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

// Cramer's rule
std::optional<std::array<double, 3>> solve(const Matrix3d& m, const std::array<double, 3>& v) {
  const double d = determinant(m);
  if (std::abs(d) < 1.0e-12) {
    return std::nullopt;
  }
  std::array<double, 3> out = {};
  for (size_t k = 0; k != 3; k++) {
    Matrix3d mk = m;
    for (size_t row = 0; row != 3; row++) {
      mk[row][k] = v[row];
    }
    out[k] = determinant(mk) / d;
  }
  return out;
}

std::optional<Matrix3d> invert(const Matrix3d& m) {
  const std::optional<std::array<double, 3>> c0 = solve(m, {1.0, 0.0, 0.0});
  const std::optional<std::array<double, 3>> c1 = solve(m, {0.0, 1.0, 0.0});
  const std::optional<std::array<double, 3>> c2 = solve(m, {0.0, 0.0, 1.0});
  if (!c0 || !c1 || !c2) {
    return std::nullopt;
  }
  return Matrix3d{{
      {(*c0)[0], (*c1)[0], (*c2)[0]},
      {(*c0)[1], (*c1)[1], (*c2)[1]},
      {(*c0)[2], (*c1)[2], (*c2)[2]},
  }};
}

Matrix3d multiply(const Matrix3d& a, const Matrix3d& b) {
  Matrix3d out = {};
  for (size_t r = 0; r != 3; r++) {
    for (size_t c = 0; c != 3; c++) {
      out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
    }
  }
  return out;
}

std::optional<Matrix3d> rgbToXyz(const double c[8]) {
  std::array<double, 3> columns[4] = {};
  for (size_t i = 0; i != 4; i++) {
    const double x = c[2 * i];
    const double y = c[2 * i + 1];
    if (y == 0.0) {
      return std::nullopt;
    }
    columns[i] = {x / y, 1.0, (1.0 - x - y) / y};
  }
  const std::array<double, 3>& r = columns[0];
  const std::array<double, 3>& g = columns[1];
  const std::array<double, 3>& b = columns[2];
  const Matrix3d m = {{{r[0], g[0], b[0]}, {r[1], g[1], b[1]}, {r[2], g[2], b[2]}}};
  const std::optional<std::array<double, 3>> s = solve(m, columns[3]);
  if (!s) {
    return std::nullopt;
  }
  Matrix3d out = m;
  for (std::array<double, 3>& row : out) {
    row = {row[0] * (*s)[0], row[1] * (*s)[1], row[2] * (*s)[2]};
  }
  return out;
}

struct Reader {
  const uint8_t* bytes = nullptr;
  size_t size = 0;
  size_t at = 0;

  bool take(size_t n, const uint8_t*& out) {
    if (at > size || n > size - at) {
      return false;
    }
    out = bytes + at;
    at += n;
    return true;
  }
  bool u32(uint32_t& out) {
    const uint8_t* p = nullptr;
    if (!take(4, p)) {
      return false;
    }
    out = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    return true;
  }
  bool i32(int32_t& out) {
    uint32_t v = 0;
    if (!u32(v)) {
      return false;
    }
    out = int32_t(v);
    return true;
  }
  bool u64(uint64_t& out) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    if (!u32(lo) || !u32(hi)) {
      return false;
    }
    out = uint64_t(lo) | (uint64_t(hi) << 32);
    return true;
  }
  bool string(std::string_view& out) {
    if (at >= size) {
      return false;
    }
    const void* end = memchr(bytes + at, 0, size - at);
    if (!end) {
      return false;
    }
    const size_t len = static_cast<const uint8_t*>(end) - (bytes + at);
    out = std::string_view(reinterpret_cast<const char*>(bytes + at), len);
    at += len + 1;
    return true;
  }
};

float f32le(const uint8_t* p) {
  const uint32_t bits = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

struct Channel {
  std::string name;
  int32_t pixelType = 0;
  int32_t xSampling = 0;
  int32_t ySampling = 0;
};

bool parseChannels(const uint8_t* value, size_t size, std::vector<Channel>& channels) {
  Reader reader = {.bytes = value, .size = size};
  for (;;) {
    std::string_view name;
    if (!reader.string(name)) {
      return false;
    }
    if (name.empty()) {
      return true;
    }
    Channel c = {.name = std::string(name)};
    const uint8_t* skip = nullptr;
    if (!reader.i32(c.pixelType) || !reader.take(4, skip) || !reader.i32(c.xSampling) || !reader.i32(c.ySampling)) {
      return false;
    }
    channels.push_back(std::move(c));
  }
}

// OpenEXR ZIP predictor and byte interleaving
std::vector<uint8_t> undoZipFilter(const uint8_t* data, size_t size) {
  std::vector<uint8_t> predicted(size);
  uint8_t previous = 0;
  for (size_t i = 0; i != size; i++) {
    const uint8_t value = i == 0 ? data[i] : uint8_t(previous + data[i] - 128);
    predicted[i] = value;
    previous = value;
  }
  const size_t half = (size + 1) / 2;
  std::vector<uint8_t> out;
  out.reserve(size);
  for (size_t i = 0; i != half; i++) {
    out.push_back(predicted[i]);
    if (half + i < size) {
      out.push_back(predicted[half + i]);
    }
  }
  return out;
}

std::optional<RgbImage> fail(const char* message) {
  LLOGW("EXR: %s\n", message);
  return std::nullopt;
}

} // namespace

std::optional<Matrix3d> RgbImage::toLinearSrgbMatrix() const {
  if (!chromaticities) {
    return std::nullopt;
  }
  double c[8] = {};
  for (size_t i = 0; i != 8; i++) {
    c[i] = (*chromaticities)[i];
  }
  const std::optional<Matrix3d> source = rgbToXyz(c);
  if (!source) {
    return std::nullopt;
  }
  const std::optional<Matrix3d> srgbToXyz = rgbToXyz(kSrgbChromaticities);
  if (!srgbToXyz) {
    return std::nullopt;
  }
  const std::optional<Matrix3d> srgb = invert(*srgbToXyz);
  if (!srgb) {
    return std::nullopt;
  }
  return multiply(*srgb, *source);
}

void RgbImage::convertToLinearSrgb() {
  const std::optional<Matrix3d> m = toLinearSrgbMatrix();
  if (!m) {
    return;
  }
  for (glm::vec3& p : pixels) {
    const double v[3] = {p.x, p.y, p.z};
    for (int r = 0; r != 3; r++) {
      p[r] = float(std::fmax((*m)[r][0] * v[0] + (*m)[r][1] * v[1] + (*m)[r][2] * v[2], 0.0));
    }
  }
  chromaticities.reset();
}

std::optional<RgbImage> decodeRgbF32(const std::vector<uint8_t>& bytes) {
  return decodeRgbF32(bytes.data(), bytes.size());
}

std::optional<RgbImage> decodeRgbF32(const uint8_t* bytes, size_t size) {
  Reader reader = {.bytes = bytes, .size = size};
  const uint8_t* magic = nullptr;
  if (!reader.take(4, magic)) {
    return fail("truncated");
  }
  if (memcmp(magic, kMagic, 4) != 0) {
    return fail("bad magic number");
  }
  uint32_t version = 0;
  if (!reader.u32(version)) {
    return fail("truncated");
  }
  if (version & (kTiledFlag | kMultiPartFlag)) {
    return fail("only single part scanline images are supported");
  }
  std::optional<std::vector<Channel>> channels;
  std::optional<uint8_t> compression;
  std::optional<std::array<int32_t, 4>> window;
  std::optional<std::array<float, 8>> chromaticities;
  for (;;) {
    std::string_view name;
    if (!reader.string(name)) {
      return fail("truncated attribute");
    }
    if (name.empty()) {
      break;
    }
    std::string_view type;
    int32_t attrSize = 0;
    if (!reader.string(type) || !reader.i32(attrSize)) {
      return fail("truncated attribute");
    }
    if (attrSize < 0) {
      return fail("negative attribute size");
    }
    const uint8_t* value = nullptr;
    if (!reader.take(size_t(attrSize), value)) {
      return fail("truncated attribute");
    }
    if (name == "channels") {
      std::vector<Channel> list;
      if (!parseChannels(value, size_t(attrSize), list)) {
        return fail("truncated channel list");
      }
      channels = std::move(list);
    } else if (name == "compression") {
      compression = attrSize > 0 ? std::optional<uint8_t>(value[0]) : std::nullopt;
    } else if (name == "chromaticities" && attrSize == 32) {
      std::array<float, 8> c = {};
      for (size_t i = 0; i != 8; i++) {
        c[i] = f32le(value + 4 * i);
      }
      chromaticities = c;
    } else if (name == "dataWindow") {
      Reader r = {.bytes = value, .size = size_t(attrSize)};
      std::array<int32_t, 4> w = {};
      if (!r.i32(w[0]) || !r.i32(w[1]) || !r.i32(w[2]) || !r.i32(w[3])) {
        return fail("truncated data window");
      }
      window = w;
    }
  }
  if (!channels) {
    return fail("no channels");
  }
  if (!compression) {
    return fail("no compression");
  }
  if (!window) {
    return fail("no data window");
  }
  const int64_t x0 = (*window)[0];
  const int64_t y0 = (*window)[1];
  const int64_t x1 = (*window)[2];
  const int64_t y1 = (*window)[3];
  size_t linesPerChunk = 0;
  switch (*compression) {
  case kCompressionNone:
  case kCompressionZips:
    linesPerChunk = 1;
    break;
  case kCompressionZip:
    linesPerChunk = 16;
    break;
  default:
    return fail("only uncompressed and ZIP images are supported");
  }
  for (const Channel& c : *channels) {
    if (c.pixelType != kPixelFloat || c.xSampling != 1 || c.ySampling != 1) {
      return fail("only full resolution 32-bit float channels are supported");
    }
  }
  size_t rgb[3] = {};
  const char* rgbNames[3] = {"R", "G", "B"};
  for (size_t i = 0; i != 3; i++) {
    const std::vector<Channel>::const_iterator it =
        std::find_if(channels->begin(), channels->end(), [&](const Channel& c) { return c.name == rgbNames[i]; });
    if (it == channels->end()) {
      return fail("missing R, G or B channel");
    }
    rgb[i] = size_t(it - channels->begin());
  }
  if (x1 - x0 + 1 < 0 || y1 - y0 + 1 < 0) {
    return fail("bad data window");
  }
  const size_t width = size_t(x1 - x0 + 1);
  const size_t height = size_t(y1 - y0 + 1);
  if (width > UINT32_MAX || height > UINT32_MAX) {
    return fail("image too large");
  }
  const size_t lineBytes = width * channels->size() * 4;
  const size_t chunks = (height + linesPerChunk - 1) / linesPerChunk;
  std::vector<size_t> offsets;
  offsets.reserve(chunks);
  for (size_t i = 0; i != chunks; i++) {
    uint64_t offset = 0;
    if (!reader.u64(offset)) {
      return fail("truncated");
    }
    offsets.push_back(size_t(offset));
  }
  RgbImage image = {
      .width = uint32_t(width),
      .height = uint32_t(height),
      .pixels = std::vector<glm::vec3>(width * height, glm::vec3(0.0f)),
      .chromaticities = chromaticities,
  };
  std::vector<uint8_t> data;
  for (const size_t offset : offsets) {
    Reader chunk = {.bytes = bytes, .size = size, .at = offset};
    int32_t firstLine = 0;
    int32_t packedSize = 0;
    if (!chunk.i32(firstLine) || !chunk.i32(packedSize)) {
      return fail("truncated");
    }
    if (int64_t(firstLine) - y0 < 0) {
      return fail("chunk outside the data window");
    }
    if (packedSize < 0) {
      return fail("negative chunk size");
    }
    const size_t first = size_t(int64_t(firstLine) - y0);
    const uint8_t* packed = nullptr;
    if (!chunk.take(size_t(packedSize), packed)) {
      return fail("truncated");
    }
    const size_t lines = std::min(linesPerChunk, height > first ? height - first : 0);
    const size_t expected = lines * lineBytes;
    if (*compression == kCompressionNone || size_t(packedSize) == expected) {
      data.assign(packed, packed + packedSize);
    } else {
      int inflatedSize = 0;
      char* inflated = stbi_zlib_decode_malloc_guesssize(
          reinterpret_cast<const char*>(packed), packedSize, int(std::clamp<size_t>(expected, 1, INT_MAX)), &inflatedSize);
      if (!inflated) {
        return fail("corrupt ZIP chunk");
      }
      data = undoZipFilter(reinterpret_cast<const uint8_t*>(inflated), size_t(inflatedSize));
      free(inflated);
    }
    if (data.size() != expected) {
      return fail("chunk has the wrong size");
    }
    for (size_t line = 0; line != lines; line++) {
      for (size_t component = 0; component != 3; component++) {
        const size_t start = line * lineBytes + rgb[component] * width * 4;
        if (start + width * 4 > data.size()) {
          return fail("truncated chunk");
        }
        const size_t row = (first + line) * width;
        for (size_t x = 0; x != width; x++) {
          if (row + x < image.pixels.size()) {
            image.pixels[row + x][int(component)] = f32le(data.data() + start + 4 * x);
          }
        }
      }
    }
  }
  return image;
}

} // namespace npt
