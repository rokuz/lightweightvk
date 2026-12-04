/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Capture.h"

#include "Common.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <system_error>

#include <minilog/minilog.h>

// the camera path must match the Rust implementation bit for bit: no fused multiply-adds
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace npt {

namespace {

struct InputTexture {
  lvk::TextureHandle texture;
  size_t texel = 0;
  const char* suffix = nullptr;
};

constexpr const char* kBadPath = "cannot read the camera path";
constexpr const char* kBadOutput = "cannot write the capture";
constexpr const char* kBadJitter = "cannot read the capture jitter";

bool fail(const char* what) {
  LLOGW("Capture: %s\n", what);
  return false;
}

bool isSpace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

std::string_view trim(std::string_view s) {
  while (!s.empty() && isSpace(s.front())) {
    s.remove_prefix(1);
  }
  while (!s.empty() && isSpace(s.back())) {
    s.remove_suffix(1);
  }
  return s;
}

// Rust `str::lines()`: split at '\n' and drop one trailing '\r' of each line
std::vector<std::string_view> lines(std::string_view text) {
  std::vector<std::string_view> out;
  while (!text.empty()) {
    const size_t eol = text.find('\n');
    std::string_view line = text.substr(0, eol);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1);
    }
    out.push_back(line);
    if (eol == std::string_view::npos) {
      break;
    }
    text.remove_prefix(eol + 1);
  }
  return out;
}

// Rust `str::parse::<f32>()`: the whole string must be a decimal float, `inf`, `infinity` or `nan`
std::optional<float> parseF32(std::string_view s) {
  if (s.empty() || isSpace(s.front())) {
    return std::nullopt;
  }
  const std::string_view digits = (s.front() == '+' || s.front() == '-') ? s.substr(1) : s;
  const bool isHex = digits.size() > 1 && digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X');
  if (isHex) {
    return std::nullopt;
  }
  const std::string str(s);
  char* end = nullptr;
  const float value = std::strtof(str.c_str(), &end);
  if (end != str.c_str() + str.size()) {
    return std::nullopt;
  }
  return value;
}

// significant digits of |value| without the decimal point, and the decimal exponent of the first one
std::string scientificDigits(float value, std::optional<int> precision, int& exponent) {
  char buf[256] = {};
  const std::to_chars_result result = precision ? std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::scientific, *precision)
                                                : std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::scientific);
  std::string_view sci(buf, result.ptr);
  if (!sci.empty() && sci.front() == '-') {
    sci.remove_prefix(1);
  }
  const size_t e = sci.find('e');
  exponent = atoi(std::string(sci.substr(e + 1)).c_str());
  std::string digits;
  for (const char c : sci.substr(0, e)) {
    if (c != '.') {
      digits += c;
    }
  }
  return digits;
}

// Rust `format!("{x}")` of an `f32`: the shortest round-trip digits, never in scientific notation
std::string formatF32(float value) {
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value > 0 ? "inf" : "-inf";
  }
  const bool negative = std::signbit(value);
  int exponent = 0;
  std::string digits = scientificDigits(value, std::nullopt, exponent);
  {
    // `to_chars()` breaks ties between two shortest candidates to even, Rust rounds the exact value half up
    int exactExponent = 0;
    const std::string exact = scientificDigits(value, 120, exactExponent);
    std::string rounded = exact.substr(0, digits.size());
    if (exact[digits.size()] >= '5') {
      size_t i = rounded.size();
      while (i > 0 && rounded[i - 1] == '9') {
        rounded[--i] = '0';
      }
      if (i > 0) {
        rounded[i - 1]++;
      } else {
        rounded.insert(rounded.begin(), '1');
        rounded.pop_back();
        exactExponent++;
      }
    }
    const std::string candidate =
        (negative ? "-" : "") + rounded.substr(0, 1) + "." + rounded.substr(1) + "e" + std::to_string(exactExponent);
    const bool roundTrips = std::strtof(candidate.c_str(), nullptr) == value;
    if (roundTrips) {
      digits = rounded;
      exponent = exactExponent;
    }
  }
  while (digits.size() > 1 && digits.back() == '0') {
    digits.pop_back();
  }
  const int numDigits = int(digits.size());
  std::string out = negative ? "-" : "";
  if (exponent >= numDigits - 1) {
    out += digits + std::string(size_t(exponent - numDigits + 1), '0');
  } else if (exponent >= 0) {
    out += digits.substr(0, size_t(exponent + 1)) + "." + digits.substr(size_t(exponent + 1));
  } else {
    out += "0." + std::string(size_t(-exponent - 1), '0') + digits;
  }
  return out;
}

std::string array(const float* v, size_t count) {
  std::string out = "[";
  for (size_t i = 0; i != count; i++) {
    if (i) {
      out += ",";
    }
    out += formatF32(v[i]);
  }
  return out + "]";
}

const char* boolean(bool value) {
  return value ? "true" : "false";
}

std::string frameName(const char* prefix, uint32_t frame) {
  char buf[64] = {};
  snprintf(buf, sizeof(buf), "%s%05u", prefix, frame);
  return buf;
}

void pushHalf(std::vector<uint8_t>& out, float value) {
  const uint16_t bits = half(value);
  out.push_back(uint8_t(bits & 0xff));
  out.push_back(uint8_t(bits >> 8));
}

bool writeFile(const std::filesystem::path& path, const void* data, size_t size) {
  FILE* file = fopen(path.string().c_str(), "wb");
  if (!file) {
    return fail(kBadOutput);
  }
  const bool ok = fwrite(data, 1, size, file) == size;
  const bool closed = fclose(file) == 0;
  return (ok && closed) ? true : fail(kBadOutput);
}

bool writeFile(const std::filesystem::path& path, const std::string& text) {
  return writeFile(path, text.data(), text.size());
}

std::optional<std::string> readFile(const char* path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return std::nullopt;
  }
  std::ostringstream ss;
  ss << file.rdbuf();
  if (file.bad()) {
    return std::nullopt;
  }
  return ss.str();
}

std::optional<std::vector<std::array<float, 2>>> parseJitters(std::string_view text) {
  constexpr std::string_view kKey = "\"jitter\":[";
  std::vector<std::array<float, 2>> out;
  for (const std::string_view line : lines(text)) {
    if (trim(line).empty()) {
      continue;
    }
    const size_t start = line.find(kKey);
    if (start == std::string_view::npos) {
      return std::nullopt;
    }
    const std::string_view rest = line.substr(start + kKey.size());
    std::string_view body = rest.substr(0, rest.find(']'));
    std::vector<float> values;
    while (true) {
      const size_t comma = body.find(',');
      const std::optional<float> v = parseF32(trim(body.substr(0, comma)));
      if (!v) {
        return std::nullopt;
      }
      values.push_back(*v);
      if (comma == std::string_view::npos) {
        break;
      }
      body.remove_prefix(comma + 1);
    }
    if (values.size() != 2) {
      return std::nullopt;
    }
    out.push_back({values[0], values[1]});
  }
  return out;
}

float spline(float a, float b, float c, float d, float t) {
  return 0.5f * (2.0f * b + (c - a) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t * t + (3.0f * b - a - 3.0f * c + d) * t * t * t);
}

std::array<float, 3> catmullRom(const std::array<float, 3> (&p)[4], float t) {
  return {
      spline(p[0][0], p[1][0], p[2][0], p[3][0], t),
      spline(p[0][1], p[1][1], p[2][1], p[3][1], t),
      spline(p[0][2], p[1][2], p[2][2], p[3][2], t),
  };
}

uint32_t saturatingMul(uint32_t a, uint32_t b) {
  const uint64_t r = uint64_t(a) * uint64_t(b);
  return r > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max() : uint32_t(r);
}

uint32_t saturatingAdd(uint32_t a, uint32_t b) {
  const uint64_t r = uint64_t(a) + uint64_t(b);
  return r > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max() : uint32_t(r);
}

} // namespace

std::optional<CameraPath> CameraPath::parse(std::string_view text, uint32_t framesPerKey) {
  CameraPath path;
  for (const std::string_view line : lines(text)) {
    if (trim(line).empty()) {
      continue;
    }
    std::vector<float> v;
    size_t begin = 0;
    for (size_t i = 0; i <= line.size(); i++) {
      const bool isSeparator = i == line.size() || line[i] == ',' || isSpace(line[i]);
      if (!isSeparator) {
        continue;
      }
      if (i > begin) {
        if (const std::optional<float> value = parseF32(line.substr(begin, i - begin))) {
          v.push_back(*value);
        }
      }
      begin = i + 1;
    }
    if (v.size() != 6) {
      fail(kBadPath);
      return std::nullopt;
    }
    path.keys_.push_back({{{v[0], v[1], v[2]}, {v[3], v[4], v[5]}}});
  }
  if (path.keys_.size() < 2 || !framesPerKey) {
    fail(kBadPath);
    return std::nullopt;
  }
  path.framesPerKey_ = framesPerKey;
  return path;
}

std::optional<CameraPath> CameraPath::load(const char* path, uint32_t framesPerKey) {
  const std::optional<std::string> text = readFile(path);
  if (!text) {
    fail(kBadPath);
    return std::nullopt;
  }
  return parse(*text, framesPerKey);
}

uint32_t CameraPath::len() const {
  const size_t segments = keys_.empty() ? 0 : keys_.size() - 1;
  const uint32_t segments32 = segments > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max() : uint32_t(segments);
  return saturatingAdd(saturatingMul(segments32, framesPerKey_), 1);
}

CameraPath::Key CameraPath::key(int64_t index) const {
  const int64_t last = int64_t(keys_.size()) - 1;
  const int64_t clamped = std::clamp<int64_t>(index, 0, std::max<int64_t>(last, 0));
  return size_t(clamped) < keys_.size() ? keys_[size_t(clamped)] : Key{};
}

CameraPose CameraPath::pose(uint32_t frame) const {
  if (!framesPerKey_) {
    return {};
  }
  const uint32_t length = len();
  frame = std::min(frame, length ? length - 1 : 0);
  const int64_t segment = int64_t(frame / framesPerKey_);
  const float t = float(frame % framesPerKey_) / float(framesPerKey_);
  const Key k[4] = {key(segment - 1), key(segment), key(segment + 1), key(segment + 2)};
  const std::array<float, 3> positions[4] = {k[0][0], k[1][0], k[2][0], k[3][0]};
  const std::array<float, 3> targets[4] = {k[0][1], k[1][1], k[2][1], k[3][1]};
  const std::array<float, 3> position = catmullRom(positions, t);
  const std::array<float, 3> target = catmullRom(targets, t);
  const std::array<float, 3> d = {target[0] - position[0], target[1] - position[1], target[2] - position[2]};
  const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  const std::array<float, 3> forward = len > 0.0f ? std::array<float, 3>{d[0] / len, d[1] / len, d[2] / len}
                                                  : std::array<float, 3>{0.0f, 0.0f, -1.0f};
  return CameraPose{.position = position, .forward = forward};
}

uint16_t half(float value) {
  const float v = std::isfinite(value) ? std::clamp(value, -65504.0f, 65504.0f) : 0.0f;
  uint32_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const int32_t exponent = int32_t((bits >> 23) & 0xff) - 112;
  const uint32_t mantissa = bits & 0x007fffff;
  uint32_t magnitude = 0;
  if (exponent <= 0) {
    if (exponent >= -10) {
      const uint32_t shift = uint32_t(1 - exponent);
      magnitude = (((mantissa | 0x00800000) >> shift) + 0x1000) >> 13;
    }
  } else {
    magnitude = (uint32_t(exponent) << 10) + (mantissa >> 13) + ((mantissa >> 12) & 1);
  }
  const uint32_t result = sign | magnitude;
  return result > 0xffff ? 0 : uint16_t(result);
}

float halfToF32(uint16_t bits) {
  const float sign = (bits & 0x8000) ? -1.0f : 1.0f;
  const int exponent = (bits >> 10) & 0x1f;
  const float mantissa = float(bits & 0x3ff);
  float magnitude = 0.0f;
  if (exponent == 0) {
    magnitude = mantissa * std::ldexp(1.0f, -24);
  } else if (exponent == 31) {
    magnitude = mantissa == 0.0f ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
  } else {
    magnitude = (1.0f + mantissa / 1024.0f) * std::ldexp(1.0f, exponent - 15);
  }
  return sign * magnitude;
}

Capture::~Capture() {
  if (log_) {
    fclose(log_);
  }
}

Capture::Capture(Capture&& other) noexcept {
  *this = std::move(other);
}

Capture& Capture::operator=(Capture&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (log_) {
    fclose(log_);
  }
  dir_ = std::move(other.dir_);
  path_ = std::move(other.path_);
  warmup_ = other.warmup_;
  referenceSamples_ = other.referenceSamples_;
  referenceFrames_ = other.referenceFrames_;
  oracle_ = other.oracle_;
  pathSamples_ = other.pathSamples_;
  renderSamples_ = other.renderSamples_;
  pixelFilter_ = other.pixelFilter_;
  jitters_ = std::move(other.jitters_);
  held_ = other.held_;
  sample_ = other.sample_;
  frame_ = other.frame_;
  log_ = other.log_;
  other.log_ = nullptr;
  return *this;
}

bool Capture::init(const char* dir,
                   CameraPath path,
                   uint32_t warmup,
                   uint32_t referenceSamples,
                   uint32_t referenceFrames,
                   bool oracle,
                   uint32_t pathSamples) {
  const std::filesystem::path root(dir);
  std::error_code ec;
  std::filesystem::create_directories(root / (referenceSamples > 0 ? "reference" : "input"), ec);
  if (ec) {
    return fail(kBadOutput);
  }
  *this = Capture();
  dir_ = root;
  path_ = std::move(path);
  warmup_ = warmup;
  referenceSamples_ = referenceSamples;
  referenceFrames_ = referenceFrames;
  oracle_ = oracle;
  pathSamples_ = pathSamples;
  return true;
}

bool Capture::withRenderReference(uint32_t samples, bool pixelFilter) {
  if (samples > 0) {
    std::error_code ec;
    std::filesystem::create_directories(dir_ / "reference", ec);
    if (ec) {
      return fail(kBadOutput);
    }
  }
  renderSamples_ = samples;
  pixelFilter_ = pixelFilter;
  return true;
}

bool Capture::withJitter(const char* path) {
  const std::optional<std::string> text = readFile(path);
  if (!text) {
    return fail(kBadJitter);
  }
  std::optional<std::vector<std::array<float, 2>>> jitters = parseJitters(*text);
  if (!jitters) {
    return fail(kBadJitter);
  }
  jitters_ = std::move(*jitters);
  return true;
}

std::optional<std::array<float, 2>> Capture::jitter() const {
  if (frame_ < jitters_.size()) {
    return jitters_[frame_];
  }
  return std::nullopt;
}

uint32_t Capture::totalFrames() const {
  if (denoisedReference()) {
    return saturatingMul(path_.len(), referenceFrames_);
  }
  if (reference()) {
    return saturatingMul(path_.len(), referenceSamples_);
  }
  if (renderReference()) {
    return saturatingMul(path_.len(), renderSamples_);
  }
  return saturatingAdd(saturatingMul(path_.len(), std::max(pathSamples_, 1u)), warmup_);
}

bool Capture::film(lvk::IContext* ctx, lvk::BufferHandle film, lvk::Dimensions dims, float scale, const std::string& name) const {
  const size_t count = size_t(dims.width) * size_t(dims.height);
  std::vector<float> pixels(count * 4, 0.0f);
  if (!downloadBuffer(ctx, film, pixels.data(), pixels.size() * sizeof(float), 0)) {
    return fail(kBadOutput);
  }
  std::vector<uint8_t> out;
  out.reserve(count * 6);
  for (size_t i = 0; i != count; i++) {
    for (size_t c = 0; c != 3; c++) {
      pushHalf(out, pixels[i * 4 + c] * scale);
    }
  }
  return writeFile(dir_ / name, out.data(), out.size());
}

bool Capture::texture(lvk::IContext* ctx, lvk::TextureHandle texture, lvk::Dimensions dims, size_t texel, const std::string& name) const {
  std::vector<uint8_t> bytes(size_t(dims.width) * size_t(dims.height) * texel, 0);
  const lvk::TextureRangeDesc range = {.dimensions = {.width = dims.width, .height = dims.height}};
  if (!ctx->download(texture, range, bytes.data()).isOk()) {
    return fail(kBadOutput);
  }
  return writeFile(dir_ / name, bytes.data(), bytes.size());
}

bool Capture::record(const CameraPose& pose, const FrameCamera& camera, uint32_t samples) {
  if (!log_) {
    const char* name = (reference() || renderReference()) ? "reference.jsonl" : "input.jsonl";
    log_ = fopen((dir_ / name).string().c_str(), "wb");
    if (!log_) {
      return fail(kBadOutput);
    }
  }
  const std::string line = "{\"frame\":" + std::to_string(frame_) + ",\"samples\":" + std::to_string(samples) +
                           ",\"position\":" + array(pose.position.data(), 3) + ",\"forward\":" + array(pose.forward.data(), 3) +
                           ",\"right\":" + array(camera.right.data(), 3) + ",\"up\":" + array(camera.up.data(), 3) +
                           ",\"tan_half_fov\":" + formatF32(camera.tanHalfFov) + ",\"aspect\":" + formatF32(camera.aspect) +
                           ",\"jitter\":" + array(camera.jitter.data(), 2) + ",\"exposure\":" + formatF32(camera.exposure) + "}\n";
  // flushed per line like the unbuffered Rust file
  if (fwrite(line.data(), 1, line.size(), log_) != line.size() || fflush(log_)) {
    return fail(kBadOutput);
  }
  return true;
}

bool Capture::inputFrame(lvk::IContext* ctx, lvk::BufferHandle film, const InputTextures& textures, const FrameCamera& camera) {
  if (done() || reference() || renderReference()) {
    return true;
  }
  if (held_ < warmup_) {
    held_++;
    return true;
  }
  ctx->wait({});
  const CameraPose pose = this->pose();
  const std::string stem = pathTracedInput() ? frameName("input/", frame_) + ".s" + std::to_string(sample_) : frameName("input/", frame_);
  const lvk::Dimensions source = textures.source;
  if (!this->film(ctx, film, source, 1.0f, stem + ".color.f16")) {
    return false;
  }
  const InputTexture inputs[] = {
      {textures.diffuseAlbedo, 8, "diffuse_albedo.f16"},
      {textures.specularAlbedo, 8, "specular_albedo.f16"},
      {textures.normalRoughness, 8, "normal_roughness.f16"},
      {textures.depth, 4, "depth.f32"},
      {textures.motion, 4, "motion.f16"},
  };
  for (const InputTexture& input : inputs) {
    if (!texture(ctx, input.texture, source, input.texel, stem + "." + input.suffix)) {
      return false;
    }
  }
  if (oracle_ && !texture(ctx, textures.output, textures.target, 8, stem + ".oracle.f16")) {
    return false;
  }
  if (frame_ == 0 && sample_ == 0) {
    const std::string meta = "{\"frames\":" + std::to_string(path_.len()) + ",\"source\":[" + std::to_string(source.width) + "," +
                             std::to_string(source.height) + "],\"target\":[" + std::to_string(textures.target.width) + "," +
                             std::to_string(textures.target.height) +
                             "],\"color\":\"rgb16f\",\"diffuse_albedo\":\"rgba16f\",\"specular_albedo\":\"rgba16f\","
                             "\"normal_roughness\":\"rgba16f\",\"depth\":\"r32f\",\"motion\":\"rg16f\",\"path_samples\":" +
                             std::to_string(pathSamples_) + (oracle_ ? ",\"oracle\":\"rgba16f\"" : "") + "}\n";
    if (!writeFile(dir_ / "input.json", meta)) {
      return false;
    }
  }
  if (sample_ == 0 && !record(pose, camera, std::max(pathSamples_, 1u))) {
    return false;
  }
  sample_++;
  if (sample_ >= std::max(pathSamples_, 1u)) {
    sample_ = 0;
    frame_++;
  }
  return true;
}

bool Capture::denoisedReferenceFrame(lvk::IContext* ctx, lvk::TextureHandle output, lvk::Dimensions dims, const FrameCamera& camera) {
  if (done() || !denoisedReference()) {
    return true;
  }
  held_++;
  if (held_ < referenceFrames_) {
    return true;
  }
  ctx->wait({});
  const CameraPose pose = this->pose();
  std::vector<uint8_t> texels(size_t(dims.width) * size_t(dims.height) * 8, 0);
  const lvk::TextureRangeDesc range = {.dimensions = {.width = dims.width, .height = dims.height}};
  if (!ctx->download(output, range, texels.data()).isOk()) {
    return fail(kBadOutput);
  }
  const float scale = camera.exposure > 0.0f ? 1.0f / camera.exposure : 1.0f;
  std::vector<uint8_t> out;
  out.reserve(texels.size() / 8 * 6);
  for (size_t i = 0; i + 8 <= texels.size(); i += 8) {
    for (size_t c = 0; c != 3; c++) {
      const uint16_t bits = uint16_t(texels[i + c * 2] | (texels[i + c * 2 + 1] << 8));
      pushHalf(out, halfToF32(bits) * scale);
    }
  }
  if (!writeFile(dir_ / (frameName("reference/", frame_) + ".color.f16"), out.data(), out.size())) {
    return false;
  }
  if (frame_ == 0) {
    const std::string meta = "{\"frames\":" + std::to_string(path_.len()) + ",\"size\":[" + std::to_string(dims.width) + "," +
                             std::to_string(dims.height) + "],\"samples\":" + std::to_string(referenceSamples_) +
                             ",\"held_frames\":" + std::to_string(referenceFrames_) + ",\"color\":\"rgb16f\"}\n";
    if (!writeFile(dir_ / "reference.json", meta)) {
      return false;
    }
  }
  if (!record(pose, camera, referenceSamples_)) {
    return false;
  }
  frame_++;
  held_ = 0;
  return true;
}

bool Capture::referenceFrame(lvk::IContext* ctx,
                             lvk::BufferHandle film,
                             lvk::Dimensions dims,
                             uint32_t accumulated,
                             const FrameCamera& camera) {
  const uint32_t samples = reference() ? referenceSamples_ : renderSamples_;
  if (done() || denoisedReference() || !samples || accumulated + 1 < samples) {
    return true;
  }
  ctx->wait({});
  const CameraPose pose = this->pose();
  const float scale = 1.0f / (float(accumulated) + 1.0f);
  if (!this->film(ctx, film, dims, scale, frameName("reference/", frame_) + ".color.f16")) {
    return false;
  }
  if (frame_ == 0) {
    const std::string meta = "{\"frames\":" + std::to_string(path_.len()) + ",\"size\":[" + std::to_string(dims.width) + "," +
                             std::to_string(dims.height) + "],\"samples\":" + std::to_string(samples) +
                             ",\"jittered\":" + boolean(renderReference()) + ",\"pixel_filter\":" + boolean(pixelFilter()) +
                             ",\"color\":\"rgb16f\"}\n";
    if (!writeFile(dir_ / "reference.json", meta)) {
      return false;
    }
  }
  if (!record(pose, camera, accumulated + 1)) {
    return false;
  }
  frame_++;
  return true;
}

} // namespace npt
