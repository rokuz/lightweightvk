/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "BistroScene.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

#include <imgui/imgui.h>
#include <meshoptimizer.h>
#include <minilog/minilog.h>
#include <stb/stb_image.h>

#include "Common.h"

// the Rust code never fuses multiplies and adds; keep the CPU math bit-exact
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace npt {

namespace {

constexpr uint32_t kMeshCacheVersion = 0xC0DE0010;
constexpr size_t kMaxMaterialName = 128;
constexpr size_t kMaterialRecordSize = kMaxMaterialName * 7 + 84;
constexpr uint32_t kMaxInstanceCustomIndex = 0x00FFFFFF;

bool isSpace(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

std::string trim(const std::string& s) {
  size_t begin = 0;
  size_t end = s.size();
  while (begin < end && isSpace(s[begin])) {
    begin++;
  }
  while (end > begin && isSpace(s[end - 1])) {
    end--;
  }
  return s.substr(begin, end - begin);
}

std::vector<std::string> splitWhitespace(const std::string& s) {
  std::vector<std::string> tokens;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && isSpace(s[i])) {
      i++;
    }
    const size_t start = i;
    while (i < s.size() && !isSpace(s[i])) {
      i++;
    }
    if (i > start) {
      tokens.push_back(s.substr(start, i - start));
    }
  }
  return tokens;
}

std::string replaceBackslashes(std::string s) {
  std::replace(s.begin(), s.end(), '\\', '/');
  return s;
}

bool parseF32(const std::string& token, float& out) {
  if (token.empty()) {
    return false;
  }
  char* end = nullptr;
  const float value = strtof(token.c_str(), &end);
  if (end != token.c_str() + token.size()) {
    return false;
  }
  out = value;
  return true;
}

bool parseVec2Tokens(const std::string& s, glm::vec2& out) {
  const std::vector<std::string> tokens = splitWhitespace(s);
  return tokens.size() >= 2 && parseF32(tokens[0], out.x) && parseF32(tokens[1], out.y);
}

bool parseVec3Tokens(const std::string& s, glm::vec3& out) {
  const std::vector<std::string> tokens = splitWhitespace(s);
  return tokens.size() >= 3 && parseF32(tokens[0], out.x) && parseF32(tokens[1], out.y) && parseF32(tokens[2], out.z);
}

bool parseFirstF32(const std::string& s, float& out) {
  const std::vector<std::string> tokens = splitWhitespace(s);
  return !tokens.empty() && parseF32(tokens[0], out);
}

// the keyword and the rest of a line; a line without whitespace has no rest and is skipped
bool splitFirstToken(const std::string& s, std::string& outHead, std::string& outTail) {
  size_t start = 0;
  while (start < s.size() && isSpace(s[start])) {
    start++;
  }
  size_t splitAt = start;
  while (splitAt < s.size() && !isSpace(s[splitAt])) {
    splitAt++;
  }
  if (splitAt >= s.size()) {
    return false;
  }
  outHead = s.substr(start, splitAt - start);
  size_t tail = splitAt;
  while (tail < s.size() && isSpace(s[tail])) {
    tail++;
  }
  outTail = s.substr(tail);
  return true;
}

// Rust `str::lines()`: split at `\n` and drop a trailing `\r`
std::vector<std::string> splitLines(const std::vector<uint8_t>& bytes) {
  std::vector<std::string> lines;
  size_t start = 0;
  while (start < bytes.size()) {
    size_t end = start;
    while (end < bytes.size() && bytes[end] != '\n') {
      end++;
    }
    size_t lineEnd = end;
    if (lineEnd > start && bytes[lineEnd - 1] == '\r') {
      lineEnd--;
    }
    lines.emplace_back(reinterpret_cast<const char*>(bytes.data()) + start, lineEnd - start);
    start = end + 1;
  }
  return lines;
}

std::string toLowerAscii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return s;
}

uint16_t packSnorm2x8(float x, float y) {
  const uint16_t dx = static_cast<uint16_t>(std::clamp(std::round(127.5f + std::clamp(x, -1.0f, 1.0f) * 127.5f), 0.0f, 255.0f));
  const uint16_t dy = static_cast<uint16_t>(std::clamp(std::round(127.5f + std::clamp(y, -1.0f, 1.0f) * 127.5f), 0.0f, 255.0f));
  return static_cast<uint16_t>(dx | (dy << 8));
}

uint16_t f32ToF16Bits(float val) {
  uint32_t bits = 0;
  memcpy(&bits, &val, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff);
  const uint32_t mant = bits & 0x007fffff;
  if (exp == 0xff) {
    if (mant) {
      return static_cast<uint16_t>(sign | 0x7e00 | (mant >> 13));
    }
    return static_cast<uint16_t>(sign | 0x7c00);
  }
  const int32_t newExp = exp - 127 + 15;
  if (newExp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00);
  }
  if (newExp <= 0) {
    if (newExp < -10) {
      return sign;
    }
    const uint32_t m = mant | 0x00800000;
    const uint32_t shift = static_cast<uint32_t>(14 - newExp);
    const uint32_t halfBit = 1u << (shift - 1);
    const uint32_t rem = m & ((1u << shift) - 1);
    uint16_t sub = static_cast<uint16_t>(m >> shift);
    if (rem > halfBit || (rem == halfBit && (sub & 1))) {
      sub++;
    }
    return static_cast<uint16_t>(sign | sub);
  }
  const uint32_t rem = mant & 0x1fff;
  uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(newExp) << 10) | (mant >> 13));
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) {
    h = static_cast<uint16_t>(h + 1);
  }
  return h;
}

bool writeFile(const std::filesystem::path& path, const void* data, size_t size) {
  FILE* file = fopen(path.string().c_str(), "wb");
  if (!file) {
    return false;
  }
  const bool ok = fwrite(data, 1, size, file) == size;
  fclose(file);
  return ok;
}

// mesh cache

uint32_t readU32(const uint8_t* buf) {
  uint32_t v = 0;
  memcpy(&v, buf, sizeof(v));
  return v;
}

float readF32(const uint8_t* buf) {
  float v = 0;
  memcpy(&v, buf, sizeof(v));
  return v;
}

glm::vec3 readVec3(const uint8_t* buf) {
  return glm::vec3(readF32(buf), readF32(buf + 4), readF32(buf + 8));
}

std::string readFixedStr(const uint8_t* buf) {
  size_t len = 0;
  while (len < kMaxMaterialName && buf[len]) {
    len++;
  }
  return replaceBackslashes(std::string(reinterpret_cast<const char*>(buf), len));
}

void writeFixedStr(std::vector<uint8_t>& out, const std::string& s) {
  const std::string normalized = replaceBackslashes(s);
  const size_t copyLen = std::min(normalized.size(), kMaxMaterialName - 1);
  out.insert(out.end(), normalized.begin(), normalized.begin() + copyLen);
  out.resize(out.size() + (kMaxMaterialName - copyLen), 0);
}

template<typename T>
void writePod(std::vector<uint8_t>& out, const T& value) {
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

void writeVec3(std::vector<uint8_t>& out, const glm::vec3& v) {
  writePod(out, v.x);
  writePod(out, v.y);
  writePod(out, v.z);
}

std::vector<uint8_t> encodeCachedMaterial(const CachedMaterial& mtl) {
  std::vector<uint8_t> out;
  out.reserve(kMaterialRecordSize);
  writeFixedStr(out, mtl.name);
  writeVec3(out, mtl.ambient);
  writeVec3(out, mtl.diffuse);
  writeFixedStr(out, mtl.ambientTexname);
  writeFixedStr(out, mtl.diffuseTexname);
  writeFixedStr(out, mtl.alphaTexname);
  writeFixedStr(out, mtl.specularTexname);
  writeFixedStr(out, mtl.normalTexname);
  writeFixedStr(out, mtl.emissiveTexname);
  writeVec3(out, mtl.emissive);
  writePod(out, mtl.ior);
  writePod(out, mtl.dissolve);
  writePod(out, mtl.shininess);
  writeVec3(out, mtl.transmissionFilter);
  writePod(out, mtl.model);
  writePod(out, mtl.roughness);
  writePod(out, mtl.conductorRoughness);
  writeVec3(out, mtl.conductorF0);
  return out;
}

CachedMaterial decodeCachedMaterial(const uint8_t* buf) {
  const size_t offAmb = kMaxMaterialName;
  const size_t offDif = offAmb + 12;
  const size_t offT0 = offDif + 12;
  const size_t offE = offT0 + kMaxMaterialName * 6;
  return CachedMaterial{
      .name = readFixedStr(buf),
      .ambient = readVec3(buf + offAmb),
      .diffuse = readVec3(buf + offDif),
      .ambientTexname = readFixedStr(buf + offT0),
      .diffuseTexname = readFixedStr(buf + offT0 + kMaxMaterialName),
      .alphaTexname = readFixedStr(buf + offT0 + kMaxMaterialName * 2),
      .specularTexname = readFixedStr(buf + offT0 + kMaxMaterialName * 3),
      .normalTexname = readFixedStr(buf + offT0 + kMaxMaterialName * 4),
      .emissive = readVec3(buf + offE),
      .emissiveTexname = readFixedStr(buf + offT0 + kMaxMaterialName * 5),
      .ior = readF32(buf + offE + 12),
      .dissolve = readF32(buf + offE + 16),
      .shininess = readF32(buf + offE + 20),
      .transmissionFilter = readVec3(buf + offE + 24),
      .model = readU32(buf + offE + 36),
      .roughness = readF32(buf + offE + 40),
      .conductorRoughness = readF32(buf + offE + 44),
      .conductorF0 = readVec3(buf + offE + 48),
  };
}

bool loadFromCache(const ContentRoot& content, const std::filesystem::path& cachePath, BistroScene& outScene) {
  const std::vector<uint8_t> data = content.read(cachePath);
  if (data.size() < 16) {
    return false;
  }
  if (readU32(data.data()) != kMeshCacheVersion) {
    return false;
  }
  const uint64_t numMaterials = readU32(data.data() + 4);
  const uint64_t numVertices = readU32(data.data() + 8);
  const uint64_t numIndices = readU32(data.data() + 12);
  const uint64_t expectedLen = numMaterials * kMaterialRecordSize + numVertices * sizeof(BistroVertex) + numIndices * sizeof(uint32_t) + 16;
  if (expectedLen != data.size()) {
    return false;
  }
  size_t offset = 16;
  BistroScene scene;
  scene.cachedMaterials.reserve(numMaterials);
  for (uint64_t i = 0; i != numMaterials; i++) {
    scene.cachedMaterials.push_back(decodeCachedMaterial(data.data() + offset));
    offset += kMaterialRecordSize;
  }
  scene.vertices.resize(numVertices);
  memcpy(scene.vertices.data(), data.data() + offset, numVertices * sizeof(BistroVertex));
  offset += numVertices * sizeof(BistroVertex);
  scene.indices.resize(numIndices);
  memcpy(scene.indices.data(), data.data() + offset, numIndices * sizeof(uint32_t));
  outScene = std::move(scene);
  return true;
}

bool saveToCache(const BistroScene& scene, const std::filesystem::path& cachePath) {
  std::error_code ec;
  if (cachePath.has_parent_path()) {
    std::filesystem::create_directories(cachePath.parent_path(), ec);
  }
  std::vector<uint8_t> out;
  writePod(out, kMeshCacheVersion);
  writePod(out, static_cast<uint32_t>(scene.cachedMaterials.size()));
  writePod(out, static_cast<uint32_t>(scene.vertices.size()));
  writePod(out, static_cast<uint32_t>(scene.indices.size()));
  for (const CachedMaterial& mtl : scene.cachedMaterials) {
    const std::vector<uint8_t> encoded = encodeCachedMaterial(mtl);
    out.insert(out.end(), encoded.begin(), encoded.end());
  }
  const uint8_t* vertices = reinterpret_cast<const uint8_t*>(scene.vertices.data());
  out.insert(out.end(), vertices, vertices + scene.vertices.size() * sizeof(BistroVertex));
  const uint8_t* indices = reinterpret_cast<const uint8_t*>(scene.indices.data());
  out.insert(out.end(), indices, indices + scene.indices.size() * sizeof(uint32_t));
  return writeFile(cachePath, out.data(), out.size());
}

BistroScene fromTriangleSoup(const std::filesystem::path& cachePath,
                             const std::vector<BistroVertex>& rawVertices,
                             std::vector<CachedMaterial>&& cachedMaterials) {
  const size_t vertexCount = rawVertices.size();
  std::vector<uint32_t> remap(vertexCount);
  const size_t remappedCount =
      meshopt_generateVertexRemap(remap.data(), nullptr, vertexCount, rawVertices.data(), vertexCount, sizeof(BistroVertex));
  std::vector<uint32_t> indices(vertexCount);
  meshopt_remapIndexBuffer(indices.data(), nullptr, vertexCount, remap.data());
  std::vector<BistroVertex> vertices(remappedCount);
  meshopt_remapVertexBuffer(vertices.data(), rawVertices.data(), vertexCount, sizeof(BistroVertex), remap.data());

  if (remappedCount > 0 && !indices.empty()) {
    meshopt_optimizeVertexCache(indices.data(), indices.data(), indices.size(), remappedCount);
    meshopt_optimizeOverdraw(
        indices.data(), indices.data(), indices.size(), vertices.data()->position, vertices.size(), sizeof(BistroVertex), 1.05f);
    const size_t fetched = meshopt_optimizeVertexFetch(
        vertices.data(), indices.data(), indices.size(), vertices.data(), vertices.size(), sizeof(BistroVertex));
    vertices.resize(fetched);
  }

  BistroScene scene = {
      .vertices = std::move(vertices),
      .indices = std::move(indices),
      .cachedMaterials = std::move(cachedMaterials),
  };
  (void)saveToCache(scene, cachePath);
  return scene;
}

// OBJ/MTL parsing

std::string cleanMtlTexPath(const std::string& raw) {
  const std::vector<std::string> tokens = splitWhitespace(raw);
  auto isNumber = [&tokens](size_t idx) {
    float value = 0;
    return idx < tokens.size() && parseF32(tokens[idx], value);
  };
  size_t idx = 0;
  while (idx < tokens.size()) {
    const std::string& tok = tokens[idx];
    if (tok[0] == '-') {
      if (tok == "-mm") {
        idx += 3;
      } else if (tok == "-o" || tok == "-s" || tok == "-t") {
        idx += 2 + (isNumber(idx + 2) ? 1 : 0) + (isNumber(idx + 2) && isNumber(idx + 3) ? 1 : 0);
      } else {
        idx += 2;
      }
      continue;
    }
    std::string tail;
    for (size_t i = idx; i != tokens.size(); i++) {
      if (i != idx) {
        tail += ' ';
      }
      tail += tokens[i];
    }
    return replaceBackslashes(tail);
  }
  return {};
}

void parseMtlBytes(const std::vector<uint8_t>& mtlBytes,
                   std::vector<CachedMaterial>& materials,
                   std::unordered_map<std::string, uint16_t>& mtlLookup) {
  std::optional<size_t> activeIdx;
  for (const std::string& rawLine : splitLines(mtlBytes)) {
    const std::string line = trim(rawLine);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::string keyword;
    std::string rest;
    if (!splitFirstToken(line, keyword, rest)) {
      continue;
    }
    if (keyword == "newmtl") {
      const std::string name = trim(rest);
      const size_t idx = materials.size();
      if (idx <= UINT16_MAX) {
        mtlLookup[name] = static_cast<uint16_t>(idx);
        materials.push_back(CachedMaterial{
            .name = name,
            .ior = 1.5f,
            .dissolve = 1.0f,
            .shininess = 0.0f,
            .transmissionFilter = glm::vec3(1.0f),
        });
        activeIdx = idx;
      } else {
        activeIdx.reset();
      }
      continue;
    }
    if (!activeIdx || *activeIdx >= materials.size()) {
      continue;
    }
    CachedMaterial& mtl = materials[*activeIdx];
    glm::vec3 c;
    float v = 0;
    if (keyword == "Ka") {
      if (parseVec3Tokens(rest, c)) {
        mtl.ambient = c;
      }
    } else if (keyword == "Kd") {
      if (parseVec3Tokens(rest, c)) {
        mtl.diffuse = c;
      }
    } else if (keyword == "map_Ka") {
      mtl.ambientTexname = cleanMtlTexPath(rest);
    } else if (keyword == "map_Kd") {
      mtl.diffuseTexname = cleanMtlTexPath(rest);
    } else if (keyword == "map_d") {
      mtl.alphaTexname = cleanMtlTexPath(rest);
    } else if (keyword == "map_Ks") {
      mtl.specularTexname = cleanMtlTexPath(rest);
    } else if (keyword == "map_bump" || keyword == "bump") {
      mtl.normalTexname = cleanMtlTexPath(rest);
    } else if (keyword == "Ke") {
      if (parseVec3Tokens(rest, c)) {
        mtl.emissive = c;
      }
    } else if (keyword == "map_Ke") {
      mtl.emissiveTexname = cleanMtlTexPath(rest);
    } else if (keyword == "Ni") {
      if (parseFirstF32(rest, v)) {
        mtl.ior = v;
      }
    } else if (keyword == "Tf") {
      if (parseVec3Tokens(rest, c)) {
        mtl.transmissionFilter = c;
      }
    } else if (keyword == "Ns") {
      if (parseFirstF32(rest, v)) {
        mtl.shininess = v;
      }
    } else if (keyword == "d") {
      if (parseFirstF32(rest, v)) {
        mtl.dissolve = v;
      }
    }
  }
}

std::optional<size_t> resolveObj1Based(const std::string& raw, size_t lenWithDummy) {
  if (raw.empty()) {
    return std::nullopt;
  }
  char* end = nullptr;
  const long long idx = strtoll(raw.c_str(), &end, 10);
  if (end != raw.c_str() + raw.size()) {
    return std::nullopt;
  }
  if (idx > 0) {
    const size_t u = static_cast<size_t>(idx);
    return u < lenWithDummy ? std::optional<size_t>(u) : std::nullopt;
  }
  if (idx < 0) {
    const size_t realLen = lenWithDummy ? lenWithDummy - 1 : 0;
    const size_t magnitude = static_cast<size_t>(-(idx + 1)) + 1;
    if (magnitude > realLen) {
      return std::nullopt;
    }
    const size_t u = realLen - magnitude + 1;
    return u < lenWithDummy ? std::optional<size_t>(u) : std::nullopt;
  }
  return size_t(0);
}

void parseBistroObjAndMtl(const ContentRoot& content,
                          const std::vector<uint8_t>& objBytes,
                          const std::filesystem::path& objDir,
                          std::vector<BistroVertex>& outVertices,
                          std::vector<CachedMaterial>& outMaterials) {
  std::vector<glm::vec3> positions = {glm::vec3(0.0f)};
  std::vector<glm::vec2> texcoords = {glm::vec2(0.0f)};
  std::vector<glm::vec3> normals = {glm::vec3(0.0f, 1.0f, 0.0f)};
  std::vector<CachedMaterial> materials = {CachedMaterial{}};
  std::unordered_map<std::string, uint16_t> mtlLookup;
  uint16_t currentMtl = 0;
  std::vector<BistroVertex> vertices;
  vertices.reserve(1500000);

  for (const std::string& rawLine : splitLines(objBytes)) {
    const std::string line = trim(rawLine);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::string keyword;
    std::string rest;
    if (!splitFirstToken(line, keyword, rest)) {
      continue;
    }
    if (keyword == "v") {
      glm::vec3 v;
      if (parseVec3Tokens(rest, v)) {
        positions.push_back(v);
      }
    } else if (keyword == "vt") {
      glm::vec2 uv;
      if (parseVec2Tokens(rest, uv)) {
        texcoords.push_back(uv);
      }
    } else if (keyword == "vn") {
      glm::vec3 n;
      if (parseVec3Tokens(rest, n)) {
        normals.push_back(n);
      }
    } else if (keyword == "mtllib") {
      const std::string mtlRel = replaceBackslashes(trim(rest));
      if (!mtlRel.empty()) {
        const std::vector<uint8_t> mtlBytes = content.read(resolveCaseInsensitive(objDir / mtlRel));
        if (!mtlBytes.empty()) {
          parseMtlBytes(mtlBytes, materials, mtlLookup);
        }
      }
    } else if (keyword == "usemtl") {
      const std::unordered_map<std::string, uint16_t>::const_iterator it = mtlLookup.find(trim(rest));
      currentMtl = it != mtlLookup.end() ? it->second : 0;
    } else if (keyword == "f") {
      const size_t lens[3] = {positions.size(), texcoords.size(), normals.size()};
      for (const std::array<size_t, 3>& corner : triangulateObjFace(splitWhitespace(rest), lens)) {
        const glm::vec3 pos = corner[0] < positions.size() ? positions[corner[0]] : glm::vec3(0.0f);
        const glm::vec2 uv = corner[1] < texcoords.size() ? texcoords[corner[1]] : glm::vec2(0.0f);
        const glm::vec3 n = corner[2] < normals.size() ? normals[corner[2]] : glm::vec3(0.0f, 1.0f, 0.0f);
        vertices.push_back(BistroVertex{
            .position = {pos.x, pos.y, pos.z},
            .uv = npt::packHalf2x16(uv),
            .normal = npt::packOctahedral16(n),
            .mtlIndex = currentMtl,
        });
      }
    }
  }
  outVertices = std::move(vertices);
  outMaterials = std::move(materials);
}

// BC7 mode 6 encoder and the KTX2 container of `bc7_ktx2.rs`

constexpr uint8_t kKtx2Magic[12] = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};
constexpr uint32_t kVkFormatBc7UnormBlock = 145;
constexpr uint32_t kBc7Weights4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

using Texel = std::array<uint8_t, 4>;

void fitPrincipalAxisEndpoints(const Texel (&texels)[16], Texel& outLo, Texel& outHi) {
  float mean[4] = {};
  for (const Texel& px : texels) {
    for (size_t ch = 0; ch != 4; ch++) {
      mean[ch] += static_cast<float>(px[ch]);
    }
  }
  for (float& m : mean) {
    m *= 1.0f / 16.0f;
  }

  float axis[4] = {};
  float bestDist2 = 0.0f;
  for (const Texel& px : texels) {
    float d[4] = {};
    float dist2 = 0.0f;
    for (size_t ch = 0; ch != 4; ch++) {
      const float diff = static_cast<float>(px[ch]) - mean[ch];
      d[ch] = diff;
      dist2 += diff * diff;
    }
    if (dist2 > bestDist2) {
      bestDist2 = dist2;
      memcpy(axis, d, sizeof(axis));
    }
  }

  if (bestDist2 < 1e-4f) {
    outLo = texels[0];
    outHi = texels[0];
    return;
  }

  for (int iter = 0; iter != 4; iter++) {
    float next[4] = {};
    for (const Texel& px : texels) {
      float dot = 0.0f;
      float centered[4] = {};
      for (size_t ch = 0; ch != 4; ch++) {
        const float c = static_cast<float>(px[ch]) - mean[ch];
        centered[ch] = c;
        dot += c * axis[ch];
      }
      for (size_t ch = 0; ch != 4; ch++) {
        next[ch] += dot * centered[ch];
      }
    }
    float sum = 0.0f;
    for (const float v : next) {
      sum += v * v;
    }
    const float len = std::sqrt(sum);
    if (len > 1e-6f) {
      for (size_t ch = 0; ch != 4; ch++) {
        axis[ch] = next[ch] / len;
      }
    }
  }

  float axisSum = 0.0f;
  for (const float v : axis) {
    axisSum += v * v;
  }
  const float axisLen = std::max(std::sqrt(axisSum), 1e-6f);
  for (float& a : axis) {
    a /= axisLen;
  }

  float minProj = std::numeric_limits<float>::max();
  float maxProj = std::numeric_limits<float>::lowest();
  for (const Texel& px : texels) {
    float proj = 0.0f;
    for (size_t ch = 0; ch != 4; ch++) {
      const float c = static_cast<float>(px[ch]) - mean[ch];
      proj += c * axis[ch];
    }
    minProj = std::min(minProj, proj);
    maxProj = std::max(maxProj, proj);
  }

  for (size_t ch = 0; ch != 4; ch++) {
    outLo[ch] = static_cast<uint8_t>(std::clamp(std::round(mean[ch] + axis[ch] * minProj), 0.0f, 255.0f));
    outHi[ch] = static_cast<uint8_t>(std::clamp(std::round(mean[ch] + axis[ch] * maxProj), 0.0f, 255.0f));
  }
}

void putBits(uint8_t (&block)[16], uint32_t pos, uint32_t value, uint32_t numBits) {
  for (uint32_t i = 0; i != numBits; i++) {
    if ((value >> i) & 1u) {
      block[(pos + i) / 8] |= static_cast<uint8_t>(1u << ((pos + i) % 8));
    }
  }
}

void encodeBc7Mode6Block(const Texel (&texels)[16], uint8_t* out) {
  Texel lo = {};
  Texel hi = {};
  fitPrincipalAxisEndpoints(texels, lo, hi);

  uint64_t bestErr = UINT64_MAX;
  uint8_t bestEp0[4] = {};
  uint8_t bestEp1[4] = {};
  uint8_t bestP0 = 0;
  uint8_t bestP1 = 0;
  uint8_t bestIndices[16] = {};

  for (uint8_t p0 = 0; p0 <= 1; p0++) {
    for (uint8_t p1 = 0; p1 <= 1; p1++) {
      uint8_t ep0[4] = {};
      uint8_t ep1[4] = {};
      uint32_t e0[4] = {};
      uint32_t e1[4] = {};
      for (size_t ch = 0; ch != 4; ch++) {
        const uint8_t q0 = static_cast<uint8_t>(std::clamp((static_cast<int32_t>(lo[ch]) - p0 + 1) >> 1, 0, 127));
        const uint8_t q1 = static_cast<uint8_t>(std::clamp((static_cast<int32_t>(hi[ch]) - p1 + 1) >> 1, 0, 127));
        ep0[ch] = q0;
        ep1[ch] = q1;
        e0[ch] = static_cast<uint32_t>((q0 << 1) | p0);
        e1[ch] = static_cast<uint32_t>((q1 << 1) | p1);
      }

      uint64_t totalErr = 0;
      uint8_t indices[16] = {};
      for (size_t t = 0; t != 16; t++) {
        uint8_t bestW = 0;
        uint32_t bestPxErr = UINT32_MAX;
        for (uint32_t w = 0; w != 16; w++) {
          const uint32_t weight = kBc7Weights4[w];
          const uint32_t invW = 64 - weight;
          uint32_t err = 0;
          for (size_t ch = 0; ch != 4; ch++) {
            const uint32_t interp = (invW * e0[ch] + weight * e1[ch] + 32) >> 6;
            const uint32_t orig = texels[t][ch];
            const uint32_t diff = interp > orig ? interp - orig : orig - interp;
            err += diff * diff;
          }
          if (err < bestPxErr) {
            bestPxErr = err;
            bestW = static_cast<uint8_t>(w);
          }
        }
        indices[t] = bestW;
        totalErr += bestPxErr;
      }

      if (totalErr < bestErr) {
        bestErr = totalErr;
        memcpy(bestEp0, ep0, sizeof(ep0));
        memcpy(bestEp1, ep1, sizeof(ep1));
        bestP0 = p0;
        bestP1 = p1;
        memcpy(bestIndices, indices, sizeof(indices));
      }
    }
  }

  if (bestIndices[0] >= 8) {
    std::swap(bestEp0, bestEp1);
    std::swap(bestP0, bestP1);
    for (uint8_t& idx : bestIndices) {
      idx = static_cast<uint8_t>(15 - idx);
    }
  }

  uint8_t block[16] = {};
  putBits(block, 0, 1u << 6, 7);
  uint32_t pos = 7;
  for (size_t ch = 0; ch != 4; ch++) {
    putBits(block, pos, bestEp0[ch] & 0x7F, 7);
    pos += 7;
    putBits(block, pos, bestEp1[ch] & 0x7F, 7);
    pos += 7;
  }
  putBits(block, pos++, bestP0 & 1, 1);
  putBits(block, pos++, bestP1 & 1, 1);
  putBits(block, pos, bestIndices[0] & 0x07, 3);
  pos += 3;
  for (size_t i = 1; i != 16; i++) {
    putBits(block, pos, bestIndices[i] & 0x0F, 4);
    pos += 4;
  }
  memcpy(out, block, sizeof(block));
}

std::vector<uint8_t> compressRgba8LevelToBc7(uint32_t width, uint32_t height, const std::vector<uint8_t>& rgba) {
  if (!width || !height) {
    return {};
  }
  const uint32_t blocksX = (width + 3) / 4;
  const uint32_t blocksY = (height + 3) / 4;
  std::vector<uint8_t> out(size_t(blocksX) * blocksY * 16);
  size_t offset = 0;
  for (uint32_t by = 0; by != blocksY; by++) {
    for (uint32_t bx = 0; bx != blocksX; bx++) {
      Texel tile[16] = {};
      for (uint32_t ly = 0; ly != 4; ly++) {
        const uint32_t sy = std::min(by * 4 + ly, height - 1);
        for (uint32_t lx = 0; lx != 4; lx++) {
          const uint32_t sx = std::min(bx * 4 + lx, width - 1);
          const size_t base = (size_t(sy) * width + sx) * 4;
          tile[ly * 4 + lx] = Texel{
              base < rgba.size() ? rgba[base] : uint8_t(0),
              base + 1 < rgba.size() ? rgba[base + 1] : uint8_t(0),
              base + 2 < rgba.size() ? rgba[base + 2] : uint8_t(0),
              base + 3 < rgba.size() ? rgba[base + 3] : uint8_t(255),
          };
        }
      }
      encodeBc7Mode6Block(tile, out.data() + offset);
      offset += 16;
    }
  }
  return out;
}

void downsampleRgba8Box(uint32_t srcW,
                        uint32_t srcH,
                        const std::vector<uint8_t>& src,
                        uint32_t& outW,
                        uint32_t& outH,
                        std::vector<uint8_t>& outDst) {
  const uint32_t dstW = std::max(srcW >> 1, 1u);
  const uint32_t dstH = std::max(srcH >> 1, 1u);
  std::vector<uint8_t> dst;
  dst.reserve(size_t(dstW) * dstH * 4);
  auto fetch = [&](uint32_t x, uint32_t y, size_t ch) -> uint32_t {
    const uint32_t cx = std::min(x, srcW ? srcW - 1 : 0);
    const uint32_t cy = std::min(y, srcH ? srcH - 1 : 0);
    const size_t base = (size_t(cy) * srcW + cx) * 4 + ch;
    return base < src.size() ? src[base] : (ch == 3 ? 255u : 0u);
  };
  for (uint32_t y = 0; y != dstH; y++) {
    const uint32_t sy = y * 2;
    for (uint32_t x = 0; x != dstW; x++) {
      const uint32_t sx = x * 2;
      for (size_t ch = 0; ch != 4; ch++) {
        const uint32_t sum = fetch(sx, sy, ch) + fetch(sx + 1, sy, ch) + fetch(sx, sy + 1, ch) + fetch(sx + 1, sy + 1, ch);
        dst.push_back(static_cast<uint8_t>((sum + 2) >> 2));
      }
    }
  }
  outW = dstW;
  outH = dstH;
  outDst = std::move(dst);
}

// std::nullopt when cancelled
std::optional<std::vector<std::vector<uint8_t>>> compressRgba8MipChainToBc7(uint32_t width,
                                                                            uint32_t height,
                                                                            const std::vector<uint8_t>& baseRgba,
                                                                            const std::atomic<bool>& cancelled) {
  if (!width || !height) {
    return std::vector<std::vector<uint8_t>>{};
  }
  const uint32_t levelCount = std::max(lvk::calcNumMipLevels(width, height), 1u);
  std::vector<std::vector<uint8_t>> mipBlocks;
  mipBlocks.reserve(levelCount);
  uint32_t curW = width;
  uint32_t curH = height;
  std::vector<uint8_t> curRgba = baseRgba;
  for (uint32_t lvl = 0; lvl != levelCount; lvl++) {
    if (cancelled.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    mipBlocks.push_back(compressRgba8LevelToBc7(curW, curH, curRgba));
    if (lvl + 1 < levelCount) {
      uint32_t nw = 0;
      uint32_t nh = 0;
      std::vector<uint8_t> next;
      downsampleRgba8Box(curW, curH, curRgba, nw, nh, next);
      curW = nw;
      curH = nh;
      curRgba = std::move(next);
    }
  }
  return mipBlocks;
}

size_t nextMultipleOf16(size_t v) {
  return (v + 15) & ~size_t(15);
}

std::vector<uint8_t> buildBc7Dfd() {
  std::vector<uint8_t> dfd;
  for (const uint32_t v : {44u, 0u, 0x00280002u, 0x00010186u, 0x00000303u, 16u, 0u, 0x007F0000u, 0u, 0u, UINT32_MAX}) {
    writePod(dfd, v);
  }
  return dfd;
}

std::vector<uint8_t> bc7MipsToKtx2(uint32_t width, uint32_t height, const std::vector<std::vector<uint8_t>>& mipBlocks) {
  if (mipBlocks.empty()) {
    return {};
  }
  const uint32_t levelCount = static_cast<uint32_t>(mipBlocks.size());
  const size_t dfdOffset = 80 + size_t(levelCount) * 24;
  const std::vector<uint8_t> dfd = buildBc7Dfd();
  size_t curOffset = nextMultipleOf16(dfdOffset + dfd.size());

  std::vector<std::pair<uint64_t, uint64_t>> levelEntries(levelCount);
  for (size_t lvl = levelCount; lvl-- > 0;) {
    const size_t len = mipBlocks[lvl].size();
    levelEntries[lvl] = {curOffset, len};
    curOffset = nextMultipleOf16(curOffset + len);
  }

  std::vector<uint8_t> ktx2;
  ktx2.reserve(curOffset);
  ktx2.insert(ktx2.end(), kKtx2Magic, kKtx2Magic + sizeof(kKtx2Magic));
  writePod(ktx2, kVkFormatBc7UnormBlock);
  writePod(ktx2, 1u);
  writePod(ktx2, width);
  writePod(ktx2, height);
  writePod(ktx2, 0u);
  writePod(ktx2, 0u);
  writePod(ktx2, 1u);
  writePod(ktx2, levelCount);
  writePod(ktx2, 0u);
  writePod(ktx2, static_cast<uint32_t>(dfdOffset));
  writePod(ktx2, static_cast<uint32_t>(dfd.size()));
  writePod(ktx2, 0u);
  writePod(ktx2, 0u);
  writePod(ktx2, uint64_t(0));
  writePod(ktx2, uint64_t(0));
  for (const std::pair<uint64_t, uint64_t>& entry : levelEntries) {
    writePod(ktx2, entry.first);
    writePod(ktx2, entry.second);
    writePod(ktx2, entry.second);
  }
  ktx2.insert(ktx2.end(), dfd.begin(), dfd.end());
  ktx2.resize(nextMultipleOf16(ktx2.size()), 0);
  for (size_t lvl = levelCount; lvl-- > 0;) {
    ktx2.insert(ktx2.end(), mipBlocks[lvl].begin(), mipBlocks[lvl].end());
    ktx2.resize(nextMultipleOf16(ktx2.size()), 0);
  }
  return ktx2;
}

bool decodeBc7Ktx2Mips(const std::vector<uint8_t>& ktx2,
                       uint32_t& outW,
                       uint32_t& outH,
                       uint32_t& outLevels,
                       std::vector<uint8_t>& outPacked) {
  if (ktx2.size() < 80 || memcmp(ktx2.data(), kKtx2Magic, sizeof(kKtx2Magic))) {
    return false;
  }
  auto readU64 = [&ktx2](size_t off, uint64_t& out) {
    if (off + 8 > ktx2.size()) {
      return false;
    }
    memcpy(&out, ktx2.data() + off, sizeof(out));
    return true;
  };
  if (readU32(ktx2.data() + 12) != kVkFormatBc7UnormBlock) {
    return false;
  }
  const uint32_t width = readU32(ktx2.data() + 20);
  const uint32_t height = readU32(ktx2.data() + 24);
  const uint32_t levelCount = std::max(readU32(ktx2.data() + 40), 1u);
  const uint32_t supercomp = readU32(ktx2.data() + 44);
  if (!width || !height || supercomp || levelCount > lvk::calcNumMipLevels(width, height)) {
    return false;
  }
  std::vector<std::pair<size_t, size_t>> ranges;
  size_t totalLen = 0;
  for (uint32_t lvl = 0; lvl != levelCount; lvl++) {
    const size_t entryOff = 80 + size_t(lvl) * 24;
    uint64_t byteOff = 0;
    uint64_t byteLen = 0;
    if (!readU64(entryOff, byteOff) || !readU64(entryOff + 8, byteLen)) {
      return false;
    }
    const uint32_t mw = std::max(width >> std::min(lvl, 31u), 1u);
    const uint32_t mh = std::max(height >> std::min(lvl, 31u), 1u);
    const size_t expectedLen = size_t((mw + 3) / 4) * ((mh + 3) / 4) * 16;
    if (byteLen != expectedLen || byteOff + byteLen > ktx2.size()) {
      return false;
    }
    ranges.emplace_back(byteOff, byteLen);
    totalLen += byteLen;
  }
  std::vector<uint8_t> packed;
  packed.reserve(totalLen);
  for (const std::pair<size_t, size_t>& r : ranges) {
    packed.insert(packed.end(), ktx2.begin() + r.first, ktx2.begin() + r.first + r.second);
  }
  outW = width;
  outH = height;
  outLevels = levelCount;
  outPacked = std::move(packed);
  return true;
}

bool hasTransparentTexels(const std::vector<uint8_t>& pixels, size_t channels) {
  const size_t stride = std::max<size_t>(channels, 1);
  for (size_t i = 0; i + stride <= pixels.size(); i += stride) {
    if (pixels[i + stride - 1] < 250) {
      return true;
    }
  }
  return false;
}

std::filesystem::path compressedKtx2Path(const std::filesystem::path& contentRoot, const std::filesystem::path& fullPath) {
  const std::filesystem::path root = contentRoot.lexically_normal();
  const std::filesystem::path rel = fullPath.lexically_relative(root);
  const bool isUnderRoot = !rel.empty() && rel.native()[0] != '.';
  std::string sanitized = (isUnderRoot ? rel : fullPath).string();
  for (char& c : sanitized) {
    if (c == ':' || c == '.' || c == '/' || c == '\\') {
      c = '_';
    }
  }
  return root / (sanitized + ".ktx2");
}

std::filesystem::path transparencyPath(std::filesystem::path ktx2Path) {
  return ktx2Path.replace_extension("alpha");
}

} // namespace

// ContentRoot

std::filesystem::path ContentRoot::path() const {
  return std::filesystem::path(root);
}

std::filesystem::path ContentRoot::path(const std::string& relPath) const {
  return std::filesystem::path(root) / relPath;
}

std::vector<uint8_t> ContentRoot::read(const std::filesystem::path& path) const {
  FILE* file = fopen(path.string().c_str(), "rb");
  if (!file) {
    return loadFile ? loadFile(path.string().c_str()) : std::vector<uint8_t>{};
  }
  std::vector<uint8_t> data;
  if (!fseek(file, 0, SEEK_END)) {
    const long size = ftell(file);
    if (size > 0 && !fseek(file, 0, SEEK_SET)) {
      data.resize(static_cast<size_t>(size));
      if (fread(data.data(), 1, data.size(), file) != data.size()) {
        data.clear();
      }
    }
  }
  fclose(file);
  return data;
}

bool ContentRoot::isFile(const std::filesystem::path& path) const {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    return true;
  }
  return loadFile && !loadFile(path.string().c_str()).empty();
}

// free functions

uint16_t packOctahedral16(const glm::vec3& n) {
  const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
  if (l1 <= 1e-12f) {
    return packSnorm2x8(0.0f, 0.0f);
  }
  const float ox = n.x / l1;
  const float oy = n.y / l1;
  const float oz = n.z / l1;
  if (oz >= 0.0f) {
    return packSnorm2x8(ox, oy);
  }
  const float sx = ox >= 0.0f ? 1.0f : -1.0f;
  const float sy = oy >= 0.0f ? 1.0f : -1.0f;
  return packSnorm2x8((1.0f - std::abs(oy)) * sx, (1.0f - std::abs(ox)) * sy);
}

uint32_t packHalf2x16(const glm::vec2& v) {
  return uint32_t(f32ToF16Bits(v.x)) | (uint32_t(f32ToF16Bits(v.y)) << 16);
}

std::filesystem::path resolveCaseInsensitive(const std::filesystem::path& path) {
  std::filesystem::path normalized;
  for (const std::filesystem::path& comp : path) {
    const std::string s = comp.string();
    if (s == "..") {
      if (normalized.has_relative_path()) {
        normalized = normalized.parent_path();
      }
    } else if (s != "." && !s.empty()) {
      normalized /= comp;
    }
  }
  std::error_code ec;
  if (std::filesystem::exists(normalized, ec)) {
    return normalized;
  }

  std::filesystem::path built;
  for (const std::filesystem::path& comp : normalized) {
    if (comp.has_root_name() || comp.has_root_directory()) {
      built /= comp;
      continue;
    }
    const std::filesystem::path direct = built / comp;
    if (std::filesystem::exists(direct, ec)) {
      built = direct;
      continue;
    }
    const std::string targetLower = toLowerAscii(comp.string());
    std::optional<std::filesystem::path> matched;
    for (std::filesystem::directory_iterator it(built.empty() ? std::filesystem::path(".") : built, ec), end; !ec && it != end;
         it.increment(ec)) {
      if (toLowerAscii(it->path().filename().string()) == targetLower) {
        matched = built / it->path().filename();
        break;
      }
    }
    built = matched ? *matched : direct;
  }
  return built;
}

std::vector<std::array<size_t, 3>> triangulateObjFace(const std::vector<std::string>& tokens, const size_t lens[3]) {
  std::vector<std::array<size_t, 3>> corners;
  for (const std::string& tok : tokens) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
      const size_t slash = tok.find('/', start);
      parts.push_back(tok.substr(start, slash == std::string::npos ? std::string::npos : slash - start));
      if (slash == std::string::npos) {
        break;
      }
      start = slash + 1;
    }
    auto optional = [&parts](size_t i, size_t len) -> std::optional<size_t> {
      if (i >= parts.size() || parts[i].empty()) {
        return std::nullopt;
      }
      return resolveObj1Based(parts[i], len);
    };
    const std::optional<size_t> pi = optional(0, lens[0]);
    if (!pi) {
      continue;
    }
    corners.push_back({*pi, optional(1, lens[1]).value_or(0), optional(2, lens[2]).value_or(0)});
  }
  std::vector<std::array<size_t, 3>> out;
  for (size_t i = 1; i + 1 < corners.size(); i++) {
    out.push_back(corners[0]);
    out.push_back(corners[i]);
    out.push_back(corners[i + 1]);
  }
  return out;
}

bool loadObjSoup(const ContentRoot& content,
                 const char* modelRelPath,
                 std::vector<BistroVertex>& outVertices,
                 std::vector<CachedMaterial>& outMaterials) {
  const std::filesystem::path objPath = resolveCaseInsensitive(content.path(modelRelPath));
  const std::vector<uint8_t> objBytes = content.read(objPath);
  if (objBytes.empty()) {
    LLOGW("Cannot load the Bistro model `%s`; run `deploy_content.py` first\n", objPath.string().c_str());
    return false;
  }
  const std::filesystem::path objDir = objPath.has_parent_path() ? objPath.parent_path() : content.path();
  std::vector<CachedMaterial> materials;
  parseBistroObjAndMtl(content, objBytes, objDir, outVertices, materials);
  dropMissingEmissionMaps(materials, objDir, content);
  outMaterials = std::move(materials);
  return true;
}

void prefixTexturePaths(std::vector<CachedMaterial>& materials, const char* prefix) {
  for (CachedMaterial& mtl : materials) {
    for (std::string* name :
         {&mtl.ambientTexname, &mtl.diffuseTexname, &mtl.alphaTexname, &mtl.specularTexname, &mtl.normalTexname, &mtl.emissiveTexname}) {
      if (!name->empty()) {
        *name = prefix + *name;
      }
    }
  }
}

void dropMissingEmissionMaps(std::vector<CachedMaterial>& materials, const std::filesystem::path& baseDir, const ContentRoot& content) {
  for (CachedMaterial& mtl : materials) {
    if (!mtl.emissiveTexname.empty() && !content.isFile(resolveCaseInsensitive(baseDir / mtl.emissiveTexname))) {
      mtl.emissiveTexname.clear();
    }
  }
}

// BistroScene

bool BistroScene::loadOrCache(const ContentRoot& content, const char* cacheFileName, const char* modelRelPath, BistroScene& outScene) {
  const std::filesystem::path cachePath = content.path(cacheFileName);
  if (loadFromCache(content, cachePath, outScene)) {
    return true;
  }
  LLOGL("Loading `%s` (first run builds `%s`)...\n", modelRelPath, cachePath.string().c_str());
  std::vector<BistroVertex> rawVertices;
  std::vector<CachedMaterial> cachedMaterials;
  if (!loadObjSoup(content, modelRelPath, rawVertices, cachedMaterials)) {
    return false;
  }
  outScene = fromTriangleSoup(cachePath, rawVertices, std::move(cachedMaterials));
  return true;
}

bool BistroScene::loadOrBuild(const ContentRoot& content, const char* cacheFileName, const BuildSceneFn& build, BistroScene& outScene) {
  const std::filesystem::path cachePath = content.path(cacheFileName);
  if (loadFromCache(content, cachePath, outScene)) {
    return true;
  }
  LLOGL("Building `%s` on the first run...\n", cachePath.string().c_str());
  std::vector<BistroVertex> rawVertices;
  std::vector<CachedMaterial> cachedMaterials;
  if (!build(content, rawVertices, cachedMaterials)) {
    return false;
  }
  outScene = fromTriangleSoup(cachePath, rawVertices, std::move(cachedMaterials));
  return true;
}

std::vector<GpuMaterial> BistroScene::initialGpuMaterialsZero() const {
  std::vector<GpuMaterial> out;
  out.reserve(cachedMaterials.size());
  for (const CachedMaterial& mtl : cachedMaterials) {
    out.push_back(GpuMaterial{
        .ambient = {mtl.ambient.x, mtl.ambient.y, mtl.ambient.z, 1.0f},
        .diffuse = {mtl.diffuse.x, mtl.diffuse.y, mtl.diffuse.z, 1.0f},
    });
  }
  return out;
}

// BLAS chunks

lvk::AccelStructDesc BlasChunks::desc(uint32_t first, uint32_t count) const {
  const bool hasMicromap = micromap.valid();
  return lvk::AccelStructDesc{
      .type = lvk::AccelStructType_BLAS,
      .geometryType = lvk::AccelStructGeomType_Triangles,
      .geometryFlags =
          static_cast<uint8_t>(opaque ? lvk::AccelStructGeometryFlagBits_Opaque : lvk::AccelStructGeometryFlagBits_NoDuplicateAnyHit),
      .vertexFormat = lvk::VertexFormat_Float3,
      .vertexBuffer = vertexBuffer,
      .vertexStride = sizeof(BistroVertex),
      .numVertices = numVertices,
      .indexFormat = lvk::IndexFormat_UI32,
      .indexBuffer = indexBuffer,
      .micromap = hasMicromap ? micromap : lvk::AccelStructHandle{},
      .micromapIndexBuffer = hasMicromap ? micromapIndices : lvk::BufferHandle{},
      .micromapIndexFormat = lvk::IndexFormat_UI32,
      .micromapIndexOffset = hasMicromap ? first * uint32_t(sizeof(int32_t)) : 0u,
      .micromapUsageCounts = hasMicromap ? micromapUsages : nullptr,
      .micromapNumUsageCounts = hasMicromap ? micromapNumUsages : 0u,
      .buildRange = {.primitiveCount = count, .primitiveOffset = first > UINT32_MAX / 12 ? UINT32_MAX : first * 12},
      .buildFlags = lvk::AccelStructBuildFlagBits_PreferFastTrace,
      .debugName = debugName,
  };
}

bool blasChunkRanges(lvk::IContext* ctx, const BlasChunks& chunks, std::vector<std::pair<uint32_t, uint32_t>>& outRanges) {
  outRanges.clear();
  const uint32_t begin = chunks.firstTriangle;
  if (chunks.numTriangles > UINT32_MAX - begin) {
    LLOGW("BLAS triangle range overflows\n");
    return false;
  }
  const uint32_t end = begin + chunks.numTriangles;
  if (begin == end) {
    return true;
  }
  lvk::Result result;
  const lvk::AccelStructSizes sizes = ctx->getAccelStructSizes(chunks.desc(begin, end - begin), &result);
  if (!result.isOk()) {
    LLOGW("Cannot query the BLAS sizes: %s\n", result.message);
    return false;
  }
  const uint64_t maxStorageBufferSize = std::max<uint64_t>(ctx->getMaxStorageBufferRange(), 1);
  const uint64_t numBlas64 =
      1 + std::max(sizes.buildScratchSize / maxStorageBufferSize, sizes.accelerationStructureSize / maxStorageBufferSize);
  if (numBlas64 > UINT32_MAX) {
    LLOGW("BLAS chunk count overflows\n");
    return false;
  }
  const uint32_t numBlas = std::max(static_cast<uint32_t>(numBlas64), 1u);
  const uint32_t primitiveCount = std::max(divUp(end - begin, numBlas), 1u);
  for (uint32_t first = begin; first < end;) {
    if (first > kMaxInstanceCustomIndex) {
      LLOGW("A BLAS chunk starts past the 24-bit instance custom index\n");
      return false;
    }
    const uint32_t count = std::min(primitiveCount, end - first);
    outRanges.emplace_back(first, count);
    first += count;
  }
  return true;
}

bool createBlasChunks(lvk::IContext* ctx,
                      const BlasChunks& chunks,
                      std::vector<lvk::Holder<lvk::AccelStructHandle>>& blases,
                      std::vector<lvk::AccelStructInstance>& instances) {
  const float s = chunks.sceneScale;
  const lvk::mat3x4 transform = {{
      {s, 0.0f, 0.0f, 0.0f},
      {0.0f, s, 0.0f, 0.0f},
      {0.0f, 0.0f, s, 0.0f},
  }};
  std::vector<std::pair<uint32_t, uint32_t>> ranges;
  if (!blasChunkRanges(ctx, chunks, ranges)) {
    return false;
  }
  for (const std::pair<uint32_t, uint32_t>& range : ranges) {
    lvk::Holder<lvk::AccelStructHandle> handle = ctx->createAccelerationStructure(chunks.desc(range.first, range.second));
    if (!handle.valid()) {
      LLOGW("Cannot create the BLAS `%s`\n", chunks.debugName);
      return false;
    }
    instances.push_back(lvk::AccelStructInstance{
        .transform = transform,
        .instanceCustomIndex = range.first,
        .mask = 0xff,
        .instanceShaderBindingTableRecordOffset = 0,
        .flags = lvk::AccelStructInstanceFlagBits_TriangleFacingCullDisable,
        .accelerationStructureReference = ctx->gpuAddress(handle),
    });
    blases.push_back(std::move(handle));
  }
  return true;
}

// MaterialTextureStreamer

struct MaterialTextureStreamer::DecodedImage {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 0;
  std::shared_ptr<const std::vector<uint8_t>> pixels;
  uint32_t mipLevels = 1;
  bool isBc7 = false;
  bool hasTransparentTexels = false;
  std::string debugName;
};

struct MaterialTextureStreamer::LoadedMaterial {
  size_t idx = 0;
  std::optional<DecodedImage> ambient;
  std::optional<DecodedImage> diffuse;
  std::optional<DecodedImage> alpha;
  std::optional<DecodedImage> specular;
  std::optional<DecodedImage> normal;
  std::optional<DecodedImage> emissive;

  bool hasTransparentTexels() const {
    return (diffuse && diffuse->hasTransparentTexels) || (alpha && alpha->hasTransparentTexels);
  }
};

struct MaterialTextureStreamer::Shared {
  std::vector<CachedMaterial> materials;
  ContentRoot content;
  std::filesystem::path contentRoot;
  std::filesystem::path baseDir;
  bool enableBc7 = false;
  bool loadMaterialMaps = false;
  std::atomic<bool> shouldExit = false;
  std::atomic<uint32_t> remaining = 0;
  std::atomic<uint32_t> nextIndex = 0;
  std::mutex queueMutex;
  std::vector<LoadedMaterial> loadedQueue;
  std::mutex cacheMutex;
  std::unordered_map<std::string, std::optional<DecodedImage>> imagesCache;
};

namespace {

using DecodedImage = MaterialTextureStreamer::DecodedImage;
using Shared = MaterialTextureStreamer::Shared;

// decodes like the Rust `image` crate: flipped vertically, 16-bit channels rounded to 8 bits, luma with Rec. 709 integer weights
bool decodePixels(const std::vector<uint8_t>& bytes, uint32_t channels, uint32_t& outW, uint32_t& outH, std::vector<uint8_t>& outPixels) {
  int w = 0;
  int h = 0;
  int comp = 0;
  if (bytes.empty() || !stbi_info_from_memory(bytes.data(), (int)bytes.size(), &w, &h, &comp)) {
    return false;
  }
  const bool hasAlpha = comp == 2 || comp == 4;
  std::vector<uint8_t> rgba;
  if (stbi_is_16_bit_from_memory(bytes.data(), (int)bytes.size())) {
    stbi_us* pixels = stbi_load_16_from_memory(bytes.data(), (int)bytes.size(), &w, &h, &comp, 4);
    if (!pixels) {
      return false;
    }
    rgba.resize(size_t(w) * h * 4);
    for (size_t i = 0; i != rgba.size(); i++) {
      rgba[i] = static_cast<uint8_t>((uint32_t(pixels[i]) + 128) / 257);
    }
    stbi_image_free(pixels);
  } else {
    stbi_uc* pixels = stbi_load_from_memory(bytes.data(), (int)bytes.size(), &w, &h, &comp, 4);
    if (!pixels) {
      return false;
    }
    rgba.assign(pixels, pixels + size_t(w) * h * 4);
    stbi_image_free(pixels);
  }
  if (w <= 0 || h <= 0) {
    return false;
  }
  // flip vertically
  const size_t rowBytes = size_t(w) * 4;
  for (int y = 0; y < h / 2; y++) {
    std::swap_ranges(rgba.begin() + y * rowBytes, rgba.begin() + (y + 1) * rowBytes, rgba.begin() + (h - 1 - y) * rowBytes);
  }
  const size_t numPixels = size_t(w) * h;
  if (channels == 1) {
    outPixels.resize(numPixels);
    for (size_t i = 0; i != numPixels; i++) {
      const uint8_t* px = &rgba[i * 4];
      outPixels[i] = hasAlpha ? px[3] : static_cast<uint8_t>((2126u * px[0] + 7152u * px[1] + 722u * px[2]) / 10000u);
    }
  } else {
    outPixels = std::move(rgba);
  }
  outW = static_cast<uint32_t>(w);
  outH = static_cast<uint32_t>(h);
  return true;
}

std::optional<DecodedImage> loadImage(const Shared& env,
                                      const std::filesystem::path& fullPath,
                                      const std::string& key,
                                      uint32_t channels,
                                      bool useBc7) {
  if (useBc7) {
    const std::filesystem::path ktx2Path = compressedKtx2Path(env.contentRoot, fullPath);
    const std::vector<uint8_t> existing = env.content.read(ktx2Path);
    const std::vector<uint8_t> flag = env.content.read(transparencyPath(ktx2Path));
    uint32_t w = 0;
    uint32_t h = 0;
    uint32_t levels = 0;
    std::vector<uint8_t> packed;
    if (!existing.empty() && !flag.empty() && decodeBc7Ktx2Mips(existing, w, h, levels, packed)) {
      return DecodedImage{
          .width = w,
          .height = h,
          .channels = 4,
          .pixels = std::make_shared<const std::vector<uint8_t>>(std::move(packed)),
          .mipLevels = levels,
          .isBc7 = true,
          .hasTransparentTexels = flag[0] == '1',
          .debugName = key,
      };
    }
  }

  uint32_t w = 0;
  uint32_t h = 0;
  std::vector<uint8_t> raw;
  if (!decodePixels(env.content.read(fullPath), channels, w, h, raw) || !w || !h || raw.empty()) {
    return std::nullopt;
  }
  const bool transparent = hasTransparentTexels(raw, channels);

  if (useBc7) {
    std::optional<std::vector<std::vector<uint8_t>>> mips = compressRgba8MipChainToBc7(w, h, raw, env.shouldExit);
    if (!mips) {
      return std::nullopt;
    }
    const std::filesystem::path ktx2Path = compressedKtx2Path(env.contentRoot, fullPath);
    const std::vector<uint8_t> ktx2 = bc7MipsToKtx2(w, h, *mips);
    (void)writeFile(ktx2Path, ktx2.data(), ktx2.size());
    (void)writeFile(transparencyPath(ktx2Path), transparent ? "1" : "0", 1);
    std::vector<uint8_t> packed;
    for (const std::vector<uint8_t>& mip : *mips) {
      packed.insert(packed.end(), mip.begin(), mip.end());
    }
    return DecodedImage{
        .width = w,
        .height = h,
        .channels = 4,
        .pixels = std::make_shared<const std::vector<uint8_t>>(std::move(packed)),
        .mipLevels = static_cast<uint32_t>(mips->size()),
        .isBc7 = true,
        .hasTransparentTexels = transparent,
        .debugName = key,
    };
  }

  return DecodedImage{
      .width = w,
      .height = h,
      .channels = channels,
      .pixels = std::make_shared<const std::vector<uint8_t>>(std::move(raw)),
      .mipLevels = 1,
      .isBc7 = false,
      .hasTransparentTexels = transparent,
      .debugName = key,
  };
}

std::optional<DecodedImage> decodeCachedImage(Shared& env, const std::string& relName, uint32_t channels) {
  if (relName.empty()) {
    return std::nullopt;
  }
  const std::filesystem::path candidate(relName);
  const std::filesystem::path joined = candidate.is_absolute() ? candidate : env.baseDir / candidate;
  const std::filesystem::path fullPath = resolveCaseInsensitive(joined);
  const std::string key = fullPath.string() + " (" + std::to_string(channels) + ")";
  {
    std::lock_guard lock(env.cacheMutex);
    const std::unordered_map<std::string, std::optional<DecodedImage>>::const_iterator it = env.imagesCache.find(key);
    if (it != env.imagesCache.end()) {
      return it->second;
    }
  }
  std::optional<DecodedImage> decoded = loadImage(env, fullPath, key, channels, env.enableBc7 && channels == 4);
  {
    std::lock_guard lock(env.cacheMutex);
    env.imagesCache[key] = decoded;
  }
  return decoded;
}

void workerLoop(const std::shared_ptr<Shared>& shared) {
  Shared& env = *shared;
  while (!env.shouldExit.load(std::memory_order_acquire)) {
    const size_t idx = env.nextIndex.fetch_add(1, std::memory_order_relaxed);
    if (idx >= env.materials.size()) {
      break;
    }
    const CachedMaterial& cm = env.materials[idx];
    MaterialTextureStreamer::LoadedMaterial loaded = {.idx = idx};
    loaded.ambient = decodeCachedImage(env, cm.ambientTexname, 4);
    if (env.shouldExit.load(std::memory_order_acquire)) {
      env.remaining.fetch_sub(1, std::memory_order_release);
      break;
    }
    loaded.diffuse = decodeCachedImage(env, cm.diffuseTexname, 4);
    if (env.shouldExit.load(std::memory_order_acquire)) {
      env.remaining.fetch_sub(1, std::memory_order_release);
      break;
    }
    loaded.alpha = decodeCachedImage(env, cm.alphaTexname, 1);
    if (env.loadMaterialMaps) {
      loaded.specular = decodeCachedImage(env, cm.specularTexname, 4);
      loaded.normal = decodeCachedImage(env, cm.normalTexname, 4);
      loaded.emissive = decodeCachedImage(env, cm.emissiveTexname, 4);
    }
    std::lock_guard lock(env.queueMutex);
    env.loadedQueue.push_back(std::move(loaded));
  }
}

bool envFlag(const char* name, bool defaultValue) {
  const char* value = getenv(name);
  if (!value) {
    return defaultValue;
  }
  if (!strcmp(value, "1") || !strcmp(value, "true") || !strcmp(value, "TRUE")) {
    return true;
  }
  if (!strcmp(value, "0") || !strcmp(value, "false") || !strcmp(value, "FALSE")) {
    return false;
  }
  return defaultValue;
}

} // namespace

MaterialTextureStreamer::~MaterialTextureStreamer() {
  cancel();
}

MaterialTextureStreamer& MaterialTextureStreamer::operator=(MaterialTextureStreamer&& other) {
  if (this != &other) {
    cancel();
    dummyWhite_ = std::move(other.dummyWhite_);
    texturesCache_ = std::move(other.texturesCache_);
    textureDimensions_ = std::move(other.textureDimensions_);
    materials_ = std::move(other.materials_);
    materialsAlphaTested_ = std::move(other.materialsAlphaTested_);
    totalMaterials_ = other.totalMaterials_;
    shared_ = std::move(other.shared_);
    workers_ = std::move(other.workers_);
    syncAll_ = other.syncAll_;
  }
  return *this;
}

bool MaterialTextureStreamer::start(lvk::IContext* ctx,
                                    const std::vector<CachedMaterial>& cachedMaterials,
                                    const ContentRoot& content,
                                    const char* pathPrefix,
                                    bool loadMaterialMaps) {
  cancel();

  const uint32_t whitePixel = 0xFFFFFFFF;
  dummyWhite_ = ctx->createTexture({
      .format = lvk::Format_RGBA_UN8,
      .dimensions = {1, 1},
      .usage = lvk::TextureUsageBits_Sampled,
      .data = &whitePixel,
      .debugName = "Texture: 1x1 white",
  });
  if (!dummyWhite_.valid()) {
    LLOGW("Cannot create the 1x1 white texture\n");
    return false;
  }
  const uint32_t whiteIdx = dummyWhite_.index();

  materials_.clear();
  materials_.reserve(cachedMaterials.size());
  for (const CachedMaterial& mtl : cachedMaterials) {
    materials_.push_back(GpuMaterial{
        .ambient = {mtl.ambient.x, mtl.ambient.y, mtl.ambient.z, 1.0f},
        .diffuse = {mtl.diffuse.x, mtl.diffuse.y, mtl.diffuse.z, 1.0f},
        .texAmbient = whiteIdx,
        .texDiffuse = whiteIdx,
    });
  }
  materialsAlphaTested_.assign(materials_.size(), false);
  texturesCache_.clear();
  textureDimensions_.clear();
  totalMaterials_ = cachedMaterials.size();

#if defined(__APPLE__) || defined(ANDROID)
  const bool defaultBc7 = false;
#else
  const bool defaultBc7 = true;
#endif // __APPLE__ || ANDROID
  const bool wantBc7 = envFlag("NPT_BISTRO_BC7", defaultBc7);

  shared_ = std::make_shared<Shared>();
  shared_->materials = cachedMaterials;
  shared_->content = content;
  shared_->contentRoot = content.path();
  shared_->baseDir = content.path(pathPrefix);
  shared_->enableBc7 = wantBc7 && ctx->supportsTextureFormat(lvk::Format_BC7_RGBA, lvk::TextureUsageBits_Sampled);
  shared_->loadMaterialMaps = loadMaterialMaps;
  shared_->remaining = static_cast<uint32_t>(totalMaterials_);
  shared_->loadedQueue.reserve(totalMaterials_);

  const uint32_t hardwareThreads = std::thread::hardware_concurrency();
  const uint32_t numThreads = hardwareThreads ? std::clamp(hardwareThreads / 2, 2u, 8u) : 4u;
  workers_.reserve(numThreads);
  for (uint32_t i = 0; i != numThreads; i++) {
    workers_.emplace_back([shared = shared_]() { workerLoop(shared); });
  }

  syncAll_ = getenv("NPT_SYNC_TEXTURES") != nullptr;
  return true;
}

lvk::TextureHandle MaterialTextureStreamer::textureHandleByIndex(uint32_t index) const {
  if (dummyWhite_.index() == index) {
    return dummyWhite_;
  }
  for (const std::pair<const std::string, lvk::Holder<lvk::TextureHandle>>& tex : texturesCache_) {
    if (tex.second.index() == index) {
      return tex.second;
    }
  }
  return {};
}

uint32_t MaterialTextureStreamer::numRemaining() const {
  return shared_ ? shared_->remaining.load(std::memory_order_acquire) : 0;
}

std::optional<bool> MaterialTextureStreamer::processLoadedTextures(lvk::IContext* ctx, lvk::BufferHandle materialsBuffer) {
  if (!shared_) {
    return false;
  }
  if (syncAll_) {
    for (std::thread& worker : workers_) {
      worker.join();
    }
    workers_.clear();
    std::vector<LoadedMaterial> batch;
    {
      std::lock_guard lock(shared_->queueMutex);
      if (shared_->loadedQueue.empty()) {
        return false;
      }
      batch = std::move(shared_->loadedQueue);
      shared_->loadedQueue.clear();
    }
    std::stable_sort(batch.begin(), batch.end(), [](const LoadedMaterial& a, const LoadedMaterial& b) { return a.idx < b.idx; });
    shared_->remaining.fetch_sub(static_cast<uint32_t>(batch.size()), std::memory_order_release);
    for (const LoadedMaterial& popped : batch) {
      if (!applyLoadedMaterial(ctx, popped)) {
        return std::nullopt;
      }
    }
    if (!ctx->upload(materialsBuffer, materials_.data(), materials_.size() * sizeof(GpuMaterial)).isOk()) {
      return std::nullopt;
    }
    return true;
  }

  LoadedMaterial popped;
  {
    std::lock_guard lock(shared_->queueMutex);
    if (shared_->loadedQueue.empty()) {
      return false;
    }
    popped = std::move(shared_->loadedQueue.back());
    shared_->loadedQueue.pop_back();
    shared_->remaining.fetch_sub(1, std::memory_order_release);
  }
  if (!applyLoadedMaterial(ctx, popped)) {
    return std::nullopt;
  }
  if (!ctx->upload(materialsBuffer, materials_.data(), materials_.size() * sizeof(GpuMaterial)).isOk()) {
    return std::nullopt;
  }
  return true;
}

bool MaterialTextureStreamer::applyLoadedMaterial(lvk::IContext* ctx, const LoadedMaterial& loaded) {
  if (loaded.idx < materialsAlphaTested_.size()) {
    materialsAlphaTested_[loaded.idx] = loaded.hasTransparentTexels();
  }
  const bool hasMaps = loaded.ambient || loaded.diffuse || loaded.specular || loaded.normal || loaded.emissive;
  if (!hasMaps) {
    if (loaded.idx < materials_.size()) {
      materials_[loaded.idx].texDiffuse = 0;
    }
    return true;
  }
  uint32_t texAmbient = 0;
  uint32_t texDiffuse = 0;
  uint32_t texAlpha = 0;
  uint32_t texSpecular = 0;
  uint32_t texNormal = 0;
  uint32_t texEmissive = 0;
  if (!getOrUploadTexture(ctx, loaded.ambient, texAmbient) || !getOrUploadTexture(ctx, loaded.diffuse, texDiffuse) ||
      !getOrUploadTexture(ctx, loaded.alpha, texAlpha) || !getOrUploadTexture(ctx, loaded.specular, texSpecular) ||
      !getOrUploadTexture(ctx, loaded.normal, texNormal) || !getOrUploadTexture(ctx, loaded.emissive, texEmissive)) {
    return false;
  }
  auto logSize = [this](uint32_t idx) -> uint32_t {
    const std::unordered_map<uint32_t, lvk::Dimensions>::const_iterator it = textureDimensions_.find(idx);
    if (it == textureDimensions_.end()) {
      return 0;
    }
    const double halfLog = 0.5 * std::log2(double(std::max(it->second.width, 1u)) * double(std::max(it->second.height, 1u)));
    return static_cast<uint32_t>(std::clamp(std::round(halfLog * 16.0), 0.0, 255.0));
  };
  const uint32_t textureLogSizes =
      logSize(texDiffuse) | (logSize(texNormal) << 8) | (logSize(texSpecular) << 16) | (logSize(texEmissive) << 24);
  if (loaded.idx < materials_.size()) {
    GpuMaterial& dst = materials_[loaded.idx];
    dst.textureLogSizes = textureLogSizes;
    dst.texEmissive = texEmissive;
    dst.texAmbient = texAmbient;
    dst.texDiffuse = texDiffuse;
    dst.texAlpha = texAlpha;
    dst.texSpecular = texSpecular;
    dst.texNormal = texNormal;
  }
  return true;
}

bool MaterialTextureStreamer::getOrUploadTexture(lvk::IContext* ctx, const std::optional<DecodedImage>& img, uint32_t& outIndex) {
  outIndex = 0;
  if (!img) {
    return true;
  }
  const std::unordered_map<std::string, lvk::Holder<lvk::TextureHandle>>::const_iterator it = texturesCache_.find(img->debugName);
  if (it != texturesCache_.end()) {
    outIndex = it->second.index();
    return true;
  }
  const bool isR8 = !img->isBc7 && img->channels == 1;
  const lvk::Format format = img->isBc7 ? lvk::Format_BC7_RGBA : (isR8 ? lvk::Format_R_UN8 : lvk::Format_RGBA_UN8);
  lvk::Holder<lvk::TextureHandle> tex = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = format,
      .dimensions = {img->width, img->height},
      .usage = lvk::TextureUsageBits_Sampled,
      .numMipLevels = img->isBc7 ? img->mipLevels : lvk::calcNumMipLevels(img->width, img->height),
      .components = isR8 ? lvk::ComponentMapping{lvk::Swizzle_R, lvk::Swizzle_R, lvk::Swizzle_R, lvk::Swizzle_R} : lvk::ComponentMapping{},
      .data = img->pixels->data(),
      .dataNumMipLevels = img->isBc7 ? img->mipLevels : 1u,
      .generateMipmaps = !img->isBc7,
      .debugName = img->debugName.c_str(),
  });
  if (!tex.valid()) {
    LLOGW("Cannot create the texture `%s`\n", img->debugName.c_str());
    return false;
  }
  outIndex = tex.index();
  textureDimensions_[outIndex] = lvk::Dimensions{img->width, img->height, 1};
  texturesCache_[img->debugName] = std::move(tex);
  return true;
}

void MaterialTextureStreamer::drawLoadingProgress() const {
  const uint32_t rem = numRemaining();
  if (!rem || !totalMaterials_) {
    return;
  }
  const float progress = std::clamp(1.0f - float(rem) / float(totalMaterials_), 0.0f, 1.0f);
  const ImVec2 size(std::max(ImGui::GetIO().DisplaySize.x, 1.0f), 32.0f);
  ImDrawList* drawList = ImGui::GetBackgroundDrawList();
  drawList->AddRectFilled(ImVec2(0, 0), size, IM_COL32(32, 36, 44, 210));
  drawList->AddRectFilled(ImVec2(0, 0), ImVec2(size.x * progress, size.y), IM_COL32(210, 150, 36, 230));
  char text[64] = {};
  snprintf(text, sizeof(text), "Loading textures... %.0f%%", progress * 100.0f);
  const ImVec2 textSize = ImGui::CalcTextSize(text);
  drawList->AddText(ImVec2(0.5f * (size.x - textSize.x), 0.5f * (size.y - textSize.y)), IM_COL32_WHITE, text);
}

void MaterialTextureStreamer::cancel() {
  if (shared_) {
    shared_->shouldExit.store(true, std::memory_order_release);
  }
  for (std::thread& worker : workers_) {
    worker.join();
  }
  workers_.clear();
}

} // namespace npt
