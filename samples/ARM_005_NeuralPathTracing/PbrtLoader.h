/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "BistroScene.h"

// a pbrt-v4 scene reader for the subset that the pbrt-v4 Bistro scenes use (`Texture`, `MakeNamedMaterial`, `AttributeBegin/End`,
// `Transform`, `NamedMaterial`, `AreaLightSource`, `Shape "plymesh"/"trianglemesh"`)
namespace npt::pbrt {

constexpr double kPbrtToSceneUnits = 62.5;
constexpr glm::vec3 kBrassF0 = glm::vec3(0.910f, 0.778f, 0.423f);

// a parameter value is either a list of numbers or a list of strings
struct Param {
  std::string name;
  bool isText = false;
  std::vector<double> numbers;
  std::vector<std::string> texts;
};

struct Params {
  std::vector<Param> params;

  [[nodiscard]] const Param* get(const std::string& name) const;
  [[nodiscard]] const std::string* text(const std::string& name) const;
  [[nodiscard]] const std::vector<double>* numbers(const std::string& name) const;
  [[nodiscard]] bool number(const std::string& name, double& outValue) const;
};

struct PbrtMaterial {
  std::string kind;
  Params params;
};

struct PbrtMaterials {
  std::unordered_map<std::string, std::string> textures;
  std::unordered_map<std::string, PbrtMaterial> materials;
};

struct Mesh {
  std::vector<glm::dvec3> positions;
  std::vector<glm::dvec3> normals;
  std::vector<glm::dvec2> uvs;
  std::vector<uint32_t> indices;
};

[[nodiscard]] bool parseMaterials(const std::string& text, PbrtMaterials& outMaterials);
// binary little endian PLY; faces are fan-triangulated
[[nodiscard]] bool parsePly(const std::vector<uint8_t>& bytes, Mesh& outMesh);
// a triangle soup (3 vertices per triangle) in scene units (`kPbrtToSceneUnits`); material 0 is a default material
[[nodiscard]] bool loadScene(const ContentRoot& content,
                             const std::filesystem::path& dir,
                             const char* materialsFile,
                             const char* geometryFile,
                             std::vector<BistroVertex>& outVertices,
                             std::vector<CachedMaterial>& outMaterials);

} // namespace npt::pbrt
