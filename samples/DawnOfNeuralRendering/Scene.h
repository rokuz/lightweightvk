/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>

#include "../ARM_005_NeuralPathTracing/BistroScene.h"
#include "../ARM_005_NeuralPathTracing/PbrtLoader.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace dawn {

constexpr float kWorldScale = 0.85f * 0.01f;
constexpr float kLampNits = 2000.0f;
constexpr const char* kPbrtBistro = "src/pbrt-v4-bistro/";
constexpr const char* kBistroInterior = "src/bistro/Interior/";
constexpr const char* kBistroCache = "restir_bistro_interior_street.data";
constexpr vec3 kDoorMin = vec3(-150.0f, 20.0f, -208.0f);
constexpr vec3 kDoorMax = vec3(-35.0f, 300.0f, -26.0f);
constexpr vec3 kHeroStool = vec3(785.0f, 128.0f, -163.0f);
constexpr float kStoolRadius = 45.0f;
constexpr float kStoolTurn = 240.0f;
constexpr float kCounterTop = 172.0f * kWorldScale;

inline bool buildBistro(const npt::ContentRoot& content,
                        std::vector<npt::BistroVertex>& outVertices,
                        std::vector<npt::CachedMaterial>& outMaterials) {
  std::vector<npt::BistroVertex> interior;
  std::vector<npt::CachedMaterial> interiorMaterials;
  if (!npt::loadObjSoup(content, (std::string(kBistroInterior) + "interior.obj").c_str(), interior, interiorMaterials)) {
    return false;
  }
  npt::prefixTexturePaths(interiorMaterials, kBistroInterior);
  std::vector<npt::BistroVertex> vertices;
  std::vector<npt::CachedMaterial> materials;
  if (!npt::pbrt::loadScene(content, content.path(kPbrtBistro), "materials.pbrt", "geometry.pbrt", vertices, materials)) {
    return false;
  }
  npt::prefixTexturePaths(materials, kPbrtBistro);
  if (materials.size() + interiorMaterials.size() > UINT16_MAX) {
    return false;
  }
  const uint16_t offset = uint16_t(materials.size());
  for (npt::BistroVertex& v : interior) {
    v.mtlIndex = uint16_t(v.mtlIndex + offset);
  }
  vertices.insert(vertices.end(), interior.begin(), interior.end());
  materials.insert(materials.end(), interiorMaterials.begin(), interiorMaterials.end());
  outVertices = std::move(vertices);
  outMaterials = std::move(materials);
  return true;
}

struct SceneMaterial {
  vec4 emission = vec4(0.0f);
  uint32_t isAlphaTested = 0;
  uint32_t model = 0;
  float roughness = 1.0f;
  float coat = 0.0f;
  vec4 f0 = vec4(0.0f);
  float wetness = 0.0f;
  float sheen = 0.0f;
  float transmission = 0.0f;
  float sheenRoughness = 0.0f;
};

struct SceneRefs {
  uint64_t frame = 0;
  uint64_t vertices = 0;
  uint64_t indices = 0;
  uint64_t materials = 0;
  uint64_t params = 0;
  uint64_t lamps = 0;
  uint64_t nlg = 0;
  uint32_t numLamps = 0;
  uint32_t tlas = 0;
};
static_assert(sizeof(SceneRefs) == 64);

const vec3 kLampTint = vec3(1.67f, 0.87f, 0.33f);

constexpr float kOpaqueDissolve = 0.99f;
constexpr float kClearGlassAlpha = 0.04f;
constexpr float kWindowGlassAlpha = 0.1f;
constexpr const char* kExteriorGlass = "MASTER_Glass_Exterior";

struct ObjGlass {
  const char* name;
  float alpha;
};
constexpr ObjGlass kObjGlass[] = {
    {"MASTER_Interior_01_Glass", 0.2f},
    {"Paris_Cashregister_Glass", 0.1f},
};

inline float getObjGlassAlpha(const npt::CachedMaterial& m) {
  for (const ObjGlass& g : kObjGlass) {
    if (m.name == g.name) {
      return g.alpha;
    }
  }
  const bool isRefractive = m.name.find("Glass") != std::string::npos && m.diffuse == vec3(0.0f) && m.diffuseTexname.empty();
  return isRefractive ? kClearGlassAlpha : 0.0f;
}

constexpr uint32_t kBulbColors = 6;
constexpr vec3 kBulbPalette[kBulbColors] = {
    vec3(1.0f, 0.06f, 0.04f),
    vec3(0.08f, 1.0f, 0.15f),
    vec3(0.15f, 0.35f, 1.0f),
    vec3(1.0f, 0.55f, 0.05f),
    vec3(1.0f, 0.2f, 0.6f),
    vec3(1.67f, 0.87f, 0.33f),
};
constexpr float kBulbEmission = 2.0f;

constexpr float kPavementWetness = 0.45f;
constexpr float kInteriorLampBoost = 2.0f;
constexpr float kInteriorMargin = 0.5f;

inline bool isPavement(const npt::CachedMaterial& m) {
  return m.name.rfind("Pavement_", 0) == 0;
}

inline bool isStringLight(const npt::CachedMaterial& m) {
  return m.name.find("StringLights_01_") != std::string::npos && m.name.find("_Emissive") != std::string::npos;
}

inline vec3 getBulbColor(uint32_t index) {
  const vec3 c = kBulbPalette[index % kBulbColors];
  return c / glm::dot(c, vec3(0.2126f, 0.7152f, 0.0722f));
}

enum MaterialClass : uint32_t {
  MaterialClass_Authored = 0,
  MaterialClass_Stone,
  MaterialClass_PaintedWood,
  MaterialClass_Bark,
  MaterialClass_PaintedMetal,
  MaterialClass_Metal,
  MaterialClass_CastIron,
  MaterialClass_Cloth,
  MaterialClass_Foliage,
  MaterialClass_Count,
};

constexpr uint32_t kModelPlainDielectric = 4;
constexpr uint32_t kModelRoughDielectric = 5;

struct MaterialClassParams {
  const char* name = "";
  float roughness = 0.0f;
  bool isMetal = false;
  bool isLayered = false;
  float sheen = 0.0f;
  float sheenRoughness = 0.0f;
  float transmission = 0.0f;
  float coatRoughness = 0.0f;
  bool isRough = false;
};

constexpr MaterialClassParams kMaterialClasses[] = {
    {.name = "authored"},
    {.name = "stone", .roughness = 0.85f, .isRough = true},
    {.name = "painted wood", .roughness = 0.55f, .coatRoughness = 0.3f},
    {.name = "bark", .roughness = 0.9f},
    {.name = "painted metal", .roughness = 0.45f},
    {.name = "metal", .roughness = 0.4f, .isMetal = true},
    {.name = "cast iron", .roughness = 0.65f, .isMetal = true},
    {.name = "cloth", .roughness = 0.9f, .isLayered = true, .sheen = 1.0f, .sheenRoughness = 0.5f},
    {.name = "foliage", .roughness = 0.55f, .isLayered = true, .transmission = 0.5f},
};
static_assert(LVK_ARRAY_NUM_ELEMENTS(kMaterialClasses) == MaterialClass_Count);

struct MaterialRule {
  MaterialClass type = MaterialClass_Authored;
  const char* token = "";
  const char* secondToken = "";
  bool isWholeName = false;
};

constexpr MaterialRule kMaterialRules[] = {
    {.type = MaterialClass_Authored, .token = "glass"},
    {.type = MaterialClass_Authored, .token = "emissive"},
    {.type = MaterialClass_Authored, .token = "light_bulb"},
    {.type = MaterialClass_Authored, .token = "stringlights"},
    {.type = MaterialClass_Cloth, .token = "fabric"},
    {.type = MaterialClass_Cloth, .token = "curtain"},
    {.type = MaterialClass_Cloth, .token = "cloth"},
    {.type = MaterialClass_Cloth, .token = "cushion"},
    {.type = MaterialClass_Cloth, .token = "tablecloth"},
    {.type = MaterialClass_Cloth, .token = "napkin_"},
    {.type = MaterialClass_Bark, .token = "foliage", .secondToken = "trunk"},
    {.type = MaterialClass_Bark, .token = "foliage", .secondToken = "branches"},
    {.type = MaterialClass_Foliage, .token = "foliage"},
    {.type = MaterialClass_CastIron, .token = "manhole"},
    {.type = MaterialClass_CastIron, .token = "forge_metal"},
    {.type = MaterialClass_CastIron, .token = "grain_metal"},
    {.type = MaterialClass_Metal, .token = "bronze"},
    {.type = MaterialClass_Metal, .token = "chain"},
    {.type = MaterialClass_Metal, .token = "metal_pipe"},
    {.type = MaterialClass_Metal, .token = "chimneys_metal"},
    {.type = MaterialClass_Metal, .token = "roofing_metal"},
    {.type = MaterialClass_Metal, .token = "antenna_metal"},
    {.type = MaterialClass_Metal, .token = "spotlight_main"},
    {.type = MaterialClass_Metal, .token = "streetlight_support"},
    {.type = MaterialClass_Metal, .token = "master_metal", .isWholeName = true},
    {.type = MaterialClass_PaintedMetal, .token = "black_metal"},
    {.type = MaterialClass_PaintedMetal, .token = "banner_metal"},
    {.type = MaterialClass_PaintedMetal, .token = "electricbox"},
    {.type = MaterialClass_PaintedMetal, .token = "trashcan"},
    {.type = MaterialClass_PaintedMetal, .token = "bollard"},
    {.type = MaterialClass_PaintedMetal, .token = "streetlight_metal"},
    {.type = MaterialClass_PaintedMetal, .token = "streetpivot"},
    {.type = MaterialClass_PaintedMetal, .token = "sidewalkbarrier"},
    {.type = MaterialClass_PaintedMetal, .token = "rollup_door"},
    {.type = MaterialClass_PaintedMetal, .token = "balcony_ornaments"},
    {.type = MaterialClass_PaintedMetal, .token = "ashtray"},
    {.type = MaterialClass_PaintedMetal, .token = "napkinholder"},
    {.type = MaterialClass_PaintedMetal, .token = "vespa"},
    {.type = MaterialClass_PaintedMetal, .token = "trafficsign"},
    {.type = MaterialClass_PaintedMetal, .token = "streetsign"},
    {.type = MaterialClass_Stone, .token = "concrete"},
    {.type = MaterialClass_Stone, .token = "plaster"},
    {.type = MaterialClass_Stone, .token = "brick"},
    {.type = MaterialClass_Stone, .token = "pavement"},
    {.type = MaterialClass_Stone, .token = "curbstone"},
    {.type = MaterialClass_Stone, .token = "cornice"},
    {.type = MaterialClass_Stone, .token = "building_details"},
    {.type = MaterialClass_Stone, .token = "balcony_trims"},
    {.type = MaterialClass_Stone, .token = "roofing_shingle"},
    {.type = MaterialClass_Stone, .token = "room_interior"},
    {.type = MaterialClass_Stone, .token = "boulangerie"},
    {.type = MaterialClass_Stone, .token = "focus"},
    {.type = MaterialClass_Stone, .token = "plantpots"},
    {.type = MaterialClass_Stone, .token = "details_dark"},
    {.type = MaterialClass_PaintedWood, .token = "wood_painted"},
    {.type = MaterialClass_PaintedWood, .token = "doors"},
    {.type = MaterialClass_PaintedWood, .token = "main_door"},
    {.type = MaterialClass_PaintedWood, .token = "awning_beams"},
    {.type = MaterialClass_PaintedWood, .token = "awnings_beams"},
    {.type = MaterialClass_PaintedWood, .token = "green_wood"},
    {.type = MaterialClass_PaintedWood, .token = "chair"},
    {.type = MaterialClass_PaintedWood, .token = "table_terrace"},
    {.type = MaterialClass_PaintedWood, .token = "wood_brown"},
};

inline MaterialClass getMaterialClass(const std::string& name) {
  std::string s = name;
  std::transform(s.begin(), s.end(), s.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c; });
  for (const MaterialRule& rule : kMaterialRules) {
    const bool isMatch = rule.isWholeName ? s == rule.token
                                          : s.find(rule.token) != std::string::npos && s.find(rule.secondToken) != std::string::npos;
    if (isMatch) {
      return rule.type;
    }
  }
  return MaterialClass_Authored;
}

inline SceneMaterial getSceneMaterial(const npt::CachedMaterial& m, bool isAlphaTested) {
  const bool isConductor = m.model == npt::kMaterialModelCoatedConductor;
  const bool isObj = m.model == npt::kMaterialModelObj;
  const bool isDissolved = isObj && m.dissolve > 0.0f && m.dissolve < kOpaqueDissolve;
  const float objGlassAlpha = isObj ? getObjGlassAlpha(m) : 0.0f;
  const bool isTransparent = m.model == npt::kMaterialModelDielectric || isDissolved || objGlassAlpha > 0.0f || m.name == kExteriorGlass;
  const float glassAlpha = isDissolved                ? m.dissolve
                           : objGlassAlpha > 0.0f     ? objGlassAlpha
                           : m.name == kExteriorGlass ? kWindowGlassAlpha
                                                      : kClearGlassAlpha;
  const bool hasEmissionMap = !m.emissiveTexname.empty();
  const vec3 emissive = hasEmissionMap && glm::length(m.emissive) == 0.0f ? vec3(1.0f) : m.emissive;
  const bool isNeutral = emissive.r == emissive.g && emissive.g == emissive.b;
  const float objAlpha = sqrtf(2.0f / (std::max(m.shininess, 0.0f) + 2.0f));
  const float pbrtRoughness = std::max(isConductor ? m.conductorRoughness : m.roughness, 0.0f);
  const MaterialClass c = isTransparent ? MaterialClass_Authored : getMaterialClass(m.name);
  const MaterialClassParams& params = kMaterialClasses[c];
  const bool isMetal = params.isMetal;
  const bool isPlain = c != MaterialClass_Authored && !isMetal;
  const bool isLayeredOnObj = isObj && params.isLayered;
  const bool isOverridden = c != MaterialClass_Authored && (!isObj || isLayeredOnObj || params.isRough);
  const float authoredRoughness = isObj ? sqrtf(objAlpha) : powf(pbrtRoughness, 0.25f);
  return {
      .emission = vec4(isStringLight(m) ? emissive
                       : isNeutral      ? emissive * kLampTint
                                        : emissive,
                       isStringLight(m) ? kBulbEmission
                       : hasEmissionMap ? 1.0f
                                        : 0.0f),
      .isAlphaTested = isAlphaTested ? 1u : 0u,
      .model = !isOverridden ? m.model
               : isMetal     ? uint32_t(npt::kMaterialModelCoatedConductor)
               : isPlain     ? (params.isRough ? kModelRoughDielectric : kModelPlainDielectric)
                             : m.model,
      .roughness = isOverridden ? params.roughness : authoredRoughness,
      .coat = isOverridden && params.coatRoughness > 0.0f ? 1.0f + params.coatRoughness : 0.0f,
      .f0 = vec4(isOverridden && isMetal ? vec3(0.0f)
                 : isConductor           ? m.conductorF0
                                         : vec3(0.04f),
                 isTransparent ? 1.0f + glassAlpha : 0.0f),
      .wetness = isPavement(m) ? kPavementWetness : 0.0f,
      .sheen = isOverridden ? params.sheen : 0.0f,
      .transmission = isOverridden ? params.transmission : 0.0f,
      .sheenRoughness = isOverridden ? params.sheenRoughness : 0.0f,
  };
}

struct Lamp {
  vec3 position = vec3(0.0f);
  float radius = 0.0f;
  vec3 radiance = vec3(0.0f);
  float range = 0.0f;
};

constexpr uint32_t kStaticMask = 1;
constexpr uint32_t kHeroMask = 2;
constexpr uint32_t kMaxShadowLamps = 128;
constexpr uint32_t kMaxKeyShadowLamps = 4;
constexpr float kLampMergeDistance = 0.3f;
constexpr float kLampCutoff = 0.05f;
constexpr float kBarLampHeight = 2.34f;
constexpr float kBarLampTolerance = 0.05f;
constexpr float kBarLampBoost = 4.0f;
constexpr float kFillLampScale = 0.5f;
constexpr float kLampTextureAverage = 0.5f;

struct BistroWorld {
  SceneRefs getRefs(lvk::IContext* ctx, lvk::BufferHandle frame, uint64_t nlg, bool isDynamic) const {
    return {
        .frame = ctx->gpuAddress(frame),
        .vertices = ctx->gpuAddress(vertices),
        .indices = ctx->gpuAddress(indices),
        .materials = ctx->gpuAddress(materials),
        .params = ctx->gpuAddress(sceneMaterials),
        .lamps = ctx->gpuAddress(lampBuffer),
        .nlg = nlg,
        .numLamps = uint32_t(lamps.size()),
        .tlas = isDynamic && dynamicTLAS.valid() ? dynamicTLAS.index() : tlas.index(),
    };
  }
  bool createDynamicTLAS(lvk::IContext* ctx, const lvk::AccelStructInstance& hero) {
    if (!tlas.valid()) {
      return true;
    }
    std::vector<lvk::AccelStructInstance> instances = staticInstances;
    instances.push_back(hero);
    dynamicInstances = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
        .storage = lvk::StorageType_HostVisible,
        .size = instances.size() * sizeof(lvk::AccelStructInstance),
        .data = instances.data(),
        .debugName = "Buffer: TLAS instances with the hero",
    });
    dynamicTLAS = ctx->createAccelerationStructure({
        .type = lvk::AccelStructType_TLAS,
        .geometryType = lvk::AccelStructGeomType_Instances,
        .instancesBuffer = dynamicInstances,
        .buildRange = {.primitiveCount = uint32_t(instances.size())},
        .buildFlags = uint8_t(lvk::AccelStructBuildFlagBits_PreferFastTrace | lvk::AccelStructBuildFlagBits_AllowUpdate),
        .debugName = "TLAS: Bistro with the hero",
    });
    return dynamicTLAS.valid();
  }
  void updateDynamicTLAS(lvk::ICommandBuffer& buf, const lvk::AccelStructInstance& hero) const {
    if (!dynamicTLAS.valid()) {
      return;
    }
    buf.cmdUpdateBuffer(dynamicInstances, staticInstances.size() * sizeof(lvk::AccelStructInstance), sizeof(hero), &hero);
    buf.cmdUpdateTLAS(dynamicTLAS, dynamicInstances);
  }
  npt::BistroScene scene;
  npt::MaterialTextureStreamer streamer;
  lvk::Holder<lvk::BufferHandle> vertices;
  lvk::Holder<lvk::BufferHandle> indices;
  lvk::Holder<lvk::BufferHandle> materials;
  lvk::Holder<lvk::BufferHandle> sceneMaterials;
  lvk::Holder<lvk::BufferHandle> tlasInstances;
  lvk::Holder<lvk::AccelStructHandle> tlas;
  lvk::Holder<lvk::BufferHandle> dynamicInstances;
  lvk::Holder<lvk::AccelStructHandle> dynamicTLAS;
  std::vector<lvk::AccelStructInstance> staticInstances;
  std::vector<lvk::Holder<lvk::AccelStructHandle>> blases;
  uint32_t numIndices = 0;
  uint32_t numOpaqueTriangles = 0;
  uint32_t firstTransparentTriangle = 0;
  vec3 interiorMin = vec3(1e30f);
  vec3 interiorMax = vec3(-1e30f);
  std::vector<Lamp> lamps;
  uint32_t numShadowLamps = 0;
  uint32_t numKeyShadowLamps = 0;
  lvk::Holder<lvk::BufferHandle> lampBuffer;
  std::vector<uint32_t> bulbs;
  lvk::Holder<lvk::BufferHandle> bulbBuffer;

  vec3 getPosition(uint32_t index) const {
    const npt::BistroVertex& v = scene.vertices[index];
    return vec3(v.position[0], v.position[1], v.position[2]) * kWorldScale;
  }
  void findLamps(const std::vector<SceneMaterial>& params) {
    std::vector<uint32_t> emitters;
    for (uint32_t t = 0; t * 3 < scene.indices.size(); t++) {
      const SceneMaterial& p = params[scene.vertices[scene.indices[t * 3]].mtlIndex];
      if (glm::length(vec3(p.emission)) > 0.0f) {
        emitters.push_back(t);
      }
    }
    std::vector<uint32_t> parent(emitters.size());
    for (uint32_t i = 0; i != parent.size(); i++) {
      parent[i] = i;
    }
    const auto find = [&](uint32_t i) -> uint32_t {
      while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
      }
      return i;
    };
    std::unordered_map<uint64_t, uint32_t> cells;
    for (uint32_t i = 0; i != emitters.size(); i++) {
      for (uint32_t k = 0; k != 3; k++) {
        const glm::ivec3 q = glm::ivec3(glm::floor(getPosition(scene.indices[emitters[i] * 3 + k]) / kLampMergeDistance));
        for (int dz = -1; dz <= 1; dz++) {
          for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
              const uint64_t key = (uint64_t(uint32_t(q.x + dx) & 0x1fffff) << 42) | (uint64_t(uint32_t(q.y + dy) & 0x1fffff) << 21) |
                                   uint64_t(uint32_t(q.z + dz) & 0x1fffff);
              const std::unordered_map<uint64_t, uint32_t>::iterator it = cells.find(key);
              if (it != cells.end()) {
                parent[find(i)] = find(it->second);
              }
            }
          }
        }
        cells[(uint64_t(uint32_t(q.x) & 0x1fffff) << 42) | (uint64_t(uint32_t(q.y) & 0x1fffff) << 21) |
              uint64_t(uint32_t(q.z) & 0x1fffff)] = i;
      }
    }
    struct Accumulator {
      vec3 center = vec3(0.0f);
      vec3 power = vec3(0.0f);
      float area = 0.0f;
    };
    std::unordered_map<uint32_t, Accumulator> groups;
    std::unordered_map<uint32_t, uint32_t> bulbOf;
    const size_t numTriangles = scene.indices.size() / 3;
    bulbs.assign(4 * kBulbColors + (numTriangles + 3) / 4, 0u);
    for (uint32_t c = 0; c != kBulbColors; c++) {
      const vec3 color = getBulbColor(c);
      bulbs[4 * c + 0] = glm::floatBitsToUint(color.r);
      bulbs[4 * c + 1] = glm::floatBitsToUint(color.g);
      bulbs[4 * c + 2] = glm::floatBitsToUint(color.b);
      bulbs[4 * c + 3] = glm::floatBitsToUint(1.0f);
    }
    for (uint32_t i = 0; i != emitters.size(); i++) {
      const uint32_t t = emitters[i];
      const vec3 a = getPosition(scene.indices[t * 3 + 0]);
      const vec3 b = getPosition(scene.indices[t * 3 + 1]);
      const vec3 c = getPosition(scene.indices[t * 3 + 2]);
      const float area = 0.5f * glm::length(glm::cross(b - a, c - a));
      const SceneMaterial& p = params[scene.vertices[scene.indices[t * 3]].mtlIndex];
      const vec3 nits = vec3(p.emission) * kLampNits * (p.emission.w > 0.0f ? kLampTextureAverage : 1.0f);
      const uint32_t root = find(i);
      if (isStringLight(scene.cachedMaterials[scene.vertices[scene.indices[t * 3]].mtlIndex])) {
        const uint32_t color = bulbOf.emplace(root, (root * 2654435761u >> 16) % kBulbColors).first->second;
        bulbs[4 * kBulbColors + t / 4] |= (color + 1) << (8 * (t % 4));
      }
      Accumulator& g = groups[root];
      g.center += (a + b + c) / 3.0f * area;
      g.area += area;
      g.power += nits * area;
    }
    lamps.clear();
    std::vector<Lamp> outside;
    std::vector<Lamp> fill;
    for (const std::pair<const uint32_t, Accumulator>& it : groups) {
      const Accumulator& g = it.second;
      if (g.area <= 0.0f) {
        continue;
      }
      const float radius = sqrtf(g.area / (4.0f * glm::pi<float>()));
      const vec3 center = g.center / g.area;
      const std::unordered_map<uint32_t, uint32_t>::const_iterator bulb = bulbOf.find(it.first);
      const bool isInside = glm::all(glm::greaterThanEqual(center, interiorMin - kInteriorMargin)) &&
                            glm::all(glm::lessThanEqual(center, interiorMax + kInteriorMargin));
      const bool isBar = isInside && fabsf(center.y - kBarLampHeight) < kBarLampTolerance;
      const vec3 radiance = g.power / g.area * (bulb != bulbOf.end() ? getBulbColor(bulb->second) : vec3(1.0f)) *
                            (isInside ? kInteriorLampBoost : 1.0f) *
                            (!isInside ? 1.0f
                             : isBar   ? kBarLampBoost
                                       : kFillLampScale);
      const float intensity = glm::compMax(radiance) * glm::pi<float>() * radius * radius;
      (isBar      ? lamps
       : isInside ? fill
                  : outside)
          .push_back({
              .position = center,
              .radius = radius,
              .radiance = radiance,
              .range = sqrtf(intensity / kLampCutoff),
          });
    }
    numKeyShadowLamps = std::min(uint32_t(lamps.size()), kMaxKeyShadowLamps);
    lamps.insert(lamps.end(), fill.begin(), fill.end());
    numShadowLamps = std::min(uint32_t(lamps.size()), kMaxShadowLamps);
    lamps.insert(lamps.end(), outside.begin(), outside.end());
  }

  void openDoor() {
    const char* leaves[] = {"MASTER_Bistro_Main_Door", "MASTER_Glass_Exterior"};
    std::vector<bool> isLeaf(scene.cachedMaterials.size(), false);
    for (size_t i = 0; i != scene.cachedMaterials.size(); i++) {
      for (const char* name : leaves) {
        isLeaf[i] = isLeaf[i] || scene.cachedMaterials[i].name == name;
      }
    }
    std::vector<uint32_t> kept;
    kept.reserve(scene.indices.size());
    for (size_t t = 0; t + 2 < scene.indices.size(); t += 3) {
      const npt::BistroVertex* v[3] = {
          &scene.vertices[scene.indices[t]], &scene.vertices[scene.indices[t + 1]], &scene.vertices[scene.indices[t + 2]]};
      const vec3 c =
          (vec3(v[0]->position[0], v[0]->position[1], v[0]->position[2]) + vec3(v[1]->position[0], v[1]->position[1], v[1]->position[2]) +
           vec3(v[2]->position[0], v[2]->position[1], v[2]->position[2])) /
          3.0f;
      const bool isInDoorway = c.x > kDoorMin.x && c.x < kDoorMax.x && c.y > kDoorMin.y && c.y < kDoorMax.y && c.z > kDoorMin.z &&
                               c.z < kDoorMax.z;
      if (!(isLeaf[v[0]->mtlIndex] && isInDoorway)) {
        kept.insert(kept.end(), scene.indices.begin() + t, scene.indices.begin() + t + 3);
      }
    }
    scene.indices = std::move(kept);
  }
  void turnAround(const char* material, const vec3& center, float radius, float angle) {
    uint32_t mtl = UINT32_MAX;
    for (size_t i = 0; i != scene.cachedMaterials.size(); i++) {
      mtl = scene.cachedMaterials[i].name == material ? uint32_t(i) : mtl;
    }
    std::vector<bool> isMoved(scene.vertices.size(), false);
    for (size_t t = 0; t + 2 < scene.indices.size(); t += 3) {
      vec3 c = vec3(0.0f);
      for (size_t k = 0; k != 3; k++) {
        const npt::BistroVertex& v = scene.vertices[scene.indices[t + k]];
        c += vec3(v.position[0], v.position[1], v.position[2]) / 3.0f;
      }
      const bool isInside = scene.vertices[scene.indices[t]].mtlIndex == mtl && glm::length(vec2(c.x - center.x, c.z - center.z)) < radius;
      for (size_t k = 0; k != 3 && isInside; k++) {
        isMoved[scene.indices[t + k]] = true;
      }
    }
    for (size_t i = 0; i != scene.vertices.size(); i++) {
      if (!isMoved[i]) {
        continue;
      }
      npt::BistroVertex& v = scene.vertices[i];
      const float cs = cosf(angle);
      const float sn = sinf(angle);
      const float dx = v.position[0] - center.x;
      const float dz = v.position[2] - center.z;
      v.position[0] = center.x + cs * dx + sn * dz;
      v.position[2] = center.z - sn * dx + cs * dz;
      const vec2 e = (vec2(float(v.normal & 0xffu), float(v.normal >> 8)) - 127.5f) / 127.5f;
      vec3 n = vec3(e.x, e.y, 1.0f - fabsf(e.x) - fabsf(e.y));
      if (n.z < 0.0f) {
        n = vec3((1.0f - fabsf(e.y)) * (e.x >= 0.0f ? 1.0f : -1.0f), (1.0f - fabsf(e.x)) * (e.y >= 0.0f ? 1.0f : -1.0f), n.z);
      }
      v.normal = npt::packOctahedral16(glm::normalize(vec3(cs * n.x + sn * n.z, n.y, -sn * n.x + cs * n.z)));
    }
  }
  bool load(lvk::IContext* ctx, const npt::ContentRoot& content) {
    if (!npt::BistroScene::loadOrBuild(content, kBistroCache, buildBistro, scene)) {
      return false;
    }
    openDoor();
    turnAround("Paris_BarStool", kHeroStool, kStoolRadius, glm::radians(kStoolTurn));
    if (!streamer.start(ctx, scene.cachedMaterials, content, "", true)) {
      return false;
    }
    std::vector<SceneMaterial> params(scene.cachedMaterials.size());
    for (size_t i = 0; i != params.size(); i++) {
      params[i] =
          getSceneMaterial(scene.cachedMaterials[i], streamer.materialsAlphaTested()[i] || !scene.cachedMaterials[i].alphaTexname.empty());
    }
    uint32_t classCounts[MaterialClass_Count] = {};
    for (const npt::CachedMaterial& m : scene.cachedMaterials) {
      classCounts[getMaterialClass(m.name)]++;
    }
    std::string summary;
    for (uint32_t i = 0; i != MaterialClass_Count; i++) {
      summary += (i ? ", " : "") + std::to_string(classCounts[i]) + " " + kMaterialClasses[i].name;
    }
    LLOGL("Materials: %s\n", summary.c_str());
    const auto groupOf = [&](size_t t) {
      const SceneMaterial& p = params[scene.vertices[scene.indices[t]].mtlIndex];
      const bool isTransparent = p.f0.w > 0.5f;
      const bool isTested = p.isAlphaTested != 0 || glm::length(vec3(p.emission)) > 0.0f;
      return isTransparent ? 2 : isTested ? 1 : 0;
    };
    std::vector<uint32_t> sorted;
    sorted.reserve(scene.indices.size());
    for (int pass = 0; pass != 3; pass++) {
      for (size_t t = 0; t + 2 < scene.indices.size(); t += 3) {
        if (groupOf(t) == pass) {
          sorted.insert(sorted.end(), scene.indices.begin() + t, scene.indices.begin() + t + 3);
        }
      }
      numOpaqueTriangles = pass == 0 ? uint32_t(sorted.size() / 3) : numOpaqueTriangles;
      firstTransparentTriangle = pass == 1 ? uint32_t(sorted.size() / 3) : firstTransparentTriangle;
    }
    scene.indices = std::move(sorted);
    numIndices = uint32_t(scene.indices.size());
    std::vector<bool> isInterior(scene.cachedMaterials.size(), false);
    for (size_t i = 0; i != isInterior.size(); i++) {
      const npt::CachedMaterial& m = scene.cachedMaterials[i];
      isInterior[i] = m.diffuseTexname.find(kBistroInterior) != std::string::npos ||
                      m.alphaTexname.find(kBistroInterior) != std::string::npos;
    }
    for (const uint32_t index : scene.indices) {
      if (isInterior[scene.vertices[index].mtlIndex]) {
        interiorMin = glm::min(interiorMin, getPosition(index));
        interiorMax = glm::max(interiorMax, getPosition(index));
      }
    }
    LLOGL("Bistro interior: %.1f %.1f %.1f .. %.1f %.1f %.1f m\n",
          interiorMin.x,
          interiorMin.y,
          interiorMin.z,
          interiorMax.x,
          interiorMax.y,
          interiorMax.z);
    findLamps(params);
    float maxRange = 0.0f;
    for (const Lamp& l : lamps) {
      maxRange = std::max(maxRange, l.range);
    }
    LLOGL("Lamps: %u, %u with shadow maps, max range %.1f m\n", uint32_t(lamps.size()), numShadowLamps, maxRange);
    bulbBuffer = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = bulbs.size() * sizeof(uint32_t),
        .data = bulbs.data(),
        .debugName = "Buffer: string light bulb colors",
    });
    lampBuffer = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = std::max(lamps.size(), size_t(1)) * sizeof(Lamp),
        .data = lamps.empty() ? nullptr : lamps.data(),
        .debugName = "Buffer: lamps",
    });
    const lvk::BufferUsageFlags geometry = lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly;
    vertices = ctx->createBuffer({
        .usage = geometry,
        .storage = lvk::StorageType_Device,
        .size = scene.vertices.size() * sizeof(npt::BistroVertex),
        .data = scene.vertices.data(),
        .debugName = "Buffer: Bistro vertices",
    });
    indices = ctx->createBuffer({
        .usage = geometry | lvk::BufferUsageBits_Index,
        .storage = lvk::StorageType_Device,
        .size = scene.indices.size() * sizeof(uint32_t),
        .data = scene.indices.data(),
        .debugName = "Buffer: Bistro indices",
    });
    materials = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = streamer.materials().size() * sizeof(npt::GpuMaterial),
        .data = streamer.materials().data(),
        .debugName = "Buffer: Bistro materials",
    });
    sceneMaterials = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = params.size() * sizeof(SceneMaterial),
        .data = params.data(),
        .debugName = "Buffer: Bistro material parameters",
    });
    if (!vertices.valid() || !indices.valid() || !materials.valid() || !sceneMaterials.valid()) {
      return false;
    }
    if (!ctx->supportsRayQuery()) {
      return true;
    }
    const uint32_t numTriangles = numIndices / 3;
    std::vector<lvk::AccelStructInstance> instances;
    const npt::BlasChunks opaque = {
        .vertexBuffer = vertices,
        .numVertices = uint32_t(scene.vertices.size()),
        .indexBuffer = indices,
        .firstTriangle = 0,
        .numTriangles = numOpaqueTriangles,
        .opaque = true,
        .sceneScale = kWorldScale,
        .debugName = "BLAS: Bistro opaque",
    };
    const npt::BlasChunks tested = {
        .vertexBuffer = vertices,
        .numVertices = uint32_t(scene.vertices.size()),
        .indexBuffer = indices,
        .firstTriangle = numOpaqueTriangles,
        .numTriangles = numTriangles - numOpaqueTriangles,
        .opaque = false,
        .sceneScale = kWorldScale,
        .debugName = "BLAS: Bistro alpha tested",
    };
    if (!npt::createBlasChunks(ctx, opaque, blases, instances) || !npt::createBlasChunks(ctx, tested, blases, instances)) {
      return false;
    }
    for (lvk::AccelStructInstance& instance : instances) {
      instance.mask = kStaticMask;
    }
    staticInstances = instances;
    tlasInstances = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
        .storage = lvk::StorageType_HostVisible,
        .size = instances.size() * sizeof(lvk::AccelStructInstance),
        .data = instances.data(),
        .debugName = "Buffer: TLAS instances",
    });
    tlas = ctx->createAccelerationStructure({
        .type = lvk::AccelStructType_TLAS,
        .geometryType = lvk::AccelStructGeomType_Instances,
        .instancesBuffer = tlasInstances,
        .buildRange = {.primitiveCount = uint32_t(instances.size())},
        .buildFlags = lvk::AccelStructBuildFlagBits_PreferFastTrace,
        .debugName = "TLAS: Bistro",
    });
    return tlas.valid();
  }
  void update(lvk::IContext* ctx) {
    (void)streamer.processLoadedTextures(ctx, materials);
  }
};

const char* kCodeSceneCommon = R"(
struct Vertex {
  float x, y, z;
  uint uv;
  uint normalAndMaterial;
};

struct Material {
  vec4 ambient;
  vec4 diffuse;
  uint texAmbient;
  uint texDiffuse;
  uint texAlpha;
  uint texSpecular;
  uint texNormal;
  uint texEmissive;
  uint textureLogSizes;
  uint padding;
};

struct SceneMaterial {
  vec4 emission;
  uint isAlphaTested;
  uint model;
  float roughness;
  float coat;
  vec4 f0;
  float wetness;
  float sheen;
  float transmission;
  float sheenRoughness;
};

layout(std430, buffer_reference) readonly buffer Vertices {
  Vertex v[];
};
layout(std430, buffer_reference) readonly buffer Materials {
  Material m[];
};
layout(std430, buffer_reference) readonly buffer SceneMaterials {
  SceneMaterial m[];
};
layout(std430, buffer_reference) readonly buffer Indices {
  uint i[];
};

#define SCENE_REFS Frame frame; Vertices vertices; Indices indices; Materials materials; SceneMaterials params; Lamps lamps; Nlg nlg; uint numLamps; uint tlas;
)";

} // namespace dawn
