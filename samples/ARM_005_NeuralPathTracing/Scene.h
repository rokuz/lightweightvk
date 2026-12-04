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
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <lvk/LVK.h>

#include "BistroScene.h"
#include "Common.h"
#include "LightTree.h"
#include "Lights.h"
#include "OpacityMicromaps.h"

namespace npt {

constexpr float kSceneScale = 0.01f;
// content-root relative
constexpr const char* kPbrtBistro = "src/pbrt-v4-bistro/";
constexpr const char* kBistroInterior = "src/bistro/Interior/";

constexpr uint32_t kMaterialAlphaTested = 1;
constexpr uint32_t kMaterialGlass = 2;
constexpr uint32_t kMaterialSolidGlass = 4;
constexpr uint32_t kMaterialFoliage = 8;
constexpr uint32_t kMaterialFrosted = 16;

using Float3 = std::array<float, 3>;
using Triangle = std::array<Float3, 3>;

struct PortalRecord {
  float p0[3] = {};
  float area = 0.0f;
  float e1[3] = {};
  float cdf = 0.0f;
  float e2[3] = {};
  float pad = 0.0f;
};

static_assert(sizeof(PortalRecord) == 48);

// area-weighted records with a running CDF; degenerate triangles are skipped
[[nodiscard]] std::vector<PortalRecord> portalRecords(const std::vector<Triangle>& triangles);

struct PortalGroup {
  float normal[3] = {};
  float offset = 0.0f;
  float lo[3] = {};
  uint32_t first = 0;
  float hi[3] = {};
  uint32_t count = 0;
  float halfThickness = 0.0f;
  float pad[3] = {};
};

static_assert(sizeof(PortalGroup) == 64);

struct Portals {
  std::vector<Triangle> triangles;
  std::vector<PortalGroup> groups;
  Float3 lo = {};
  Float3 hi = {};
};

// groups coplanar triangles into facades; returns (kept triangles, groups, rejected input indices)
void groupPortals(const std::vector<Triangle>& triangles,
                  std::vector<Triangle>& outKept,
                  std::vector<PortalGroup>& outGroups,
                  std::vector<size_t>& outRejected);

constexpr float kPortalMapTexel = 0.125f;

struct PortalMapGroup {
  float origin[3] = {};
  uint32_t gridBase = 0;
  float u[3] = {};
  uint32_t nu = 0;
  float v[3] = {};
  uint32_t nv = 0;
  float outward[3] = {};
  float texel = 0.0f;
};

static_assert(sizeof(PortalMapGroup) == 64);

struct PortalTexel {
  float corner[3] = {};
  uint32_t group = 0;
};

static_assert(sizeof(PortalTexel) == 16);

struct PortalMap {
  std::vector<PortalMapGroup> groups;
  std::vector<uint32_t> grid;
  std::vector<PortalTexel> texels;
};

[[nodiscard]] PortalMap buildPortalMap(const Portals& portals);

struct PortalBuffers {
  lvk::Holder<lvk::BufferHandle> triangles;
  uint32_t count = 0;
  lvk::Holder<lvk::BufferHandle> groups;
  uint32_t groupCount = 0;
  lvk::Holder<lvk::BufferHandle> mapGroups;
  lvk::Holder<lvk::BufferHandle> mapGrid;
  lvk::Holder<lvk::BufferHandle> mapTexels;
  uint32_t texelCount = 0;
};

// moves the storefront glass triangles next to the interior out of `indices` into window portals (in scene units)
void splitStorefrontPortals(const std::vector<BistroVertex>& vertices,
                            const std::vector<uint32_t>& indices,
                            const std::vector<CachedMaterial>& materials,
                            std::vector<uint32_t>& outKept,
                            Portals& outPortals);

enum class BistroLocation : uint8_t {
  Exterior,
  Interior,
};

// Rust `BistroLocation::textures()`, `cache()`, `name()` and `load()`
[[nodiscard]] const char* locationTextures(BistroLocation location);
[[nodiscard]] const char* locationCache(BistroLocation location);
[[nodiscard]] const char* locationName(BistroLocation location);
[[nodiscard]] bool loadLocation(BistroLocation location, const ContentRoot& content, BistroScene& outScene);

extern const float kPbrtCoatFit[9][3];
// (internal reflection, scale) of the pbrt coated-material fit at `roughness`
[[nodiscard]] std::array<float, 2> pbrtCoatFit(float roughness);

class GpuScene final {
 public:
  // Rust `GpuScene::load()`
  [[nodiscard]] bool load(lvk::IContext* ctx, const ShaderLibrary& shaders, const ContentRoot& content, BistroLocation location);
  // uploads streamed textures; std::nullopt on errors, otherwise whether materials changed. With opacity micromaps this
  // also finishes a rebake recorded by recordOpacity() in the previous frame (see recordOpacity())
  [[nodiscard]] std::optional<bool> update(lvk::IContext* ctx);
  // Rust `record_opacity()`. LightweightVK cannot rebuild an opacity micromap or a BLAS inside a command buffer, so a rebake
  // takes two frames: this records the bake, the next update() recreates the micromap and the alpha-tested BLASes (blocking
  // acceleration structure builds), and the next recordOpacity() refits the TLAS with cmdUpdateTLAS() and returns true
  [[nodiscard]] bool recordOpacity(lvk::ICommandBuffer& cmd);
  [[nodiscard]] bool recordLights(lvk::ICommandBuffer& cmd);

  BistroLocation location = BistroLocation::Exterior;
  uint32_t numTriangles = 0;
  uint32_t numOpaque = 0;
  SceneGeometry geometry;
  EmissiveLights lights;
  LightTree lightTree;
  lvk::Holder<lvk::AccelStructHandle> tlas;
  std::unique_ptr<OpacityMicromaps> omm;
  MaterialTextureStreamer streamer;
  lvk::Holder<lvk::BufferHandle> materials;
  lvk::Holder<lvk::BufferHandle> params;
  lvk::Holder<lvk::BufferHandle> vertices;
  lvk::Holder<lvk::BufferHandle> indices;
  std::optional<PortalBuffers> portals;
  float portalBounds[2][4] = {};

 private:
  enum OmmStage : uint8_t {
    OmmStage_Idle,
    OmmStage_Baked, // the bake is recorded; update() rebuilds the micromap and the alpha-tested BLASes
    OmmStage_Rebuilt, // recordOpacity() refits the TLAS
  };

  [[nodiscard]] BlasChunks chunks(uint32_t firstTriangle, uint32_t count, bool opaque, bool withMicromap) const;
  [[nodiscard]] bool rebuildAlphaBlas(lvk::IContext* ctx);

  bool lightsDirty_ = true;
  bool ommDirty_ = true;
  bool ommBaked_ = false;
  OmmStage ommStage_ = OmmStage_Idle;
  uint32_t framesSinceBake_ = 0;
  uint32_t numVertices_ = 0;
  std::vector<lvk::Holder<lvk::AccelStructHandle>> opaqueBlas_;
  std::vector<std::pair<lvk::Holder<lvk::AccelStructHandle>, std::pair<uint32_t, uint32_t>>> alphaBlas_;
  std::vector<lvk::AccelStructInstance> instances_;
  uint32_t numOpaqueInstances_ = 0;
  lvk::Holder<lvk::BufferHandle> tlasInstances_;
  uint32_t numInstances_ = 0;
};

} // namespace npt
