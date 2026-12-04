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
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <glm/glm.hpp>
#include <lvk/LVK.h>

namespace npt {

// Where the sample content lives. `root` is `VulkanApp::folderContentRoot_` (the Rust `content_root()`); `loadFile` is optional
// (pass `VulkanApp::loadFile()`) and reads the files that are not on disk, such as the Android content archive
struct ContentRoot {
  std::string root;
  std::function<std::vector<uint8_t>(const char*)> loadFile;

  [[nodiscard]] std::filesystem::path path() const;
  [[nodiscard]] std::filesystem::path path(const std::string& relPath) const;
  [[nodiscard]] std::vector<uint8_t> read(const std::filesystem::path& path) const;
  [[nodiscard]] bool isFile(const std::filesystem::path& path) const;
};

constexpr uint32_t kMaterialModelObj = 0;
constexpr uint32_t kMaterialModelCoatedDiffuse = 1;
constexpr uint32_t kMaterialModelCoatedConductor = 2;
constexpr uint32_t kMaterialModelDielectric = 3;
constexpr uint32_t kMaterialModelDiffuse = 4;

// `Vertex` in `shaders/common.glsl`
struct BistroVertex {
  float position[3] = {};
  uint32_t uv = 0; // packHalf2x16()
  uint16_t normal = 0; // packOctahedral16()
  uint16_t mtlIndex = 0;
};

static_assert(sizeof(BistroVertex) == 20);

struct CachedMaterial {
  std::string name;
  glm::vec3 ambient = glm::vec3(0.0f);
  glm::vec3 diffuse = glm::vec3(0.0f);
  std::string ambientTexname;
  std::string diffuseTexname;
  std::string alphaTexname;
  std::string specularTexname;
  std::string normalTexname;
  glm::vec3 emissive = glm::vec3(0.0f);
  std::string emissiveTexname;
  float ior = 0.0f;
  float dissolve = 0.0f;
  float shininess = 0.0f;
  glm::vec3 transmissionFilter = glm::vec3(0.0f);
  uint32_t model = kMaterialModelObj;
  float roughness = 0.0f;
  float conductorRoughness = 0.0f;
  glm::vec3 conductorF0 = glm::vec3(0.0f);
};

// `Material` in `shaders/common.glsl`
struct GpuMaterial {
  float ambient[4] = {};
  float diffuse[4] = {};
  uint32_t texAmbient = 0;
  uint32_t texDiffuse = 0;
  uint32_t texAlpha = 0;
  uint32_t texSpecular = 0;
  uint32_t texNormal = 0;
  uint32_t texEmissive = 0;
  uint32_t textureLogSizes = 0;
  uint32_t padding = 0;
};

static_assert(sizeof(GpuMaterial) == 64);

// builds a triangle soup (3 vertices per triangle) and its materials from the content root
using BuildSceneFn =
    std::function<bool(const ContentRoot& content, std::vector<BistroVertex>& outVertices, std::vector<CachedMaterial>& outMaterials)>;

struct BistroScene {
  std::vector<BistroVertex> vertices;
  std::vector<uint32_t> indices;
  std::vector<CachedMaterial> cachedMaterials;

  // the cache files live in the content root
  [[nodiscard]] static bool loadOrCache(const ContentRoot& content,
                                        const char* cacheFileName,
                                        const char* modelRelPath,
                                        BistroScene& outScene);
  [[nodiscard]] static bool loadOrBuild(const ContentRoot& content,
                                        const char* cacheFileName,
                                        const BuildSceneFn& build,
                                        BistroScene& outScene);

  [[nodiscard]] std::vector<GpuMaterial> initialGpuMaterialsZero() const;
};

// one or more BLASes over a range of triangles of a shared vertex and index buffer
struct BlasChunks {
  lvk::BufferHandle vertexBuffer;
  uint32_t numVertices = 0;
  lvk::BufferHandle indexBuffer;
  uint32_t firstTriangle = 0;
  uint32_t numTriangles = 0;
  bool opaque = true;
  // optional opacity micromap: the micromap, its index buffer (one index per triangle of the whole index buffer) and usage counts
  lvk::AccelStructHandle micromap;
  lvk::BufferHandle micromapIndices;
  const lvk::OpacityMicromapUsage* micromapUsages = nullptr;
  uint32_t micromapNumUsages = 0;
  float sceneScale = 1.0f;
  const char* debugName = "";

  [[nodiscard]] lvk::AccelStructDesc desc(uint32_t first, uint32_t count) const;
};

// (first triangle, triangle count) of each BLAS so that no BLAS exceeds `IContext::getMaxStorageBufferRange()`
[[nodiscard]] bool blasChunkRanges(lvk::IContext* ctx, const BlasChunks& chunks, std::vector<std::pair<uint32_t, uint32_t>>& outRanges);
// creates the BLASes of `blasChunkRanges()` and appends them and their TLAS instances (custom index = first triangle)
[[nodiscard]] bool createBlasChunks(lvk::IContext* ctx,
                                    const BlasChunks& chunks,
                                    std::vector<lvk::Holder<lvk::AccelStructHandle>>& blases,
                                    std::vector<lvk::AccelStructInstance>& instances);

[[nodiscard]] bool loadObjSoup(const ContentRoot& content,
                               const char* modelRelPath,
                               std::vector<BistroVertex>& outVertices,
                               std::vector<CachedMaterial>& outMaterials);
void prefixTexturePaths(std::vector<CachedMaterial>& materials, const char* prefix);
void dropMissingEmissionMaps(std::vector<CachedMaterial>& materials, const std::filesystem::path& baseDir, const ContentRoot& content);

[[nodiscard]] uint16_t packOctahedral16(const glm::vec3& n);
// IEEE 754 binary16 with round to nearest even, as GLSL packHalf2x16()
[[nodiscard]] uint32_t packHalf2x16(const glm::vec2& v);
// `.` and `..` are collapsed; each missing component is matched case-insensitively against the directory entries
[[nodiscard]] std::filesystem::path resolveCaseInsensitive(const std::filesystem::path& path);
[[nodiscard]] std::vector<std::array<size_t, 3>> triangulateObjFace(const std::vector<std::string>& tokens, const size_t lens[3]);

// Streams the material textures on worker threads; `processLoadedTextures()` uploads one decoded material per call.
// The environment variables `NPT_BISTRO_BC7` (`1`/`0`) and `NPT_SYNC_TEXTURES` replace `RVK_BISTRO_BC7` and `RVK_SYNC_TEXTURES`.
class MaterialTextureStreamer final {
 public:
  MaterialTextureStreamer() = default;
  ~MaterialTextureStreamer();
  MaterialTextureStreamer(const MaterialTextureStreamer&) = delete;
  MaterialTextureStreamer& operator=(const MaterialTextureStreamer&) = delete;
  MaterialTextureStreamer(MaterialTextureStreamer&&) = default;
  MaterialTextureStreamer& operator=(MaterialTextureStreamer&& other);

  [[nodiscard]] bool start(lvk::IContext* ctx,
                           const std::vector<CachedMaterial>& cachedMaterials,
                           const ContentRoot& content,
                           const char* pathPrefix,
                           bool loadMaterialMaps);

  [[nodiscard]] uint32_t dummyWhiteIndex() const {
    return dummyWhite_.index();
  }
  [[nodiscard]] const std::vector<GpuMaterial>& materials() const {
    return materials_;
  }
  [[nodiscard]] const std::vector<bool>& materialsAlphaTested() const {
    return materialsAlphaTested_;
  }
  [[nodiscard]] const std::unordered_map<uint32_t, lvk::Dimensions>& textureDimensions() const {
    return textureDimensions_;
  }
  [[nodiscard]] lvk::TextureHandle textureHandleByIndex(uint32_t index) const; // an empty handle if there is none
  [[nodiscard]] uint32_t numRemaining() const;

  // true when a material changed and `materialsBuffer` was updated; std::nullopt on errors
  [[nodiscard]] std::optional<bool> processLoadedTextures(lvk::IContext* ctx, lvk::BufferHandle materialsBuffer);
  // ImGui progress bar at the top of the screen
  void drawLoadingProgress() const;
  void cancel();

  struct Shared;
  struct DecodedImage;
  struct LoadedMaterial;

 private:
  [[nodiscard]] bool applyLoadedMaterial(lvk::IContext* ctx, const LoadedMaterial& loaded);
  [[nodiscard]] bool getOrUploadTexture(lvk::IContext* ctx, const std::optional<DecodedImage>& img, uint32_t& outIndex);

 private:
  lvk::Holder<lvk::TextureHandle> dummyWhite_;
  std::unordered_map<std::string, lvk::Holder<lvk::TextureHandle>> texturesCache_;
  std::unordered_map<uint32_t, lvk::Dimensions> textureDimensions_;
  std::vector<GpuMaterial> materials_;
  std::vector<bool> materialsAlphaTested_;
  size_t totalMaterials_ = 0;
  std::shared_ptr<Shared> shared_;
  std::vector<std::thread> workers_;
  bool syncAll_ = false;
};

} // namespace npt
