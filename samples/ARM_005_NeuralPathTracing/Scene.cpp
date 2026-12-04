/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Scene.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <minilog/minilog.h>

#include "PbrtLoader.h"
#include "SpectraData.h"

// the Rust code never fuses multiplies and adds; keep the CPU math bit-exact
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace npt {

namespace {

constexpr uint32_t kOmmRebakeIntervalFrames = 60;
constexpr const char* kStorefrontGlass[2] = {"MASTER_Glass_Exterior", "MASTER_Glass_Dirty"};
constexpr float kStorefrontMargin = 75.0f;
constexpr float kPortalPlaneCos = 0.999f;
constexpr float kPortalPlaneGap = 0.1f;
constexpr float kPortalMinFacadeArea = 0.1f;
constexpr float kPortalMinTriangleArea = 1.0e-8f;
constexpr float kPortalBoundsEpsilon = 1.0e-3f;
constexpr uint32_t kPortalMapSubsamples = 8;
constexpr float kInf = std::numeric_limits<float>::infinity();

// the parts of `spectra.rs` that `material_params()` uses
constexpr double kPlanckianMaxDistance = 0.01;

double blackbody(double lambdaNm, double temperature) {
  const double c = 299792458.0;
  const double h = 6.62606957e-34;
  const double kb = 1.3806488e-23;
  const double l = lambdaNm * 1.0e-9;
  const double x = h * c / (l * kb * temperature);
  if (x > 700.0) {
    return 0.0;
  }
  const double l2 = l * l;
  const double l5 = l2 * l2 * l;
  return 2.0 * h * c * c / (l5 * std::expm1(x)) * 1.0e-12;
}

void blackbodyXyz(double temperature, double out[3]) {
  out[0] = out[1] = out[2] = 0.0;
  for (uint32_t i = 0; i != kCieSamples; i++) {
    const double b = blackbody(double(kCieLambdaMin) + 5.0 * double(i), temperature);
    out[0] += b * kCieX[i];
    out[1] += b * kCieY[i];
    out[2] += b * kCieZ[i];
  }
  for (int i = 0; i != 3; i++) {
    out[i] *= 5.0;
  }
}

float blackbodyNormalization(double temperature) {
  double xyz[3] = {};
  blackbodyXyz(temperature, xyz);
  return xyz[1] > 0.0 ? static_cast<float>(kCieYIntegral / xyz[1]) : 0.0f;
}

std::optional<float> incandescentTemperature(const glm::vec3& rgb) {
  const double r = rgb.x;
  const double g = rgb.y;
  const double b = rgb.z;
  const double x = 0.412453 * r + 0.357580 * g + 0.180423 * b;
  const double y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
  const double z = 0.019334 * r + 0.119193 * g + 0.950227 * b;
  const double sum = x + y + z;
  if (std::isnan(sum) || sum <= 0.0) {
    return std::nullopt;
  }
  const double cx = x / sum;
  const double cy = y / sum;
  const double n = (cx - 0.3320) / (0.1858 - cy);
  const double cct = 449.0 * (n * n * n) + 3525.0 * (n * n) + 6823.3 * n + 5520.33;
  if (!(cct >= 1000.0 && cct <= 10000.0)) {
    return std::nullopt;
  }
  double bb[3] = {};
  blackbodyXyz(cct, bb);
  const double bsum = bb[0] + bb[1] + bb[2];
  const double dx = bb[0] / bsum - cx;
  const double dy = bb[1] / bsum - cy;
  const double distance = std::sqrt(dx * dx + dy * dy);
  if (distance <= kPlanckianMaxDistance) {
    return static_cast<float>(cct);
  }
  return std::nullopt;
}

bool interiorWithStreet(const ContentRoot& content, std::vector<BistroVertex>& outVertices, std::vector<CachedMaterial>& outMaterials) {
  std::vector<BistroVertex> interior;
  std::vector<CachedMaterial> interiorMaterials;
  if (!loadObjSoup(content, (std::string(kBistroInterior) + "interior.obj").c_str(), interior, interiorMaterials)) {
    return false;
  }
  prefixTexturePaths(interiorMaterials, kBistroInterior);
  std::vector<BistroVertex> vertices;
  std::vector<CachedMaterial> streetMaterials;
  if (!pbrt::loadScene(content, content.path(kPbrtBistro), "materials.pbrt", "geometry.pbrt", vertices, streetMaterials)) {
    return false;
  }
  prefixTexturePaths(streetMaterials, kPbrtBistro);
  if (streetMaterials.size() > UINT16_MAX) {
    LLOGW("Too many materials\n");
    return false;
  }
  const uint16_t offset = static_cast<uint16_t>(streetMaterials.size());
  for (BistroVertex& v : interior) {
    if (uint32_t(v.mtlIndex) + offset > UINT16_MAX) {
      LLOGW("Too many materials\n");
      return false;
    }
    v.mtlIndex = static_cast<uint16_t>(v.mtlIndex + offset);
  }
  vertices.insert(vertices.end(), interior.begin(), interior.end());
  streetMaterials.insert(streetMaterials.end(), interiorMaterials.begin(), interiorMaterials.end());
  outVertices = std::move(vertices);
  outMaterials = std::move(streetMaterials);
  return true;
}

Float3 sub3(const Float3& a, const Float3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

float dot3(const Float3& a, const Float3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Float3 cross3(const Float3& a, const Float3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Float3 axpy3(const Float3& a, float s, const Float3& b) {
  return {a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]};
}

Float3 scale3(const Float3& a, float s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}

// Rust `f32::min()`/`max()`: a NaN operand yields the other one
float minF(float a, float b) {
  return std::isnan(a) ? b : (std::isnan(b) ? a : (b < a ? b : a));
}

float maxF(float a, float b) {
  return std::isnan(a) ? b : (std::isnan(b) ? a : (b > a ? b : a));
}

// Rust `f32 as u32`: saturating, NaN maps to zero
uint32_t toU32(float v) {
  if (!(v > 0.0f)) {
    return 0;
  }
  return v >= 4294967296.0f ? UINT32_MAX : static_cast<uint32_t>(v);
}

void copy3(float dst[3], const Float3& src) {
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
}

struct Plane {
  Float3 normal;
  float offset;
  float area;
};

std::optional<Plane> planeOf(const Triangle& t) {
  const Float3 n = cross3(sub3(t[1], t[0]), sub3(t[2], t[0]));
  const float len = std::sqrt(dot3(n, n));
  if (0.5f * len <= kPortalMinTriangleArea) {
    return std::nullopt;
  }
  Float3 normal = {n[0] / len, n[1] / len, n[2] / len};
  float major = 0.0f;
  for (const float c : normal) {
    major = std::abs(c) > std::abs(major) ? c : major;
  }
  if (major < 0.0f) {
    normal = {-normal[0], -normal[1], -normal[2]};
  }
  return Plane{normal, dot3(normal, t[0]), 0.5f * len};
}

bool coveredBy(const Float3& point, const Triangle& t, const Float3& normal) {
  auto insideEdge = [&](const Float3& a, const Float3& b) { return dot3(cross3(sub3(b, a), sub3(point, a)), normal); };
  const float e[3] = {insideEdge(t[0], t[1]), insideEdge(t[1], t[2]), insideEdge(t[2], t[0])};
  const bool allNonNegative = e[0] >= 0.0f && e[1] >= 0.0f && e[2] >= 0.0f;
  const bool allNonPositive = e[0] <= 0.0f && e[1] <= 0.0f && e[2] <= 0.0f;
  return allNonNegative || allNonPositive;
}

bool isAlphaTested(const CachedMaterial& mtl) {
  return !mtl.alphaTexname.empty();
}

bool containsAny(const std::string& s, std::initializer_list<const char*> keys) {
  return std::any_of(keys.begin(), keys.end(), [&s](const char* k) { return s.find(k) != std::string::npos; });
}

std::string toLowerAscii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return s;
}

bool isFoliage(const CachedMaterial& mtl) {
  const std::string name = toLowerAscii(mtl.name);
  return mtl.model == kMaterialModelObj && isAlphaTested(mtl) && containsAny(name, {"foliage", "plants"}) &&
         !containsAny(name, {"trunk", "branch"});
}

bool isGlass(const CachedMaterial& mtl) {
  if (mtl.model == kMaterialModelObj) {
    return toLowerAscii(mtl.name).find("glass") != std::string::npos;
  }
  return mtl.model == kMaterialModelDielectric;
}

bool isFrostedGlass(const CachedMaterial& mtl) {
  if (mtl.model == kMaterialModelObj) {
    return isGlass(mtl) && containsAny(toLowerAscii(mtl.name), {"frost", "frozen"});
  }
  return isGlass(mtl) && mtl.roughness > 0.0f;
}

float pbrtAlpha(float roughness) {
  return std::sqrt(std::max(roughness, 0.0f));
}

bool isSolidGlass(const CachedMaterial& mtl) {
  return isGlass(mtl) && containsAny(toLowerAscii(mtl.name), {"bottle", "jar", "wine"});
}

bool needsAnyHit(const CachedMaterial& mtl) {
  return isAlphaTested(mtl) || (isGlass(mtl) && !isSolidGlass(mtl) && !isFrostedGlass(mtl));
}

MaterialParams materialParams(const CachedMaterial& mtl) {
  const bool hasEmission = mtl.emissive.x > 0.0f || mtl.emissive.y > 0.0f || mtl.emissive.z > 0.0f;
  const glm::vec3 emission = !mtl.emissiveTexname.empty() && !hasEmission ? glm::vec3(1.0f) : mtl.emissive;
  const bool glass = isGlass(mtl);
  uint32_t flags = 0;
  if (isAlphaTested(mtl)) {
    flags |= kMaterialAlphaTested;
  }
  if (isFoliage(mtl)) {
    flags |= kMaterialFoliage;
  }
  if (isSolidGlass(mtl)) {
    flags |= kMaterialSolidGlass;
  } else if (isFrostedGlass(mtl)) {
    flags |= kMaterialFrosted;
  } else if (glass) {
    flags |= kMaterialGlass;
  }
  const std::optional<float> temperature = hasEmission && mtl.emissiveTexname.empty() ? incandescentTemperature(mtl.emissive)
                                                                                      : std::optional<float>();
  const glm::vec3 tf = mtl.transmissionFilter;
  const float peak = std::max(std::max(tf.x, tf.y), tf.z);
  auto transmission = [](float c) { return std::sqrt(std::clamp(c, 0.0f, 1.0f)); };
  const std::array<float, 2> coat = pbrtCoatFit(mtl.roughness);
  const glm::vec3 f0 = mtl.conductorF0;
  return MaterialParams{
      .emission = {emission.x, emission.y, emission.z, 0.0f},
      .ior = mtl.ior,
      .dissolve = mtl.dissolve,
      .flags = flags,
      .alpha = std::sqrt(2.0f / (std::max(mtl.shininess, 0.0f) + 2.0f)),
      .transmission = {peak > 0.0f ? transmission(tf.x / peak) : 1.0f,
                       peak > 0.0f ? transmission(tf.y / peak) : 1.0f,
                       peak > 0.0f ? transmission(tf.z / peak) : 1.0f,
                       peak > 0.0f ? transmission(1.0f) : 1.0f},
      .emissionSpectrum = {temperature ? *temperature : 0.0f,
                           temperature ? blackbodyNormalization(double(*temperature)) : 0.0f,
                           0.0f,
                           0.0f},
      .model = mtl.model,
      .coatAlpha = pbrtAlpha(mtl.roughness),
      .conductorAlpha = mtl.model == kMaterialModelCoatedConductor ? pbrtAlpha(mtl.conductorRoughness) : 0.0f,
      .padding = 0.0f,
      .conductorF0 = {f0.x, f0.y, f0.z, f0.x + f0.y + f0.z > 0.0f ? 1.0f : 0.0f},
      .coat = {coat[0], coat[1], 0.0f, 0.0f},
  };
}

lvk::AccelStructDesc tlasDesc(lvk::BufferHandle instances, uint32_t count, bool allowUpdate) {
  return lvk::AccelStructDesc{
      .type = lvk::AccelStructType_TLAS,
      .geometryType = lvk::AccelStructGeomType_Instances,
      .instancesBuffer = instances,
      .buildRange = {.primitiveCount = count},
      .buildFlags = static_cast<uint8_t>(lvk::AccelStructBuildFlagBits_PreferFastTrace |
                                         (allowUpdate ? lvk::AccelStructBuildFlagBits_AllowUpdate : 0)),
      .debugName = "restir: TLAS",
  };
}

lvk::Holder<lvk::BufferHandle> createInstancesBuffer(lvk::IContext* ctx, const std::vector<lvk::AccelStructInstance>& instances) {
  return ctx->createBuffer({
      .usage = lvk::BufferUsageBits_AccelStructBuildInputReadOnly,
      .storage = lvk::StorageType_Device,
      .size = instances.size() * sizeof(lvk::AccelStructInstance),
      .data = instances.data(),
      .debugName = "Buffer: TLAS instances",
  });
}

} // namespace

const float kPbrtCoatFit[9][3] = {
    {0.0f, 0.545f, 0.986f},
    {0.01f, 0.515f, 1.032f},
    {0.03f, 0.475f, 1.054f},
    {0.05f, 0.445f, 1.060f},
    {0.10f, 0.390f, 1.054f},
    {0.25f, 0.285f, 1.007f},
    {0.50f, 0.200f, 0.921f},
    {0.75f, 0.155f, 0.848f},
    {1.00f, 0.125f, 0.790f},
};

std::array<float, 2> pbrtCoatFit(float roughness) {
  const float r = std::clamp(roughness, 0.0f, 1.0f);
  for (size_t i = 0; i + 1 < 9; i++) {
    const float r0 = kPbrtCoatFit[i][0];
    const float f0 = kPbrtCoatFit[i][1];
    const float s0 = kPbrtCoatFit[i][2];
    const float r1 = kPbrtCoatFit[i + 1][0];
    const float f1 = kPbrtCoatFit[i + 1][1];
    const float s1 = kPbrtCoatFit[i + 1][2];
    if (r <= r1) {
      const float t = r1 > r0 ? (r - r0) / (r1 - r0) : 0.0f;
      return {f0 + (f1 - f0) * t, s0 + (s1 - s0) * t};
    }
  }
  return {0.125f, 0.790f};
}

std::vector<PortalRecord> portalRecords(const std::vector<Triangle>& triangles) {
  std::vector<PortalRecord> records;
  float cdf = 0.0f;
  for (const Triangle& t : triangles) {
    const Float3 e1 = sub3(t[1], t[0]);
    const Float3 e2 = sub3(t[2], t[0]);
    const Float3 n = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    const float area = 0.5f * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(area > 1.0e-8f)) {
      continue;
    }
    cdf += area;
    PortalRecord record = {.area = area, .cdf = cdf};
    copy3(record.p0, t[0]);
    copy3(record.e1, e1);
    copy3(record.e2, e2);
    records.push_back(record);
  }
  return records;
}

void groupPortals(const std::vector<Triangle>& triangles,
                  std::vector<Triangle>& outKept,
                  std::vector<PortalGroup>& outGroups,
                  std::vector<size_t>& outRejected) {
  struct Facade {
    Float3 normal;
    std::vector<float> offsets;
    std::vector<std::pair<size_t, float>> members;
    float area = 0.0f;
  };
  std::vector<Facade> facades;
  std::vector<size_t> rejected;
  for (size_t index = 0; index != triangles.size(); index++) {
    const std::optional<Plane> plane = planeOf(triangles[index]);
    if (!plane) {
      rejected.push_back(index);
      continue;
    }
    Facade* found = nullptr;
    for (Facade& f : facades) {
      const bool sameOffset =
          std::any_of(f.offsets.begin(), f.offsets.end(), [&](float o) { return std::abs(o - plane->offset) < kPortalPlaneGap; });
      if (dot3(f.normal, plane->normal) > kPortalPlaneCos && sameOffset) {
        found = &f;
        break;
      }
    }
    if (found) {
      found->offsets.push_back(plane->offset);
      found->members.emplace_back(index, plane->area);
      found->area += plane->area;
    } else {
      facades.push_back(Facade{
          .normal = plane->normal,
          .offsets = {plane->offset},
          .members = {{index, plane->area}},
          .area = plane->area,
      });
    }
  }
  std::vector<Triangle> kept;
  std::vector<PortalGroup> groups;
  for (Facade& facade : facades) {
    if (facade.area < kPortalMinFacadeArea) {
      for (const std::pair<size_t, float>& m : facade.members) {
        rejected.push_back(m.first);
      }
      continue;
    }
    std::stable_sort(facade.members.begin(),
                     facade.members.end(),
                     [](const std::pair<size_t, float>& a, const std::pair<size_t, float>& b) { return b.second < a.second; });
    const size_t first = kept.size();
    Float3 lo = {kInf, kInf, kInf};
    Float3 hi = {-kInf, -kInf, -kInf};
    const Float3 normal = facade.normal;
    for (const std::pair<size_t, float>& member : facade.members) {
      if (member.first >= triangles.size()) {
        continue;
      }
      const Triangle& t = triangles[member.first];
      const Float3 centroid = {
          (t[0][0] + t[1][0] + t[2][0]) / 3.0f,
          (t[0][1] + t[1][1] + t[2][1]) / 3.0f,
          (t[0][2] + t[1][2] + t[2][2]) / 3.0f,
      };
      const bool covered =
          std::any_of(kept.begin() + first, kept.end(), [&](const Triangle& done) { return coveredBy(centroid, done, normal); });
      if (covered) {
        continue;
      }
      for (const Float3& corner : t) {
        for (int c = 0; c != 3; c++) {
          lo[c] = minF(lo[c], corner[c]);
          hi[c] = maxF(hi[c], corner[c]);
        }
      }
      kept.push_back(t);
    }
    float nearD = kInf;
    float farD = -kInf;
    for (size_t i = first; i != kept.size(); i++) {
      for (const Float3& corner : kept[i]) {
        const float d = dot3(normal, corner);
        nearD = minF(nearD, d);
        farD = maxF(farD, d);
      }
    }
    PortalGroup group = {
        .offset = 0.5f * (nearD + farD),
        .first = first > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(first),
        .count = kept.size() - first > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(kept.size() - first),
        .halfThickness = 0.5f * (farD - nearD) + kPortalBoundsEpsilon,
    };
    copy3(group.normal, normal);
    copy3(group.lo, lo);
    copy3(group.hi, hi);
    groups.push_back(group);
  }
  outKept = std::move(kept);
  outGroups = std::move(groups);
  outRejected = std::move(rejected);
}

PortalMap buildPortalMap(const Portals& portals) {
  const Float3 center = {
      0.5f * (portals.lo[0] + portals.hi[0]),
      0.5f * (portals.lo[1] + portals.hi[1]),
      0.5f * (portals.lo[2] + portals.hi[2]),
  };
  const float texel = kPortalMapTexel;
  const uint32_t steps = kPortalMapSubsamples;
  PortalMap map;
  for (size_t index = 0; index != portals.groups.size(); index++) {
    const PortalGroup& group = portals.groups[index];
    const Float3 n = {group.normal[0], group.normal[1], group.normal[2]};
    const Float3 reference = std::abs(n[1]) < 0.9f ? Float3{0.0f, 1.0f, 0.0f} : Float3{1.0f, 0.0f, 0.0f};
    const Float3 c = cross3(reference, n);
    const float len = maxF(std::sqrt(dot3(c, c)), 1.0e-12f);
    const Float3 u = {c[0] / len, c[1] / len, c[2] / len};
    const Float3 v = cross3(n, u);
    const Float3 outward = dot3(n, center) > group.offset ? Float3{-n[0], -n[1], -n[2]} : n;
    const size_t first = group.first;
    const size_t last = first + group.count;
    const bool inRange = last <= portals.triangles.size();
    const Triangle* tris = inRange ? portals.triangles.data() + first : nullptr;
    const size_t numTris = inRange ? group.count : 0;
    float umin = kInf;
    float umax = -kInf;
    float vmin = kInf;
    float vmax = -kInf;
    for (size_t t = 0; t != numTris; t++) {
      for (const Float3& corner : tris[t]) {
        umin = minF(umin, dot3(corner, u));
        umax = maxF(umax, dot3(corner, u));
        vmin = minF(vmin, dot3(corner, v));
        vmax = maxF(vmax, dot3(corner, v));
      }
    }
    if (!(umin <= umax && vmin <= vmax)) {
      map.groups.push_back(PortalMapGroup{});
      continue;
    }
    const uint32_t nu = std::max(toU32(std::ceil((umax - umin) / texel)), 1u);
    const uint32_t nv = std::max(toU32(std::ceil((vmax - vmin) / texel)), 1u);
    const Float3 origin = axpy3(axpy3(scale3(n, group.offset), umin, u), vmin, v);
    const uint32_t gridBase = map.grid.size() > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(map.grid.size());
    for (uint32_t iv = 0; iv != nv; iv++) {
      for (uint32_t iu = 0; iu != nu; iu++) {
        bool covered = false;
        for (uint32_t k = 0; k != steps * steps && !covered; k++) {
          const float a = (float(iu) + (float(k % steps) + 0.5f) / float(steps)) * texel;
          const float b = (float(iv) + (float(k / steps) + 0.5f) / float(steps)) * texel;
          const Float3 p = axpy3(axpy3(origin, a, u), b, v);
          for (size_t t = 0; t != numTris && !covered; t++) {
            covered = coveredBy(p, tris[t], n);
          }
        }
        if (covered) {
          map.grid.push_back(map.texels.size() > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(map.texels.size()));
          PortalTexel texelRecord = {.group = static_cast<uint32_t>(index)};
          copy3(texelRecord.corner, axpy3(axpy3(origin, float(iu) * texel, u), float(iv) * texel, v));
          map.texels.push_back(texelRecord);
        } else {
          map.grid.push_back(UINT32_MAX);
        }
      }
    }
    PortalMapGroup mapGroup = {.gridBase = gridBase, .nu = nu, .nv = nv, .texel = texel};
    copy3(mapGroup.origin, origin);
    copy3(mapGroup.u, u);
    copy3(mapGroup.v, v);
    copy3(mapGroup.outward, outward);
    map.groups.push_back(mapGroup);
  }
  return map;
}

void splitStorefrontPortals(const std::vector<BistroVertex>& vertices,
                            const std::vector<uint32_t>& indices,
                            const std::vector<CachedMaterial>& materials,
                            std::vector<uint32_t>& outKept,
                            Portals& outPortals) {
  Float3 lo = {kInf, kInf, kInf};
  Float3 hi = {-kInf, -kInf, -kInf};
  auto materialOf = [&materials](const BistroVertex& v) -> const CachedMaterial* {
    return v.mtlIndex < materials.size() ? &materials[v.mtlIndex] : nullptr;
  };
  for (const BistroVertex& v : vertices) {
    const CachedMaterial* m = materialOf(v);
    const bool isInterior = m && m->model == kMaterialModelObj && !m->name.empty();
    if (!isInterior) {
      continue;
    }
    for (int c = 0; c != 3; c++) {
      lo[c] = minF(lo[c], v.position[c] - kStorefrontMargin);
      hi[c] = maxF(hi[c], v.position[c] + kStorefrontMargin);
    }
  }
  auto isStorefront = [&](const BistroVertex& v) {
    const CachedMaterial* m = materialOf(v);
    return m &&
           std::any_of(std::begin(kStorefrontGlass), std::end(kStorefrontGlass), [m](const char* g) { return m->name.rfind(g, 0) == 0; });
  };
  auto isInside = [&](const BistroVertex& v) {
    for (int c = 0; c != 3; c++) {
      if (!(v.position[c] > lo[c] && v.position[c] < hi[c])) {
        return false;
      }
    }
    return true;
  };
  std::vector<uint32_t> kept;
  kept.reserve(indices.size());
  std::vector<Triangle> candidates;
  std::vector<std::array<uint32_t, 3>> candidateIndices;
  for (size_t i = 0; i + 3 <= indices.size(); i += 3) {
    const std::array<uint32_t, 3> tri = {indices[i], indices[i + 1], indices[i + 2]};
    const bool allExist = tri[0] < vertices.size() && tri[1] < vertices.size() && tri[2] < vertices.size();
    if (allExist && std::all_of(tri.begin(), tri.end(), [&](uint32_t k) { return isStorefront(vertices[k]) && isInside(vertices[k]); })) {
      Triangle t;
      for (int k = 0; k != 3; k++) {
        const float* p = vertices[tri[k]].position;
        t[k] = {p[0] * kSceneScale, p[1] * kSceneScale, p[2] * kSceneScale};
      }
      candidates.push_back(t);
      candidateIndices.push_back(tri);
      continue;
    }
    kept.insert(kept.end(), tri.begin(), tri.end());
  }
  std::vector<Triangle> triangles;
  std::vector<PortalGroup> groups;
  std::vector<size_t> rejected;
  groupPortals(candidates, triangles, groups, rejected);
  for (const size_t index : rejected) {
    if (index < candidateIndices.size()) {
      kept.insert(kept.end(), candidateIndices[index].begin(), candidateIndices[index].end());
    }
  }
  outKept = std::move(kept);
  outPortals = Portals{
      .triangles = std::move(triangles),
      .groups = std::move(groups),
      .lo = scale3(lo, kSceneScale),
      .hi = scale3(hi, kSceneScale),
  };
}

const char* locationTextures(BistroLocation location) {
  return location == BistroLocation::Exterior ? kPbrtBistro : "";
}

const char* locationCache(BistroLocation location) {
  return location == BistroLocation::Exterior ? "restir_exterior_pbrt.data" : "restir_bistro_interior_street.data";
}

const char* locationName(BistroLocation location) {
  return location == BistroLocation::Exterior ? "Bistro exterior" : "Bistro interior";
}

bool loadLocation(BistroLocation location, const ContentRoot& content, BistroScene& outScene) {
  if (location == BistroLocation::Exterior) {
    return BistroScene::loadOrBuild(
        content,
        locationCache(location),
        [](const ContentRoot& c, std::vector<BistroVertex>& v, std::vector<CachedMaterial>& m) {
          return pbrt::loadScene(c, c.path(kPbrtBistro), "materials.pbrt", "geometry.pbrt", v, m);
        },
        outScene);
  }
  return BistroScene::loadOrBuild(content, locationCache(location), interiorWithStreet, outScene);
}

// GpuScene

BlasChunks GpuScene::chunks(uint32_t firstTriangle, uint32_t count, bool opaque, bool withMicromap) const {
  const bool hasMicromap = withMicromap && omm;
  return BlasChunks{
      .vertexBuffer = vertices,
      .numVertices = numVertices_,
      .indexBuffer = indices,
      .firstTriangle = firstTriangle,
      .numTriangles = count,
      .opaque = opaque,
      .micromap = hasMicromap ? lvk::AccelStructHandle(omm->micromap) : lvk::AccelStructHandle{},
      .micromapIndices = hasMicromap ? lvk::BufferHandle(omm->bake.indices) : lvk::BufferHandle{},
      .micromapUsages = hasMicromap ? omm->usage : nullptr,
      .micromapNumUsages = hasMicromap ? 1u : 0u,
      .sceneScale = kSceneScale,
      .debugName = opaque ? "restir: BLAS (opaque)" : "restir: BLAS (alpha tested)",
  };
}

bool GpuScene::load(lvk::IContext* ctx, const ShaderLibrary& shaders, const ContentRoot& content, BistroLocation loc) {
  BistroScene scene;
  if (!loadLocation(loc, content, scene)) {
    return false;
  }
  location = loc;

  std::vector<uint32_t> sceneIndices;
  Portals portalData;
  if (location == BistroLocation::Interior) {
    splitStorefrontPortals(scene.vertices, scene.indices, scene.cachedMaterials, sceneIndices, portalData);
  } else {
    sceneIndices = scene.indices;
  }

  std::vector<bool> alpha;
  alpha.reserve(scene.cachedMaterials.size());
  for (const CachedMaterial& mtl : scene.cachedMaterials) {
    alpha.push_back(needsAnyHit(mtl));
  }
  auto materialFlag = [&scene](const std::vector<bool>& flags, uint32_t firstVertex) {
    if (firstVertex >= scene.vertices.size()) {
      return false;
    }
    const uint16_t mtl = scene.vertices[firstVertex].mtlIndex;
    return mtl < flags.size() && flags[mtl];
  };
  std::vector<uint32_t> indexData;
  indexData.reserve(scene.indices.size());
  std::vector<uint32_t> testedIndices;
  for (size_t i = 0; i + 3 <= sceneIndices.size(); i += 3) {
    std::vector<uint32_t>& dst = materialFlag(alpha, sceneIndices[i]) ? testedIndices : indexData;
    dst.insert(dst.end(), sceneIndices.begin() + i, sceneIndices.begin() + i + 3);
  }
  if (indexData.size() / 3 > UINT32_MAX || (indexData.size() + testedIndices.size()) / 3 > UINT32_MAX ||
      scene.vertices.size() > UINT32_MAX) {
    LLOGW("The scene is too large\n");
    return false;
  }
  numOpaque = static_cast<uint32_t>(indexData.size() / 3);
  indexData.insert(indexData.end(), testedIndices.begin(), testedIndices.end());
  numTriangles = static_cast<uint32_t>(indexData.size() / 3);
  numVertices_ = static_cast<uint32_t>(scene.vertices.size());

  const lvk::BufferUsageFlags geometryUsage = lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_AccelStructBuildInputReadOnly;
  vertices = ctx->createBuffer({
      .usage = geometryUsage,
      .storage = lvk::StorageType_Device,
      .size = scene.vertices.size() * sizeof(BistroVertex),
      .data = scene.vertices.data(),
      .debugName = "Buffer: Bistro vertices",
  });
  indices = ctx->createBuffer({
      .usage = geometryUsage,
      .storage = lvk::StorageType_Device,
      .size = indexData.size() * sizeof(uint32_t),
      .data = indexData.data(),
      .debugName = "Buffer: Bistro indices",
  });
  if (!vertices.valid() || !indices.valid()) {
    LLOGW("Cannot create the Bistro geometry buffers\n");
    return false;
  }
  if (!streamer.start(ctx, scene.cachedMaterials, content, locationTextures(location), true)) {
    return false;
  }
  materials =
      createStorageBuffer(ctx, streamer.materials().size() * sizeof(GpuMaterial), streamer.materials().data(), "Buffer: Bistro materials");
  std::vector<MaterialParams> paramsData;
  paramsData.reserve(scene.cachedMaterials.size());
  for (const CachedMaterial& mtl : scene.cachedMaterials) {
    paramsData.push_back(materialParams(mtl));
  }
  params = createStorageBuffer(ctx, paramsData.size() * sizeof(MaterialParams), paramsData.data(), "Buffer: Bistro material parameters");
  if (!materials.valid() || !params.valid()) {
    LLOGW("Cannot create the Bistro material buffers\n");
    return false;
  }
  geometry = SceneGeometry{
      .vertices = ctx->gpuAddress(vertices),
      .indices = ctx->gpuAddress(indices),
      .materials = ctx->gpuAddress(materials),
      .params = ctx->gpuAddress(params),
      .numTriangles = numTriangles,
      .sceneScale = kSceneScale,
  };
  if (!lights.init(ctx, shaders, numTriangles)) {
    return false;
  }
  std::vector<bool> emissive;
  emissive.reserve(paramsData.size());
  for (const MaterialParams& p : paramsData) {
    emissive.push_back(p.emission[0] > 0.0f || p.emission[1] > 0.0f || p.emission[2] > 0.0f);
  }
  std::vector<uint32_t> emissiveTriangles;
  for (uint32_t t = 0; t != numTriangles; t++) {
    if (materialFlag(emissive, indexData[size_t(t) * 3])) {
      emissiveTriangles.push_back(t);
    }
  }
  if (!lightTree.init(ctx, shaders, emissiveTriangles, numTriangles)) {
    return false;
  }
  const uint32_t numAlpha = numTriangles - numOpaque;
  if (ctx->supportsOpacityMicromap() && numAlpha > 0) {
    omm = std::make_unique<OpacityMicromaps>();
    if (!omm->init(ctx, shaders, geometry, numOpaque, numAlpha)) {
      return false;
    }
  }

  LLOGL("[restir] %s: %u triangles, %u alpha tested, %u emissive, opacity micromaps %s\n",
        locationName(location),
        numTriangles,
        numAlpha,
        lightTree.count,
        omm ? "baked on the GPU" : "not supported, any-hit only");

  instances_.clear();
  if (!createBlasChunks(ctx, chunks(0, numOpaque, true, false), opaqueBlas_, instances_)) {
    return false;
  }
  numOpaqueInstances_ = static_cast<uint32_t>(instances_.size());
  const BlasChunks alphaChunks = chunks(numOpaque, numAlpha, false, true);
  std::vector<std::pair<uint32_t, uint32_t>> alphaRanges;
  std::vector<lvk::Holder<lvk::AccelStructHandle>> alphaHandles;
  if (!blasChunkRanges(ctx, alphaChunks, alphaRanges) || !createBlasChunks(ctx, alphaChunks, alphaHandles, instances_)) {
    return false;
  }
  alphaBlas_.clear();
  for (size_t i = 0; i != alphaHandles.size() && i != alphaRanges.size(); i++) {
    alphaBlas_.emplace_back(std::move(alphaHandles[i]), alphaRanges[i]);
  }
  numInstances_ = static_cast<uint32_t>(instances_.size());
  tlasInstances_ = createInstancesBuffer(ctx, instances_);
  if (!tlasInstances_.valid()) {
    LLOGW("Cannot create the TLAS instances\n");
    return false;
  }
  // with opacity micromaps the TLAS is refit by cmdUpdateTLAS() after the alpha-tested BLASes are rebuilt
  tlas = ctx->createAccelerationStructure(tlasDesc(tlasInstances_, numInstances_, omm != nullptr));
  if (!tlas.valid()) {
    LLOGW("Cannot create the TLAS\n");
    return false;
  }

  const std::vector<PortalRecord> records = portalRecords(portalData.triangles);
  portals.reset();
  if (!records.empty() && !portalData.groups.empty()) {
    const PortalMap map = buildPortalMap(portalData);
    LLOGL("[restir] %zu window portal triangles on %zu facades, %zu light field texels\n",
          records.size(),
          portalData.groups.size(),
          map.texels.size());
    const PortalTexel noTexel = {};
    const uint32_t noGrid = UINT32_MAX;
    PortalBuffers buffers = {
        .triangles = createStorageBuffer(ctx, records.size() * sizeof(PortalRecord), records.data(), "Buffer: window portals"),
        .count = static_cast<uint32_t>(records.size()),
        .groups = createStorageBuffer(
            ctx, portalData.groups.size() * sizeof(PortalGroup), portalData.groups.data(), "Buffer: window portal facades"),
        .groupCount = static_cast<uint32_t>(portalData.groups.size()),
        .mapGroups =
            createStorageBuffer(ctx, map.groups.size() * sizeof(PortalMapGroup), map.groups.data(), "Buffer: window light field facades"),
        .mapGrid = map.grid.empty()
                       ? createStorageBuffer(ctx, sizeof(uint32_t), &noGrid, "Buffer: window light field grid")
                       : createStorageBuffer(ctx, map.grid.size() * sizeof(uint32_t), map.grid.data(), "Buffer: window light field grid"),
        .mapTexels =
            map.texels.empty()
                ? createStorageBuffer(ctx, sizeof(PortalTexel), &noTexel, "Buffer: window light field texels")
                : createStorageBuffer(ctx, map.texels.size() * sizeof(PortalTexel), map.texels.data(), "Buffer: window light field texels"),
        .texelCount = static_cast<uint32_t>(map.texels.size()),
    };
    if (!buffers.triangles.valid() || !buffers.groups.valid() || !buffers.mapGroups.valid() || !buffers.mapGrid.valid() ||
        !buffers.mapTexels.valid()) {
      LLOGW("Cannot create the window portal buffers\n");
      return false;
    }
    portals = std::move(buffers);
  }
  portalBounds[0][0] = portalData.lo[0];
  portalBounds[0][1] = portalData.lo[1];
  portalBounds[0][2] = portalData.lo[2];
  portalBounds[0][3] = 0.0f;
  portalBounds[1][0] = portalData.hi[0];
  portalBounds[1][1] = portalData.hi[1];
  portalBounds[1][2] = portalData.hi[2];
  portalBounds[1][3] = 0.0f;

  lightsDirty_ = true;
  ommDirty_ = true;
  ommBaked_ = false;
  ommStage_ = OmmStage_Idle;
  framesSinceBake_ = 0;
  return true;
}

bool GpuScene::rebuildAlphaBlas(lvk::IContext* ctx) {
  for (size_t i = 0; i != alphaBlas_.size(); i++) {
    const std::pair<uint32_t, uint32_t> range = alphaBlas_[i].second;
    lvk::Holder<lvk::AccelStructHandle> blas =
        ctx->createAccelerationStructure(chunks(range.first, range.second, false, true).desc(range.first, range.second));
    if (!blas.valid()) {
      LLOGW("Cannot rebuild an alpha-tested BLAS\n");
      return false;
    }
    instances_[numOpaqueInstances_ + i].accelerationStructureReference = ctx->gpuAddress(blas);
    alphaBlas_[i].first = std::move(blas);
  }
  // a new buffer: an in-flight TLAS update may still read the previous one
  lvk::Holder<lvk::BufferHandle> instancesBuffer = createInstancesBuffer(ctx, instances_);
  if (!instancesBuffer.valid()) {
    LLOGW("Cannot create the TLAS instances\n");
    return false;
  }
  tlasInstances_ = std::move(instancesBuffer);
  return true;
}

std::optional<bool> GpuScene::update(lvk::IContext* ctx) {
  const std::optional<bool> changed = streamer.processLoadedTextures(ctx, materials);
  if (!changed) {
    return std::nullopt;
  }
  lightsDirty_ |= *changed;
  ommDirty_ |= *changed && omm;
  framesSinceBake_ = framesSinceBake_ == UINT32_MAX ? UINT32_MAX : framesSinceBake_ + 1;
  if (ommStage_ == OmmStage_Baked && omm) {
    // the command buffer with the bake was submitted in the previous frame; these builds run after it on the same queue
    if (!omm->rebuildMicromap(ctx) || !rebuildAlphaBlas(ctx)) {
      return std::nullopt;
    }
    ommStage_ = OmmStage_Rebuilt;
  }
  return changed;
}

bool GpuScene::recordOpacity(lvk::ICommandBuffer& cmd) {
  if (ommStage_ == OmmStage_Rebuilt) {
    cmd.cmdUpdateTLAS(tlas, tlasInstances_);
    cmd.cmdBarrier({
        .srcStages = lvk::PipelineStageBits_AccelStructBuild,
        .srcAccess = lvk::AccessBits_AccelStructWrite,
        .dstStages = lvk::PipelineStageBits_RayTracing | lvk::PipelineStageBits_Compute,
        .dstAccess = lvk::AccessBits_AccelStructRead,
    });
    ommStage_ = OmmStage_Idle;
    return true;
  }
  if (ommStage_ != OmmStage_Idle) {
    return false;
  }
  const bool streaming = streamer.numRemaining() > 0;
  const bool throttled = ommBaked_ && streaming && framesSinceBake_ < kOmmRebakeIntervalFrames;
  if (!ommDirty_ || throttled || !omm) {
    return false;
  }
  omm->recordBake(cmd);
  ommDirty_ = false;
  ommBaked_ = true;
  framesSinceBake_ = 0;
  ommStage_ = OmmStage_Baked;
  return false;
}

bool GpuScene::recordLights(lvk::ICommandBuffer& cmd) {
  if (!lightsDirty_) {
    return false;
  }
  lights.record(cmd, geometry, 0);
  lightTree.record(cmd, geometry, 0);
  lightsDirty_ = false;
  return true;
}

} // namespace npt
