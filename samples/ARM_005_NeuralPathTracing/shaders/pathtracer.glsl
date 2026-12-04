#ifndef RESTIR_PATHTRACER_GLSL
#define RESTIR_PATHTRACER_GLSL

#include "wavefront.glsl"
#include "spectrum.glsl"
#include "sampler.glsl"
#include "bsdf.glsl"
#include "sky.glsl"

const uint kDimWavelength = 0u;
const uint kDimFilm = 1u;
const uint kDimLens = 3u;
const uint kDimFirstBounce = 5u;
const uint kDimsPerBounce = 8u;
const uint kDimLightChoice = 0u;
const uint kDimLightPoint = 1u;
const uint kDimLobe = 3u;
const uint kDimDirection = 4u;
const uint kDimRoulette = 6u;
const float kMinF0 = 0.02;
const float kMaxCoatF0 = 0.15;
const float kFrostedAlpha = 0.5;

struct Surface {
  vec3 p;
  vec3 pError;
  vec3 nv;
  bool front;
  vec3 ng;
  vec3 ns;
  vec2 uv;
  float area;
  uint material;
};

float gConeLength = -1.0;
bool gHasUvGradients = false;
vec2 gUvDx = vec2(0.0);
vec2 gUvDy = vec2(0.0);
float gNormalVariance = 0.0;

float cameraTanHalfFovY() {
  vec2 size = vec2(pc.frame.f.size);
  if (pc.frame.f.cameraModel == kCameraLens && pc.frame.f.cameraState.s.focalLength > 0.0) {
    float x = sqrt(pc.frame.f.filmDiagonal * pc.frame.f.filmDiagonal / (1.0 + (size.y / size.x) * (size.y / size.x)));
    return 0.5 * x * size.y / size.x / pc.frame.f.cameraState.s.focalLength;
  }
  return pc.frame.f.camPos.w;
}

vec4 materialTexture(uint texture, vec2 uv) {
  if (gHasUvGradients) {
    return textureBindless2DGrad(texture, pc.frame.f.linearSampler, uv, gUvDx, gUvDy);
  }
  return textureBindless2DLod(texture, pc.frame.f.linearSampler, uv, 0.0);
}

bool coneUvGradients(float length, vec3 dir, vec3 n, vec3 p0, vec3 p1, vec3 p2, vec2 uv0, vec2 uv1, vec2 uv2, out vec2 dx, out vec2 dy) {
  dx = vec2(0.0);
  dy = vec2(0.0);
  float width = 2.0 * cameraTanHalfFovY() / float(pc.frame.f.size.y) * pc.frame.f.coneScale * length;
  vec3 e1 = p1 - p0;
  vec3 e2 = p2 - p0;
  float a11 = dot(e1, e1);
  float a12 = dot(e1, e2);
  float a22 = dot(e2, e2);
  float det = a11 * a22 - a12 * a12;
  if (!(det > 0.0) || !(width > 0.0)) {
    return false;
  }
  vec3 minor = cross(n, dir);
  minor = dot(minor, minor) > 1.0e-12 ? normalize(minor) : normalize(e1);
  vec3 major = normalize(cross(n, minor));
  vec3 axes[2] = vec3[2](minor * width, major * (width / max(abs(dot(n, dir)), 1.0e-3)));
  vec2 t1 = uv1 - uv0;
  vec2 t2 = uv2 - uv0;
  vec2 grads[2];
  for (int i = 0; i < 2; ++i) {
    float b1 = dot(axes[i], e1);
    float b2 = dot(axes[i], e2);
    float a = (a22 * b1 - a12 * b2) / det;
    float b = (a11 * b2 - a12 * b1) / det;
    grads[i] = a * t1 + b * t2;
  }
  dx = grads[0];
  dy = grads[1];
  return true;
}

PixelSampler samplerForPixel(uint pixel) {
  if (isProbe(pixel)) {
    uint i = pixel & kProbeIndexMask;
    return pixelSampler(uvec2(i & 511u, i >> 9u), uvec2(512u), pc.frame.f.cacheFrame);
  }
  return pixelSampler(pixelCoord(pixel), pc.frame.f.size, pathSampleIndex());
}

uint bounceDimension(uint depth, uint offset) {
  return kDimFirstBounce + depth * kDimsPerBounce + offset;
}

void pixelWavelengths(PixelSampler s, out vec4 lambda, out vec4 pdf) {
  sampleVisibleWavelengths(get1D(s, kDimWavelength), lambda, pdf);
}

vec3 vertexPosition(Vertex v) {
  return vec3(v.x, v.y, v.z) * pc.frame.f.sceneScale;
}

const float kMachineEpsilon = 5.96046448e-8;
const float kShadowEpsilon = 1.0e-4;

float gammaBound(float n) {
  return n * kMachineEpsilon / (1.0 - n * kMachineEpsilon);
}

vec3 barycentricError(vec3 p0, vec3 p1, vec3 p2, vec3 b) {
  return gammaBound(16.0) * (abs(b.x * p0) + abs(b.y * p1) + abs(b.z * p2));
}

float nextFloatAway(float v, float direction) {
  if (direction == 0.0 || isinf(v)) {
    return v;
  }
  if (v == 0.0) {
    v = 0.0;
  }
  uint bits = floatBitsToUint(v);
  bool up = direction > 0.0;
  if (v >= 0.0) {
    bits = up ? bits + 1u : (bits == 0u ? 0x80000001u : bits - 1u);
  } else {
    bits = up ? bits - 1u : bits + 1u;
  }
  return uintBitsToFloat(bits);
}

vec3 offsetRayOrigin(vec3 p, vec3 pError, vec3 n, vec3 w) {
  vec3 offset = dot(abs(n), pError) * n;
  if (dot(w, n) < 0.0) {
    offset = -offset;
  }
  vec3 po = p + offset;
  return vec3(nextFloatAway(po.x, offset.x), nextFloatAway(po.y, offset.y), nextFloatAway(po.z, offset.z));
}

vec3 applyNormalMap(Material m, TriangleData d, vec3 p0, vec3 p1, vec3 p2, vec2 uv, vec3 ns) {
  if (m.texNormal == 0u) {
    return ns;
  }
  vec2 uv0 = unpackHalf2x16(d.v0.uv);
  vec2 duv1 = unpackHalf2x16(d.v1.uv) - uv0;
  vec2 duv2 = unpackHalf2x16(d.v2.uv) - uv0;
  float det = duv1.x * duv2.y - duv1.y * duv2.x;
  if (abs(det) < 1.0e-12) {
    return ns;
  }
  vec3 dp1 = p1 - p0;
  vec3 dp2 = p2 - p0;
  vec3 dpdu = (duv2.y * dp1 - duv1.y * dp2) / det;
  vec3 dpdv = (duv1.x * dp2 - duv2.x * dp1) / det;
  vec3 t = dpdu - ns * dot(ns, dpdu);
  if (dot(t, t) < 1.0e-20) {
    return ns;
  }
  t = normalize(t);
  vec3 b = cross(ns, t);
  vec3 local = materialTexture(m.texNormal, uv).rgb * 2.0 - 1.0;
  float len = length(local);
  gNormalVariance = len > 0.0 && len < 1.0 ? (1.0 - len) / len : 0.0;
  vec3 n = t * local.x + b * local.y + ns * max(local.z, 0.0);
  return dot(n, n) > 0.0 ? normalize(n) : ns;
}

Surface surfaceAt(uint tri, vec2 bary, vec3 dir) {
  TriangleData d = fetchTriangle(tri);
  vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
  vec3 p0 = vertexPosition(d.v0);
  vec3 p1 = vertexPosition(d.v1);
  vec3 p2 = vertexPosition(d.v2);
  Surface s;
  s.p = p0 * b.x + p1 * b.y + p2 * b.z;
  s.pError = barycentricError(p0, p1, p2, b);
  s.uv = interpolateUv(d, b);
  s.material = d.material;
  vec3 ng = cross(p1 - p0, p2 - p0);
  s.area = 0.5 * length(ng);
  gHasUvGradients = false;
  gNormalVariance = 0.0;
  float coneLength = gConeLength < -1.5 ? distance(s.p, pc.frame.f.camPos.xyz) : gConeLength;
  if (coneLength >= 0.0 && s.area > 0.0) {
    gHasUvGradients = coneUvGradients(coneLength, dir, normalize(ng), p0, p1, p2, unpackHalf2x16(d.v0.uv), unpackHalf2x16(d.v1.uv), unpackHalf2x16(d.v2.uv), gUvDx, gUvDy);
  }
  s.ng = s.area > 0.0 ? normalize(ng) : -dir;
  if (dot(s.ng, dir) > 0.0) {
    s.ng = -s.ng;
  }
  vec3 ns = decodeOctahedral16(uint(d.v0.normal)) * b.x + decodeOctahedral16(uint(d.v1.normal)) * b.y + decodeOctahedral16(uint(d.v2.normal)) * b.z;
  ns = dot(ns, ns) > 0.0 ? normalize(ns) : (s.area > 0.0 ? normalize(ng) : s.ng);
  s.front = dot(ns, dir) < 0.0;
  vec3 mapped = applyNormalMap(pc.frame.f.materials.m[d.material], d, p0, p1, p2, s.uv, ns);
  if (dot(ns, s.ng) < 0.0) {
    ns = -ns;
    mapped = -mapped;
  }
  s.nv = ns;
  s.ns = mapped;
  return s;
}

vec3 materialAlbedo(Material m, vec2 uv) {
  vec3 albedo = m.diffuse.rgb;
  if (m.texDiffuse != 0u) {
    albedo *= srgbToLinear(materialTexture(m.texDiffuse, uv).rgb);
  }
  return albedo;
}

vec3 emissionRgb(uint material, vec2 uv) {
  MaterialParams p = pc.frame.f.params.m[material];
  vec3 e = p.emission.rgb * pc.frame.f.emissionScale;
  if (max(max(e.r, e.g), e.b) <= 0.0) {
    return vec3(0.0);
  }
  Material m = pc.frame.f.materials.m[material];
  if (m.texEmissive != 0u) {
    e *= srgbToLinear(materialTexture(m.texEmissive, uv).rgb);
  }
  return e;
}

const float kLeafTransmission = 1.0;

Bsdf materialBsdfInputs(uint material, vec2 uv, out vec3 diffuse, out vec3 f0) {
  Material m = pc.frame.f.materials.m[material];
  MaterialParams p = pc.frame.f.params.m[material];
  Bsdf b;
  b.diffuse = vec4(0.0);
  b.k = vec4(0.0);
  b.alpha = 1.0;
  b.pSpecular = 0.0;
  b.eta = p.ior > 1.0 ? p.ior : 1.5;
  b.kind = kBsdfSpecularGlossy;
  b.transmit = 0.0;
  b.alphaBase = 1.0;
  b.coatInternal = 0.0;
  diffuse = vec3(0.0);
  f0 = vec3(0.0);
  if ((p.flags & kMaterialGlass) != 0u) {
    b.kind = kBsdfThinDielectric;
    return b;
  }
  if ((p.flags & kMaterialSolidGlass) != 0u) {
    b.kind = kBsdfDielectric;
    diffuse = p.transmission.rgb;
    return b;
  }
  if ((p.flags & kMaterialFrosted) != 0u) {
    b.kind = kBsdfRoughThin;
    b.alpha = max(sqrt(kFrostedAlpha * kFrostedAlpha + gNormalVariance), kMinAlpha);
    diffuse = min(materialAlbedo(m, uv), vec3(1.0));
    f0 = vec3(0.04);
    return b;
  }
  bool foliage = (p.flags & kMaterialFoliage) != 0u;
  if (p.model == kMaterialModelCoatedDiffuse && !foliage) {
    b.kind = kBsdfCoatedDiffuse;
    b.eta = 1.5;
    b.coatInternal = p.coat.x;
    float sqrtF0 = (b.eta - 1.0) / (b.eta + 1.0);
    f0 = vec3(sqrtF0 * sqrtF0);
    b.alpha = max(sqrt(p.coatAlpha * p.coatAlpha + gNormalVariance), kMinAlpha);
    diffuse = min(materialAlbedo(m, uv), vec3(1.0)) * p.coat.y;
    float coat = luminance(f0);
    float base = luminance(diffuse);
    b.pSpecular = base > 0.0 ? clamp(coat / (coat + base), 0.1, 0.9) : 1.0;
    return b;
  }
  if (p.model == kMaterialModelCoatedConductor) {
    f0 = p.conductorF0.a > 0.0 ? p.conductorF0.rgb : min(materialAlbedo(m, uv), vec3(1.0));
    f0 = max(f0, vec3(kMinF0));
    b.kind = kBsdfCoatedConductor;
    b.eta = 1.5;
    float coatAlpha = sqrt(p.coatAlpha * p.coatAlpha + gNormalVariance);
    b.alpha = coatAlpha < kSmoothAlpha ? 0.0 : max(coatAlpha, kMinAlpha);
    b.alphaBase = max(sqrt(p.conductorAlpha * p.conductorAlpha + gNormalVariance), kMinAlpha);
    float coat = 0.04;
    float base = luminance(f0) * 0.92;
    b.pSpecular = clamp(coat / (coat + base), 0.1, 0.9);
    return b;
  }
  if (p.model == kMaterialModelDiffuse) {
    diffuse = min(materialAlbedo(m, uv), vec3(1.0));
    b.pSpecular = 0.0;
    return b;
  }
  f0 = vec3(0.04);
  float alpha = p.alpha;
  if (m.texSpecular != 0u) {
    vec4 t = materialTexture(m.texSpecular, uv);
    f0 = srgbToLinear(t.rgb);
    float roughness = 1.0 - t.a;
    alpha = roughness * roughness;
  }
  f0 = max(f0, vec3(kMinF0));
  b.alpha = max(sqrt(alpha * alpha + gNormalVariance), kMinAlpha);
  vec3 albedo = materialAlbedo(m, uv);
  diffuse = albedo * (1.0 - max(max(f0.r, f0.g), f0.b));
  if ((p.flags & kMaterialFoliage) != 0u) {
    b.transmit = kLeafTransmission;
    diffuse = min(diffuse, vec3(1.0 / (1.0 + b.transmit)));
  } else if (max(max(f0.r, f0.g), f0.b) <= kMaxCoatF0) {
    float coatF0 = clamp(luminance(f0), kMinF0, kMaxCoatF0);
    float sqrtF0 = sqrt(coatF0);
    b.eta = (1.0 + sqrtF0) / (1.0 - sqrtF0);
    b.kind = kBsdfCoatedDiffuse;
    b.coatInternal = coatInternalReflectance(b.eta);
    f0 = vec3(coatF0);
    float eta2 = b.eta * b.eta;
    float outside = eta2 * (1.0 - coatInternalReflectance(b.eta)) * (1.0 - coatF0);
    diffuse = min(albedo * eta2 / (vec3(outside) + albedo * eta2 * coatInternalReflectance(b.eta)), vec3(1.0));
  }
  float s = luminance(f0);
  float dl = luminance(diffuse);
  b.pSpecular = dl > 0.0 ? clamp(s / (s + dl), 0.1, 0.9) : 1.0;
  return b;
}

bool reconnectableVertex(uint material, vec2 uv) {
  return (pc.frame.f.params.m[material].flags & (kMaterialGlass | kMaterialSolidGlass | kMaterialFoliage | kMaterialFrosted)) == 0u;
}

Bsdf materialBsdf(uint material, vec2 uv, vec4 lambda) {
  vec3 diffuse;
  vec3 f0;
  Bsdf b = materialBsdfInputs(material, uv, diffuse, f0);
  if (b.kind == kBsdfThinDielectric) {
    return b;
  }
  FloatBuffer table = pc.frame.f.rgbToSpectrum;
  if (b.kind == kBsdfDielectric) {
    b.diffuse = albedoSpectrum(table, diffuse, lambda);
    return b;
  }
  b.diffuse = albedoSpectrum(table, diffuse, lambda);
  if (b.kind == kBsdfCoatedDiffuse) {
    b.diffuse = coatedBase(b.diffuse, b.eta, b.coatInternal);
  }
  b.k = conductorAbsorptionFromReflectance(albedoSpectrum(table, f0, lambda));
  return b;
}

Bsdf materialBsdfRgb(uint material, vec2 uv) {
  vec3 diffuse;
  vec3 f0;
  Bsdf b = materialBsdfInputs(material, uv, diffuse, f0);
  b.diffuse = b.kind == kBsdfCoatedDiffuse ? coatedBase(vec4(diffuse, 0.0), b.eta, b.coatInternal) : vec4(diffuse, 0.0);
  b.k = conductorAbsorptionFromReflectance(vec4(f0, 0.0));
  return b;
}

vec4 illuminant(vec3 rgb, vec4 lambda) {
  return illuminantSpectrum(pc.frame.f.rgbToSpectrum, pc.frame.f.cie, pc.frame.f.d65Norm, rgb, lambda);
}

vec4 emissionSpectrum(uint material, vec3 rgb, vec4 lambda) {
  vec4 spectrum = pc.frame.f.params.m[material].emissionSpectrum;
  if (!(spectrum.x > 0.0)) {
    return illuminant(rgb, lambda);
  }
  float y = luminance(rgb) * spectrum.y;
  return y * vec4(blackbodyRadiance(lambda.x, spectrum.x), blackbodyRadiance(lambda.y, spectrum.x), blackbodyRadiance(lambda.z, spectrum.x), blackbodyRadiance(lambda.w, spectrum.x));
}

vec3 sensorResponse(CameraStateBuffer cam, float lambda) {
  float x = (lambda - kLambdaMin) / 5.0;
  if (!(x >= 0.0 && x <= float(kSensorCurveSamples - 1u))) {
    return vec3(0.0);
  }
  uint i = min(uint(x), kSensorCurveSamples - 2u);
  return mix(cam.s.curves[i].xyz, cam.s.curves[i + 1u].xyz, x - float(i));
}

vec3 filmRgb(vec4 value, vec4 lambda, vec4 pdf) {
  CameraStateBuffer cam = pc.frame.f.cameraState;
  vec3 sensor = vec3(0.0);
  for (uint i = 0u; i < 4u; ++i) {
    if (pdf[i] > 0.0) {
      sensor += value[i] / pdf[i] * sensorResponse(cam, lambda[i]);
    }
  }
  sensor *= 1.0 / (4.0 * kCieYIntegral);
  return vec3(dot(cam.s.outputFromSensor[0].xyz, sensor), dot(cam.s.outputFromSensor[1].xyz, sensor), dot(cam.s.outputFromSensor[2].xyz, sensor));
}

vec3 lightSelectProbabilities() {
  float sun = pc.frame.f.skyModel != 0u && pc.frame.f.skyState.s.sunVisible != 0u ? 2.0 : 0.0;
  float env = pc.frame.f.skyModel != 0u || pc.frame.f.envScale > 0.0 ? 1.0 : 0.0;
  float triangles = pc.frame.f.emissionScale > 0.0 && pc.frame.f.stats.s.totalPower > 0.0 ? 1.0 : 0.0;
  float total = sun + env + triangles;
  return total > 0.0 ? vec3(sun, env, triangles) / total : vec3(0.0);
}

float trianglePickProbability(uint tri) {
  FloatBuffer cdf = pc.frame.f.cdf;
  return cdf.f[tri] - (tri > 0u ? cdf.f[tri - 1u] : 0.0);
}

uint sampleTriangle(float u) {
  FloatBuffer cdf = pc.frame.f.cdf;
  uint lo = 0u;
  uint hi = pc.frame.f.numTriangles - 1u;
  while (lo < hi) {
    uint mid = (lo + hi) / 2u;
    if (cdf.f[mid] > u) {
      hi = mid;
    } else {
      lo = mid + 1u;
    }
  }
  return lo;
}

float triangleTreePmf(uint tri, vec3 p, vec3 n) {
  if (pc.frame.f.lightLeaves == 0u) {
    return trianglePickProbability(tri);
  }
  return lightTreePmf(pc.frame.f.lightNodes, pc.frame.f.lightLeaves, pc.frame.f.lightLeafOf.u[tri], p, n);
}

bool sampleTriangleTree(vec3 p, vec3 n, float u, out uint tri, out float pmf) {
  uint leaf;
  tri = 0u;
  if (pc.frame.f.lightLeaves == 0u) {
    tri = sampleTriangle(u);
    pmf = trianglePickProbability(tri);
    return pmf > 0.0;
  }
  if (!sampleLightTree(pc.frame.f.lightNodes, pc.frame.f.lightLeaves, p, n, u, leaf, pmf)) {
    return false;
  }
  tri = pc.frame.f.lightNodes.n[pc.frame.f.lightLeaves + leaf].pad0;
  return true;
}

float triangleLightPdf(uint tri, float area, float dist, float cosLight, vec3 pPrev, vec3 nPrev) {
  float pTri = lightSelectProbabilities().z;
  if (pTri <= 0.0 || area <= 0.0 || cosLight <= 0.0) {
    return 0.0;
  }
  return pTri * triangleTreePmf(tri, pPrev, nPrev) / area * dist * dist / cosLight;
}

vec3 sampleUniformTriangle(vec2 u) {
  float b0;
  float b1;
  if (u.x < u.y) {
    b0 = u.x / 2.0;
    b1 = u.y - b0;
  } else {
    b1 = u.y / 2.0;
    b0 = u.x - b1;
  }
  return vec3(b0, b1, 1.0 - b0 - b1);
}

const float kPortalShare = 0.5;

bool portalsActive(vec3 p) {
  return pc.frame.f.portalCount > 0u && all(greaterThan(p, pc.frame.f.portalLo.xyz)) && all(lessThan(p, pc.frame.f.portalHi.xyz));
}

bool portalGroupReached(PortalGroup g, vec3 p, vec3 dir) {
  float denom = dot(g.normal, dir);
  float height = g.offset - dot(g.normal, p);
  float t0;
  float t1;
  if (abs(denom) < 1.0e-6) {
    if (abs(height) > g.halfThickness) {
      return false;
    }
    t0 = 0.0;
    t1 = 1.0e30;
  } else {
    float ta = (height - g.halfThickness) / denom;
    float tb = (height + g.halfThickness) / denom;
    t0 = max(min(ta, tb), 0.0);
    t1 = max(ta, tb);
  }
  if (t1 <= t0) {
    return false;
  }
  vec3 invDir = 1.0 / mix(dir, vec3(1.0e-20), equal(dir, vec3(0.0)));
  vec3 s0 = (g.lo - 1.0e-3 - p) * invDir;
  vec3 s1 = (g.hi + 1.0e-3 - p) * invDir;
  vec3 near = min(s0, s1);
  vec3 far = max(s0, s1);
  float enter = max(max(near.x, near.y), max(near.z, t0));
  float exit = min(min(far.x, far.y), min(far.z, t1));
  return enter <= exit;
}

float portalPdf(vec3 p, vec3 dir) {
  PortalBuffer portals = pc.frame.f.portals;
  PortalGroupBuffer groups = pc.frame.f.portalGroups;
  uint count = pc.frame.f.portalCount;
  float total = portals.p[count - 1u].cdf;
  float pdf = 0.0;
  for (uint gi = 0u; gi < pc.frame.f.portalGroupCount; ++gi) {
  PortalGroup g = groups.g[gi];
  if (!portalGroupReached(g, p, dir)) {
    continue;
  }
  for (uint i = g.first; i < g.first + g.count; ++i) {
    Portal q = portals.p[i];
    vec3 pv = cross(dir, q.e2);
    float det = dot(q.e1, pv);
    if (abs(det) < 1.0e-12) {
      continue;
    }
    vec3 tv = p - q.p0;
    float b1 = dot(tv, pv) / det;
    vec3 qv = cross(tv, q.e1);
    float b2 = dot(dir, qv) / det;
    float t = dot(q.e2, qv) / det;
    if (b1 < 0.0 || b2 < 0.0 || b1 + b2 > 1.0 || t <= 0.0) {
      continue;
    }
    vec3 n = normalize(cross(q.e1, q.e2));
    float c = abs(dot(n, dir));
    if (c > 0.0) {
      pdf += t * t / c;
    }
  }
  }
  return total > 0.0 ? pdf / total : 0.0;
}

vec3 portalSample(vec3 p, vec2 u) {
  PortalBuffer portals = pc.frame.f.portals;
  uint count = pc.frame.f.portalCount;
  float target = u.x * portals.p[count - 1u].cdf;
  uint lo = 0u;
  uint hi = count - 1u;
  while (lo < hi) {
    uint mid = (lo + hi) / 2u;
    if (portals.p[mid].cdf < target) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  Portal q = portals.p[lo];
  float before = lo > 0u ? portals.p[lo - 1u].cdf : 0.0;
  float v = q.area > 0.0 ? clamp((target - before) / q.area, 0.0, kOneMinusEpsilon) : 0.5;
  vec3 b = sampleUniformTriangle(vec2(v, u.y));
  return normalize(q.p0 + q.e1 * b.y + q.e2 * b.z - p);
}

float environmentDirectionPdf(EnvPyramid pyramid, vec3 p, vec3 dir) {
  float env = envPdf(pyramid, pc.frame.f.envBase, dir);
  return portalsActive(p) ? mix(env, portalPdf(p, dir), kPortalShare) : env;
}

vec3 environmentDirectionSample(EnvPyramid pyramid, vec3 p, float uc, vec2 u, out float pdf) {
  vec3 dir;
  if (portalsActive(p) && uc < kPortalShare) {
    dir = portalSample(p, u);
  } else {
    float ignored;
    dir = envSample(pyramid, pc.frame.f.envBase, u, ignored);
  }
  pdf = environmentDirectionPdf(pyramid, p, dir);
  return dir;
}

float environmentLightPdf(vec3 p, vec3 dir) {
  float pEnv = lightSelectProbabilities().y;
  if (pEnv <= 0.0) {
    return 0.0;
  }
  return pEnv * environmentDirectionPdf(pc.frame.f.envPyramid, p, dir);
}

float sunLightPdf(vec3 dir) {
  float pSun = lightSelectProbabilities().x;
  return pSun > 0.0 && insideSunCone(pc.frame.f.skyState, dir) ? pSun * sunConePdf() : 0.0;
}


struct LightSample {
  vec3 dir;
  float pdf;
  vec3 rgb;
  bool environment;
  vec4 spectrum;
  bool spectral;
  vec3 point;
  vec3 pError;
  vec3 normal;
};

bool sampleLight(vec3 p, vec3 n, float uChoice, vec2 u, vec4 lambda, out LightSample ls) {
  ls.dir = vec3(0.0, 1.0, 0.0);
  ls.pdf = 0.0;
  ls.rgb = vec3(0.0);
  ls.environment = false;
  ls.spectrum = vec4(0.0);
  ls.spectral = false;
  ls.point = vec3(0.0);
  ls.pError = vec3(0.0);
  ls.normal = vec3(0.0, 1.0, 0.0);
  vec3 probabilities = lightSelectProbabilities();
  float pSun = probabilities.x;
  float pEnv = probabilities.y;
  float pTri = probabilities.z;
  if (uChoice < pSun) {
    SkyStateBuffer sky = pc.frame.f.skyState;
    ls.dir = sampleSunCone(sky, u);
    ls.pdf = pSun * sunConePdf();
    ls.environment = true;
    ls.spectral = true;
    ls.spectrum = sunSpectrum(sky, ls.dir, lambda);
    return true;
  }
  uChoice -= pSun;
  if (uChoice < pEnv) {
    float pdfDir;
    ls.dir = environmentDirectionSample(pc.frame.f.envPyramid, p, uChoice / pEnv, u, pdfDir);
    ls.pdf = pEnv * pdfDir;
    ls.environment = true;
    ls.rgb = environmentRadiance(ls.dir);
    return ls.pdf > 0.0;
  }
  if (pTri <= 0.0 || pc.frame.f.numTriangles == 0u) {
    return false;
  }
  float uTri = clamp((uChoice - pEnv) / pTri, 0.0, kOneMinusEpsilon);
  uint tri;
  float pick;
  if (!sampleTriangleTree(p, n, uTri, tri, pick) || pick <= 0.0) {
    return false;
  }
  TriangleData d = fetchTriangle(tri);
  vec3 p0 = vertexPosition(d.v0);
  vec3 p1 = vertexPosition(d.v1);
  vec3 p2 = vertexPosition(d.v2);
  vec3 b = sampleUniformTriangle(u);
  vec3 q = p0 * b.x + p1 * b.y + p2 * b.z;
  vec3 ng = cross(p1 - p0, p2 - p0);
  float area = 0.5 * length(ng);
  vec3 toLight = q - p;
  float dist = length(toLight);
  if (area <= 0.0 || dist <= 0.0) {
    return false;
  }
  ls.dir = toLight / dist;
  float cosLight = abs(dot(normalize(ng), ls.dir));
  if (cosLight <= 0.0) {
    return false;
  }
  ls.point = q;
  ls.pError = barycentricError(p0, p1, p2, b);
  ls.normal = normalize(ng);
  ls.pdf = pTri * pick / area * dist * dist / cosLight;
  ls.rgb = emissionRgb(d.material, interpolateUv(d, b));
  ls.spectral = true;
  ls.spectrum = emissionSpectrum(d.material, ls.rgb, lambda);
  return true;
}

#endif
