#ifndef RESTIR_DI_GLSL
#define RESTIR_DI_GLSL

#extension GL_EXT_ray_query : require

#include "pathtracer.glsl"

const uint kLightNone = 0xFFFFFFFFu;
const uint kLightTriangle = 0u;
const uint kLightEnvironment = 1u;
const uint kLightSun = 2u;
const uint kNoSurface = 0xFFFFFFFFu;
const float kTemporalHistory = 20.0;
const uint kMaxNeighbors = 8u;

vec3 reservoirSelectProbabilities() {
  vec3 p = lightSelectProbabilities();
  float total = p.y + p.z;
  return total > 0.0 ? vec3(0.0, p.y / total, p.z / total) : vec3(0.0);
}

Reservoir emptyReservoir() {
  return Reservoir(kLightNone, 0.0, 0.0, 0.0, vec3(0.0), 0.0);
}

uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

struct Rng {
  uint state;
};

Rng makeRng(uint pixel, uint pass) {
  return Rng(pcgHash(pixel ^ pcgHash(pc.frame.f.sampleIndex * 9781u + pass * 6271u + pc.frame.f.frameSeed)));
}

float rngNext(inout Rng rng) {
  rng.state = pcgHash(rng.state);
  return float(rng.state >> 8u) * (1.0 / 16777216.0);
}

struct ShadingPoint {
  Surface s;
  Bsdf bsdf;
  vec3 t;
  vec3 b;
  vec3 wo;
  vec3 woLocal;
};

ShadingPoint shadingPoint(PrimarySurface ps) {
  ShadingPoint sp;
  sp.s = surfaceAt(ps.triangle, ps.bary, ps.dir);
  sp.bsdf = materialBsdfRgb(sp.s.material, sp.s.uv);
  orthonormalBasis(sp.s.ns, sp.t, sp.b);
  sp.wo = -ps.dir;
  sp.woLocal = vec3(dot(sp.wo, sp.t), dot(sp.wo, sp.b), dot(sp.wo, sp.s.ns));
  return sp;
}

struct LightEval {
  vec3 wi;
  float G;
  vec3 Le;
  uint material;
  bool distant;
  vec3 point;
  vec3 pError;
  vec3 normal;
};

bool evalLight(uint light, vec3 data, vec3 p, out LightEval le) {
  le.wi = vec3(0.0, 1.0, 0.0);
  le.G = 0.0;
  le.Le = vec3(0.0);
  le.material = 0u;
  le.distant = true;
  le.point = vec3(0.0);
  le.pError = vec3(0.0);
  le.normal = vec3(0.0, 1.0, 0.0);
  if (light == kLightNone) {
    return false;
  }
  uint type = light >> 30u;
  if (type == kLightSun) {
    le.wi = data;
    le.G = 1.0;
    le.Le = insideSunCone(pc.frame.f.skyState, data) ? pc.frame.f.skyState.s.sunRgb.rgb : vec3(0.0);
    return true;
  }
  if (type == kLightEnvironment) {
    le.wi = data;
    le.G = 1.0;
    le.Le = environmentRadiance(data);
    return true;
  }
  uint tri = light & 0x3FFFFFFFu;
  TriangleData d = fetchTriangle(tri);
  vec3 p0 = vertexPosition(d.v0);
  vec3 p1 = vertexPosition(d.v1);
  vec3 p2 = vertexPosition(d.v2);
  vec3 b = vec3(1.0 - data.x - data.y, data.x, data.y);
  vec3 q = p0 * b.x + p1 * b.y + p2 * b.z;
  vec3 ng = cross(p1 - p0, p2 - p0);
  vec3 toLight = q - p;
  float dist2 = dot(toLight, toLight);
  if (dot(ng, ng) <= 0.0 || dist2 <= 0.0) {
    return false;
  }
  le.normal = normalize(ng);
  le.wi = toLight * inversesqrt(dist2);
  le.G = abs(dot(le.normal, le.wi)) / dist2;
  le.Le = emissionRgb(d.material, interpolateUv(d, b));
  le.material = d.material;
  le.distant = false;
  le.point = q;
  le.pError = barycentricError(p0, p1, p2, b);
  return true;
}

float targetNoVisibility(ShadingPoint sp, LightEval le) {
  if (!facesLight(sp.bsdf, le.wi, sp.s.ng) || le.G <= 0.0) {
    return 0.0;
  }
  vec3 wiLocal = vec3(dot(le.wi, sp.t), dot(le.wi, sp.b), dot(le.wi, sp.s.ns));
  float pdf;
  vec4 f = bsdfEval(sp.bsdf, sp.woLocal, wiLocal, pdf);
  return max(luminance(f.rgb * abs(wiLocal.z) * le.Le * le.G), 0.0);
}

float candidateTransmittance(rayQueryEXT rq) {
  uint tri = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
  TriangleData d = fetchTriangle(tri);
  MaterialParams p = pc.frame.f.params.m[d.material];
  if ((p.flags & kMaterialGlass) != 0u) {
    vec3 p0 = vec3(d.v0.x, d.v0.y, d.v0.z);
    vec3 n = cross(vec3(d.v1.x, d.v1.y, d.v1.z) - p0, vec3(d.v2.x, d.v2.y, d.v2.z) - p0);
    float cosTheta = dot(n, n) > 0.0 ? abs(dot(normalize(n), normalize(rayQueryGetIntersectionObjectRayDirectionEXT(rq, false)))) : 1.0;
    float r = frDielectric(cosTheta, p.ior > 1.0 ? p.ior : 1.5);
    float t = 1.0 - r;
    if (r < 1.0) {
      r += t * t * r / (1.0 - r * r);
      t = 1.0 - r;
    }
    return t;
  }
  vec2 bc = rayQueryGetIntersectionBarycentricsEXT(rq, false);
  vec3 b = vec3(1.0 - bc.x - bc.y, bc.x, bc.y);
  return materialAlpha(pc.frame.f.materials.m[d.material], interpolateUv(d, b)) < 0.5 ? 1.0 : 0.0;
}

float traceTransmittance(vec3 origin, vec3 dir, float tMax) {
  rayQueryEXT rq;
  rayQueryInitializeBindless(rq, pc.frame.f.tlas, gl_RayFlagsNoneEXT, 0xFFu, origin, 0.0, dir, tMax);
  float transmittance = 1.0;
  while (rayQueryProceedEXT(rq)) {
    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
      float t = candidateTransmittance(rq);
      if (t <= 0.0) {
        rayQueryConfirmIntersectionEXT(rq);
      } else {
        transmittance *= t;
      }
    }
  }
  return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT ? transmittance : 0.0;
}

float visibility(ShadingPoint sp, LightEval le) {
  vec3 origin = offsetRayOrigin(sp.s.p, sp.s.pError, sp.s.ng, le.wi);
  if (le.distant) {
    return traceTransmittance(origin, le.wi, 1.0e30);
  }
  vec3 target = offsetRayOrigin(le.point, le.pError, le.normal, -le.wi);
  vec3 d = target - origin;
  float len = length(d);
  if (len <= 0.0) {
    return 0.0;
  }
  return traceTransmittance(origin, d / len, len * (1.0 - kShadowEpsilon));
}

float targetWithVisibility(ShadingPoint sp, uint light, vec3 data, out float T) {
  T = 0.0;
  LightEval le;
  if (!evalLight(light, data, sp.s.p, le)) {
    return 0.0;
  }
  float p = targetNoVisibility(sp, le);
  if (p <= 0.0) {
    return 0.0;
  }
  T = visibility(sp, le);
  return p * T;
}

bool validSurface(PrimarySurface ps) {
  return ps.triangle != kNoSurface;
}

float safeRatio(float a, float b) {
  return b > 0.0 ? a / b : 0.0;
}

#endif
