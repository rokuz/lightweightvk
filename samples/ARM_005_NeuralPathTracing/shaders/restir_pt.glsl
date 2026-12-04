#ifndef RESTIR_PT_GLSL
#define RESTIR_PT_GLSL

#include "restir_di.glsl"

struct PathEval {
  vec4 f;
  vec4 fSpec;
  float target;
  float cosV2;
  float dist2;
};

PathReservoir emptyPathReservoir() {
  return PathReservoir(PathSample(vec4(0.0), vec3(0.0), 0u, vec2(0.0), 0.0, 0u), 0.0, 0.0, 0.0, 0u);
}

bool pathTerminal(PathSample x) {
  return dot(x.rcDir, x.rcDir) == 0.0;
}

bool segmentVisible(Surface a, Surface b, vec3 dir) {
  vec3 origin = offsetRayOrigin(a.p, a.pError, a.ng, dir);
  vec3 target = offsetRayOrigin(b.p, b.pError, b.ng, -dir);
  vec3 d = target - origin;
  float len = length(d);
  if (len <= 0.0) {
    return false;
  }
  rayQueryEXT rq;
  rayQueryInitializeBindless(rq, pc.frame.f.tlas, gl_RayFlagsTerminateOnFirstHitEXT, 0xFFu, origin, 0.0, d / len, len * (1.0 - kShadowEpsilon));
  while (rayQueryProceedEXT(rq)) {
    if (rayQueryGetIntersectionTypeEXT(rq, false) != gl_RayQueryCandidateIntersectionTriangleEXT) {
      continue;
    }
    uint tri = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) + rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
    TriangleData td = fetchTriangle(tri);
    if ((pc.frame.f.params.m[td.material].flags & kMaterialGlass) != 0u) {
      rayQueryConfirmIntersectionEXT(rq);
      continue;
    }
    vec2 bc = rayQueryGetIntersectionBarycentricsEXT(rq, false);
    vec3 bb = vec3(1.0 - bc.x - bc.y, bc.x, bc.y);
    if (materialAlpha(pc.frame.f.materials.m[td.material], interpolateUv(td, bb)) >= 0.5) {
      rayQueryConfirmIntersectionEXT(rq);
    }
  }
  return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

bool evalPath(PrimarySurface ps, PathSample x, bool testVisibility, out PathEval e) {
  e.f = vec4(0.0);
  e.fSpec = vec4(0.0);
  e.target = 0.0;
  e.cosV2 = 0.0;
  e.dist2 = 0.0;
  if (x.valid == 0u || !validSurface(ps)) {
    return false;
  }
  Surface s1 = surfaceAt(ps.triangle, ps.bary, ps.dir);
  TriangleData d = fetchTriangle(x.rcTri);
  vec3 b = vec3(1.0 - x.rcBary.x - x.rcBary.y, x.rcBary.x, x.rcBary.y);
  vec3 p2 = vertexPosition(d.v0) * b.x + vertexPosition(d.v1) * b.y + vertexPosition(d.v2) * b.z;
  vec3 toV2 = p2 - s1.p;
  float dist2 = dot(toV2, toV2);
  if (dist2 <= kReconnectionMinDistance * kReconnectionMinDistance) {
    return false;
  }
  vec3 w = toV2 * inversesqrt(dist2);
  if (dot(w, s1.ng) <= 0.0) {
    return false;
  }
  Surface s2 = surfaceAt(x.rcTri, x.rcBary, w);
  bool terminal = pathTerminal(x);
  if ((!terminal && dot(x.rcDir, s2.ng) <= 0.0) || !reconnectableVertex(s1.material, s1.uv) || !reconnectableVertex(s2.material, s2.uv)) {
    return false;
  }
  vec4 lambda;
  vec4 lambdaPdf;
  sampleVisibleWavelengths(x.uLambda, lambda, lambdaPdf);
  Bsdf b1 = materialBsdf(s1.material, s1.uv, lambda);
  Bsdf b2 = materialBsdf(s2.material, s2.uv, lambda);
  if (!glossyKind(b1) || (!terminal && !glossyKind(b2))) {
    return false;
  }
  vec3 t1;
  vec3 bt1;
  orthonormalBasis(s1.ns, t1, bt1);
  vec3 wo1 = -ps.dir;
  float pdf;
  vec3 wi1Local = vec3(dot(w, t1), dot(w, bt1), dot(w, s1.ns));
  vec3 wo1Local = vec3(dot(wo1, t1), dot(wo1, bt1), dot(wo1, s1.ns));
  vec4 f1Full = bsdfEval(b1, wo1Local, wi1Local, pdf);
  vec4 f1 = f1Full * abs(wi1Local.z);
  vec4 f1Spec = max(f1Full - bsdfDiffusePart(b1, wo1Local, wi1Local), vec4(0.0)) * abs(wi1Local.z);
  vec3 t2;
  vec3 bt2;
  orthonormalBasis(s2.ns, t2, bt2);
  vec3 wo2 = -w;
  vec3 wi2Local = vec3(dot(x.rcDir, t2), dot(x.rcDir, bt2), dot(x.rcDir, s2.ns));
  vec4 f2 = terminal ? vec4(1.0) : bsdfEval(b2, vec3(dot(wo2, t2), dot(wo2, bt2), dot(wo2, s2.ns)), wi2Local, pdf) * abs(wi2Local.z);
  e.f = vec4(ps.weight) * f1 * f2 * x.suffix;
  e.fSpec = vec4(ps.weight) * f1Spec * f2 * x.suffix;
  e.target = luminance(abs(filmRgb(e.f, lambda, lambdaPdf)));
  e.cosV2 = abs(dot(s2.ng, w));
  e.dist2 = dist2;
  if (!(e.target > 0.0) || e.cosV2 <= 0.0) {
    return false;
  }
  if (testVisibility && !segmentVisible(s1, s2, w)) {
    e.target = 0.0;
    return false;
  }
  return true;
}

bool reconnectionGeometry(PrimarySurface ps, PathSample x, out PathEval e) {
  e.f = vec4(0.0);
  e.fSpec = vec4(0.0);
  e.target = 0.0;
  e.cosV2 = 0.0;
  e.dist2 = 0.0;
  if (x.valid == 0u || !validSurface(ps)) {
    return false;
  }
  TriangleData d1 = fetchTriangle(ps.triangle);
  vec3 a0 = vertexPosition(d1.v0);
  vec3 a1 = vertexPosition(d1.v1);
  vec3 a2 = vertexPosition(d1.v2);
  vec3 b1 = vec3(1.0 - ps.bary.x - ps.bary.y, ps.bary.x, ps.bary.y);
  vec3 p1 = a0 * b1.x + a1 * b1.y + a2 * b1.z;
  vec3 n1 = cross(a1 - a0, a2 - a0);
  TriangleData d2 = fetchTriangle(x.rcTri);
  vec3 c0 = vertexPosition(d2.v0);
  vec3 c1 = vertexPosition(d2.v1);
  vec3 c2 = vertexPosition(d2.v2);
  vec3 b2 = vec3(1.0 - x.rcBary.x - x.rcBary.y, x.rcBary.x, x.rcBary.y);
  vec3 p2 = c0 * b2.x + c1 * b2.y + c2 * b2.z;
  vec3 n2 = cross(c1 - c0, c2 - c0);
  vec3 toV2 = p2 - p1;
  float dist2 = dot(toV2, toV2);
  if (dist2 <= kReconnectionMinDistance * kReconnectionMinDistance || dot(n1, n1) <= 0.0 || dot(n2, n2) <= 0.0) {
    return false;
  }
  vec3 w = toV2 * inversesqrt(dist2);
  n1 = normalize(n1);
  n1 = dot(n1, ps.dir) > 0.0 ? -n1 : n1;
  n2 = normalize(n2);
  n2 = dot(n2, w) > 0.0 ? -n2 : n2;
  if (dot(w, n1) <= 0.0 || (!pathTerminal(x) && dot(x.rcDir, n2) <= 0.0)) {
    return false;
  }
  e.cosV2 = abs(dot(n2, w));
  e.dist2 = dist2;
  return e.cosV2 > 0.0;
}

const float kMaxReconnectionJacobian = 10.0;

float reconnectionJacobian(PathEval from, PathEval to) {
  float j = from.cosV2 > 0.0 && to.dist2 > 0.0 ? (to.cosV2 / from.cosV2) * (from.dist2 / to.dist2) : 0.0;
  return j * kMaxReconnectionJacobian >= 1.0 && j <= kMaxReconnectionJacobian ? j : 0.0;
}

vec3 pathRadiance(PrimarySurface ps, PathReservoir r, out vec3 specular) {
  specular = vec3(0.0);
  PathEval e;
  if (!(r.W > 0.0) || !evalPath(ps, r.s, false, e)) {
    return vec3(0.0);
  }
  vec4 lambda;
  vec4 lambdaPdf;
  sampleVisibleWavelengths(r.s.uLambda, lambda, lambdaPdf);
  specular = filmRgb(e.fSpec, lambda, lambdaPdf) * r.W;
  return filmRgb(e.f - e.fSpec, lambda, lambdaPdf) * r.W;
}

#endif
