#ifndef RESTIR_CAMERA_GLSL
#define RESTIR_CAMERA_GLSL

#include "common.glsl"

const uint kMaxLensElements = 16u;
const uint kPupilBounds = 64u;
const uint kSensorCurveSamples = 95u;

struct CameraState {
  vec4 pupil[kPupilBounds];
  vec4 elements[kMaxLensElements];
  vec4 outputFromSensor[3];
  vec4 curves[kSensorCurveSamples];
  uint numElements;
  float rearZ;
  float focalLength;
  float frontZ;
  float focusMeasured;
  float stopRadius;
  uint valid;
  float exposure;
  float pupilFraction[kPupilBounds];
};

layout(scalar, buffer_reference) buffer CameraStateBuffer { CameraState s; };

bool solveQuadratic(float a, float b, float c, out float t0, out float t1) {
  t0 = 0.0;
  t1 = 0.0;
  float disc = b * b - 4.0 * a * c;
  if (disc < 0.0 || a == 0.0) {
    return false;
  }
  float root = sqrt(disc);
  float q = b < 0.0 ? -0.5 * (b - root) : -0.5 * (b + root);
  if (q == 0.0) {
    return false;
  }
  t0 = q / a;
  t1 = c / q;
  if (t0 > t1) {
    float t = t0;
    t0 = t1;
    t1 = t;
  }
  return true;
}

bool intersectSphericalElement(float radius, float zCenter, vec3 ro, vec3 rd, out float t, out vec3 n) {
  vec3 o = ro - vec3(0.0, 0.0, zCenter);
  float t0;
  float t1;
  n = vec3(0.0, 0.0, 1.0);
  t = 0.0;
  if (!solveQuadratic(dot(rd, rd), 2.0 * dot(rd, o), dot(o, o) - radius * radius, t0, t1)) {
    return false;
  }
  bool closer = (rd.z > 0.0) != (radius < 0.0);
  t = closer ? t0 : t1;
  if (t < 0.0) {
    return false;
  }
  n = normalize(o + t * rd);
  n = dot(n, -rd) < 0.0 ? -n : n;
  return true;
}

bool refractLens(vec3 wi, vec3 n, float eta, out vec3 wt) {
  wt = vec3(0.0);
  float cosI = dot(n, wi);
  if (cosI < 0.0) {
    eta = 1.0 / eta;
    cosI = -cosI;
    n = -n;
  }
  float sin2T = max(0.0, 1.0 - cosI * cosI) / (eta * eta);
  if (sin2T >= 1.0) {
    return false;
  }
  float cosT = sqrt(max(0.0, 1.0 - sin2T));
  wt = -wi / eta + (cosI / eta - cosT) * n;
  return true;
}

bool traceLensesFromFilm(CameraStateBuffer cam, vec3 o, vec3 d, out vec3 outO, out vec3 outD) {
  vec3 ro = vec3(o.xy, -o.z);
  vec3 rd = vec3(d.xy, -d.z);
  outO = o;
  outD = d;
  float elementZ = 0.0;
  for (int i = int(cam.s.numElements) - 1; i >= 0; --i) {
    vec4 e = cam.s.elements[i];
    elementZ -= e.y;
    float t;
    vec3 n = vec3(0.0, 0.0, 1.0);
    bool isStop = e.x == 0.0;
    if (isStop) {
      t = (elementZ - ro.z) / rd.z;
      if (!(t >= 0.0)) {
        return false;
      }
    } else if (!intersectSphericalElement(e.x, elementZ + e.x, ro, rd, t, n)) {
      return false;
    }
    vec3 hit = ro + t * rd;
    if (dot(hit.xy, hit.xy) > e.w * e.w) {
      return false;
    }
    ro = hit;
    if (!isStop) {
      float etaI = e.z;
      float etaT = (i > 0 && cam.s.elements[i - 1].z != 0.0) ? cam.s.elements[i - 1].z : 1.0;
      vec3 w;
      if (!refractLens(normalize(-rd), n, etaT / etaI, w)) {
        return false;
      }
      rd = w;
    }
  }
  outO = vec3(ro.xy, -ro.z);
  outD = vec3(rd.xy, -rd.z);
  return true;
}

bool traceLensesFromScene(CameraStateBuffer cam, vec3 o, vec3 d, out vec3 outO, out vec3 outD, out float stopHeight) {
  vec3 ro = vec3(o.xy, -o.z);
  vec3 rd = vec3(d.xy, -d.z);
  outO = o;
  outD = d;
  stopHeight = 0.0;
  float elementZ = -cam.s.frontZ;
  for (uint i = 0u; i < cam.s.numElements; ++i) {
    vec4 e = cam.s.elements[i];
    float t;
    vec3 n = vec3(0.0, 0.0, 1.0);
    bool isStop = e.x == 0.0;
    if (isStop) {
      t = (elementZ - ro.z) / rd.z;
      if (!(t >= 0.0)) {
        return false;
      }
    } else if (!intersectSphericalElement(e.x, elementZ + e.x, ro, rd, t, n)) {
      return false;
    }
    vec3 hit = ro + t * rd;
    if (dot(hit.xy, hit.xy) > e.w * e.w) {
      return false;
    }
    ro = hit;
    if (isStop) {
      stopHeight = length(hit.xy);
    } else {
      float etaI = (i == 0u || cam.s.elements[i - 1u].z == 0.0) ? 1.0 : cam.s.elements[i - 1u].z;
      float etaT = e.z != 0.0 ? e.z : 1.0;
      vec3 w;
      if (!refractLens(normalize(-rd), n, etaT / etaI, w)) {
        return false;
      }
      rd = w;
    }
    elementZ += e.y;
  }
  outO = vec3(ro.xy, -ro.z);
  outD = vec3(rd.xy, -rd.z);
  return true;
}

#endif
