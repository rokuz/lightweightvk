#ifndef RESTIR_BSDF_GLSL
#define RESTIR_BSDF_GLSL

#include "common.glsl"

const uint kBsdfSpecularGlossy = 0u;
const uint kBsdfThinDielectric = 1u;
const uint kBsdfDielectric = 2u;
const uint kBsdfCoatedDiffuse = 3u;
const uint kBsdfRoughThin = 4u;
const uint kBsdfCoatedConductor = 5u;
const float kMinAlpha = 0.01;

struct Bsdf {
  vec4 diffuse;
  vec4 k;
  float alpha;
  float pSpecular;
  float eta;
  uint kind;
  float transmit;
  float alphaBase;
  float coatInternal;
};

struct BsdfSample {
  vec3 wi;
  vec4 f;
  float pdf;
  bool valid;
  bool specular;
  bool transmission;
  bool glossy;
};

float powerHeuristic(float a, float b) {
  float a2 = a * a;
  float b2 = b * b;
  return a2 + b2 > 0.0 ? a2 / (a2 + b2) : 0.0;
}

void orthonormalBasis(vec3 n, out vec3 t, out vec3 b) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float c = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
  b = vec3(c, s + n.y * n.y * a, -n.y);
}

vec2 complexMul(vec2 a, vec2 b) {
  return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

vec2 complexDiv(vec2 a, vec2 b) {
  float scale = 1.0 / dot(b, b);
  return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) * scale;
}

vec2 complexSqrt(vec2 z) {
  float n = length(z);
  if (n == 0.0) {
    return vec2(0.0);
  }
  float t1 = sqrt(0.5 * (n + abs(z.x)));
  float t2 = 0.5 * z.y / t1;
  if (z.x >= 0.0) {
    return vec2(t1, t2);
  }
  return vec2(abs(t2), z.y >= 0.0 ? t1 : -t1);
}

float frComplex(float cosThetaI, vec2 eta) {
  cosThetaI = clamp(cosThetaI, 0.0, 1.0);
  float sin2ThetaI = 1.0 - cosThetaI * cosThetaI;
  vec2 sin2ThetaT = complexDiv(vec2(sin2ThetaI, 0.0), complexMul(eta, eta));
  vec2 cosThetaT = complexSqrt(vec2(1.0, 0.0) - sin2ThetaT);
  vec2 ec = eta * cosThetaI;
  vec2 rParl = complexDiv(ec - cosThetaT, ec + cosThetaT);
  vec2 etaCosT = complexMul(eta, cosThetaT);
  vec2 rPerp = complexDiv(vec2(cosThetaI, 0.0) - etaCosT, vec2(cosThetaI, 0.0) + etaCosT);
  return 0.5 * (dot(rParl, rParl) + dot(rPerp, rPerp));
}

vec4 frComplex(float cosThetaI, vec4 k) {
  return vec4(frComplex(cosThetaI, vec2(1.0, k.x)), frComplex(cosThetaI, vec2(1.0, k.y)),
              frComplex(cosThetaI, vec2(1.0, k.z)), frComplex(cosThetaI, vec2(1.0, k.w)));
}

vec4 frComplexUnderCoat(float cosThetaI, vec4 k, float coatEta) {
  float n = 1.0 / coatEta;
  return vec4(frComplex(cosThetaI, vec2(n, k.x * n)), frComplex(cosThetaI, vec2(n, k.y * n)),
              frComplex(cosThetaI, vec2(n, k.z * n)), frComplex(cosThetaI, vec2(n, k.w * n)));
}

const float kCoatExitScale = 0.44;
const float kCoatExitReturn = 0.389;

float frDielectric(float cosThetaI, float eta) {
  cosThetaI = clamp(cosThetaI, -1.0, 1.0);
  if (cosThetaI < 0.0) {
    eta = 1.0 / eta;
    cosThetaI = -cosThetaI;
  }
  float sin2ThetaT = (1.0 - cosThetaI * cosThetaI) / (eta * eta);
  if (sin2ThetaT >= 1.0) {
    return 1.0;
  }
  float cosThetaT = sqrt(max(0.0, 1.0 - sin2ThetaT));
  float rParl = (eta * cosThetaI - cosThetaT) / (eta * cosThetaI + cosThetaT);
  float rPerp = (cosThetaI - eta * cosThetaT) / (cosThetaI + eta * cosThetaT);
  return 0.5 * (rParl * rParl + rPerp * rPerp);
}

vec4 conductorAbsorptionFromReflectance(vec4 r) {
  r = clamp(r, vec4(0.0), vec4(0.9999));
  return 2.0 * sqrt(r) / sqrt(vec4(1.0) - r);
}

float trowbridgeReitzD(vec3 wm, float alpha) {
  float cos2 = wm.z * wm.z;
  float cos4 = cos2 * cos2;
  if (cos4 < 1.0e-16) {
    return 0.0;
  }
  float e = max(0.0, 1.0 - cos2) / cos2 / (alpha * alpha);
  return 1.0 / (kPi * alpha * alpha * cos4 * (1.0 + e) * (1.0 + e));
}

float trowbridgeReitzLambda(vec3 w, float alpha) {
  float cos2 = w.z * w.z;
  if (cos2 <= 0.0) {
    return 0.0;
  }
  float tan2 = max(0.0, 1.0 - cos2) / cos2;
  return 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0);
}

float trowbridgeReitzG1(vec3 w, float alpha) {
  return 1.0 / (1.0 + trowbridgeReitzLambda(w, alpha));
}

float trowbridgeReitzG(vec3 wo, vec3 wi, float alpha) {
  return 1.0 / (1.0 + trowbridgeReitzLambda(wo, alpha) + trowbridgeReitzLambda(wi, alpha));
}

float trowbridgeReitzVisiblePdf(vec3 w, vec3 wm, float alpha) {
  if (w.z == 0.0) {
    return 0.0;
  }
  return trowbridgeReitzG1(w, alpha) / abs(w.z) * trowbridgeReitzD(wm, alpha) * abs(dot(w, wm));
}

vec3 trowbridgeReitzSampleVisible(vec3 w, vec2 u, float alpha) {
  vec3 wh = normalize(vec3(alpha * w.x, alpha * w.y, w.z));
  if (wh.z < 0.0) {
    wh = -wh;
  }
  vec3 t1 = wh.z < 0.99999 ? normalize(cross(vec3(0.0, 0.0, 1.0), wh)) : vec3(1.0, 0.0, 0.0);
  vec3 t2 = cross(wh, t1);
  float r = sqrt(u.x);
  float theta = 2.0 * kPi * u.y;
  vec2 p = r * vec2(cos(theta), sin(theta));
  float h = sqrt(max(0.0, 1.0 - p.x * p.x));
  p.y = mix(h, p.y, 0.5 * (1.0 + wh.z));
  float pz = sqrt(max(0.0, 1.0 - dot(p, p)));
  vec3 nh = p.x * t1 + p.y * t2 + pz * wh;
  return normalize(vec3(alpha * nh.x, alpha * nh.y, max(1.0e-6, nh.z)));
}

vec3 sampleCosineHemisphere(vec2 u) {
  vec2 d = 2.0 * u - 1.0;
  if (d.x == 0.0 && d.y == 0.0) {
    return vec3(0.0, 0.0, 1.0);
  }
  float r;
  float theta;
  if (abs(d.x) > abs(d.y)) {
    r = d.x;
    theta = 0.25 * kPi * (d.y / d.x);
  } else {
    r = d.y;
    theta = 0.5 * kPi - 0.25 * kPi * (d.x / d.y);
  }
  vec2 p = r * vec2(cos(theta), sin(theta));
  return vec3(p, sqrt(max(0.0, 1.0 - dot(p, p))));
}

bool bsdfTransmits(Bsdf b) {
  return b.transmit > 0.0 || b.kind == kBsdfRoughThin;
}

float thinSlabReflectance(float cosTheta, float eta) {
  float r = frDielectric(abs(cosTheta), eta);
  float t = 1.0 - r;
  return r < 1.0 ? r + t * t * r / (1.0 - r * r) : 1.0;
}

vec4 roughThinEval(Bsdf b, vec3 wo, vec3 wi, out float pdf) {
  pdf = 0.0;
  if (wo.z <= 0.0 || wi.z == 0.0) {
    return vec4(0.0);
  }
  bool transmitted = wi.z < 0.0;
  vec3 wr = transmitted ? vec3(wi.xy, -wi.z) : wi;
  vec3 wm = normalize(wo + wr);
  float cosOm = abs(dot(wo, wm));
  float r = thinSlabReflectance(cosOm, b.eta);
  float lobe = trowbridgeReitzD(wm, b.alpha) * trowbridgeReitzG(wo, wr, b.alpha) / (4.0 * wo.z * wr.z);
  float lobePdf = trowbridgeReitzVisiblePdf(wo, wm, b.alpha) / (4.0 * cosOm);
  pdf = lobePdf * (transmitted ? 1.0 - r : r);
  return transmitted ? b.diffuse * (lobe * (1.0 - r)) : vec4(lobe * r);
}

bool glossyKind(Bsdf b) {
  return b.kind == kBsdfSpecularGlossy || b.kind == kBsdfCoatedDiffuse || b.kind == kBsdfCoatedConductor;
}

const float kSmoothAlpha = 1.0e-3;

bool smoothCoat(Bsdf b) {
  return b.kind == kBsdfCoatedConductor && b.alpha < kSmoothAlpha;
}

vec4 coatedConductorEval(Bsdf b, vec3 wo, vec3 wi, out float pdf) {
  pdf = 0.0;
  if (wo.z <= 0.0 || wi.z <= 0.0) {
    return vec4(0.0);
  }
  vec3 wm = wo + wi;
  if (dot(wm, wm) == 0.0) {
    return vec4(0.0);
  }
  wm = normalize(wm);
  float cosOm = abs(dot(wo, wm));
  float denom = 4.0 * wi.z * wo.z;
  bool smoothTop = smoothCoat(b);
  float coat = smoothTop ? 0.0 : trowbridgeReitzD(wm, b.alpha) * frDielectric(cosOm, b.eta) * trowbridgeReitzG(wo, wi, b.alpha) / denom;
  vec4 f0 = frComplexUnderCoat(1.0, b.k, b.eta);
  vec4 exitFraction = kCoatExitScale / (vec4(1.0) - kCoatExitReturn * f0);
  vec4 base = trowbridgeReitzD(wm, b.alphaBase) * frComplexUnderCoat(cosOm, b.k, b.eta) * exitFraction * trowbridgeReitzG(wo, wi, b.alphaBase) / denom;
  float through = (1.0 - frDielectric(wo.z, b.eta)) * (1.0 - frDielectric(wi.z, b.eta));
  float coatPdf = smoothTop ? 0.0 : trowbridgeReitzVisiblePdf(wo, wm, b.alpha);
  pdf = (b.pSpecular * coatPdf + (1.0 - b.pSpecular) * trowbridgeReitzVisiblePdf(wo, wm, b.alphaBase)) / (4.0 * cosOm);
  return vec4(coat) + base * through;
}

float coatInternalReflectance(float eta) {
  return -1.440 / (eta * eta) + 0.710 / eta + 0.668 + 0.0636 * eta;
}

float coatTransmittance(Bsdf b, float cosTheta) {
  return b.kind == kBsdfCoatedDiffuse ? 1.0 - frDielectric(abs(cosTheta), b.eta) : 1.0;
}

vec4 glossyFresnel(Bsdf b, float cosOm) {
  return b.kind == kBsdfCoatedDiffuse ? vec4(frDielectric(cosOm, b.eta)) : frComplex(cosOm, b.k);
}

vec4 coatedBase(vec4 reflectance, float eta, float internalReflectance) {
  return reflectance / (eta * eta * (vec4(1.0) - reflectance * internalReflectance));
}

vec4 bsdfEvalOneSided(Bsdf b, vec3 wo, vec3 wi, out float pdf) {
  pdf = 0.0;
  if (b.kind == kBsdfRoughThin) {
    return roughThinEval(b, wo, wi, pdf);
  }
  if (b.kind == kBsdfCoatedConductor) {
    return coatedConductorEval(b, wo, wi, pdf);
  }
  if (!glossyKind(b) || wo.z <= 0.0) {
    return vec4(0.0);
  }
  float reflectShare = 1.0 / (1.0 + b.transmit);
  if (wi.z <= 0.0) {
    if (b.transmit <= 0.0 || wi.z == 0.0) {
      return vec4(0.0);
    }
    pdf = (1.0 - b.pSpecular) * (1.0 - reflectShare) * -wi.z * kInvPi;
    return b.diffuse * (b.transmit * kInvPi);
  }
  vec4 f = b.diffuse * (kInvPi * coatTransmittance(b, wi.z) * coatTransmittance(b, wo.z));
  float pdfDiffuse = reflectShare * wi.z * kInvPi;
  vec3 wm = wo + wi;
  if (dot(wm, wm) == 0.0) {
    pdf = (1.0 - b.pSpecular) * pdfDiffuse;
    return f;
  }
  wm = normalize(wm);
  float cosOm = abs(dot(wo, wm));
  vec4 fresnel = glossyFresnel(b, cosOm);
  f += trowbridgeReitzD(wm, b.alpha) * fresnel * trowbridgeReitzG(wo, wi, b.alpha) / (4.0 * wi.z * wo.z);
  float pdfSpecular = trowbridgeReitzVisiblePdf(wo, wm, b.alpha) / (4.0 * cosOm);
  pdf = (1.0 - b.pSpecular) * pdfDiffuse + b.pSpecular * pdfSpecular;
  return f;
}

vec4 bsdfDiffusePartOneSided(Bsdf b, vec3 wo, vec3 wi) {
  if (b.kind == kBsdfRoughThin) {
    float pdf;
    return wi.z < 0.0 ? roughThinEval(b, wo, wi, pdf) : vec4(0.0);
  }
  if (b.kind == kBsdfCoatedConductor || !glossyKind(b) || wo.z <= 0.0) {
    return vec4(0.0);
  }
  if (wi.z <= 0.0) {
    return b.transmit > 0.0 && wi.z < 0.0 ? b.diffuse * (b.transmit * kInvPi) : vec4(0.0);
  }
  return b.diffuse * (kInvPi * coatTransmittance(b, wi.z) * coatTransmittance(b, wo.z));
}

vec3 specularAlbedoApprox(vec3 f0, float roughness, float cosO) {
  vec4 r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * max(cosO, 0.0))) * r.x + r.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

BsdfSample bsdfSampleOneSided(Bsdf b, vec3 wo, float uc, vec2 u) {
  BsdfSample s;
  s.valid = false;
  s.specular = false;
  s.transmission = false;
  s.glossy = false;
  s.pdf = 0.0;
  s.f = vec4(0.0);
  s.wi = vec3(0.0, 0.0, 1.0);
  if (b.kind == kBsdfThinDielectric) {
    float r = frDielectric(abs(wo.z), b.eta);
    float t = 1.0 - r;
    if (r < 1.0) {
      r += t * t * r / (1.0 - r * r);
      t = 1.0 - r;
    }
    s.specular = true;
    s.valid = abs(wo.z) > 0.0;
    if (uc < r / (r + t)) {
      s.wi = vec3(-wo.x, -wo.y, wo.z);
      s.pdf = r / (r + t);
      s.f = vec4(r / abs(s.wi.z));
    } else {
      s.wi = -wo;
      s.pdf = t / (r + t);
      s.f = vec4(t / abs(s.wi.z));
      s.transmission = true;
    }
    return s;
  }
  if (b.kind == kBsdfDielectric) {
    float cosI = abs(wo.z);
    float r = frDielectric(cosI, b.eta);
    s.specular = true;
    s.valid = cosI > 0.0;
    if (uc < r) {
      s.wi = vec3(-wo.x, -wo.y, wo.z);
      s.pdf = r;
      s.f = vec4(r / cosI);
      return s;
    }
    float sin2T = max(0.0, 1.0 - cosI * cosI) / (b.eta * b.eta);
    if (sin2T >= 1.0) {
      s.valid = false;
      return s;
    }
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    s.wi = normalize(-wo / b.eta + (cosI / b.eta - cosT) * vec3(0.0, 0.0, 1.0));
    s.pdf = 1.0 - r;
    s.f = b.diffuse * ((1.0 - r) / abs(s.wi.z) / (b.eta * b.eta));
    s.transmission = true;
    return s;
  }
  if (wo.z <= 0.0) {
    return s;
  }
  if (b.kind == kBsdfRoughThin) {
    vec3 wm = trowbridgeReitzSampleVisible(wo, u, b.alpha);
    s.wi = reflect(-wo, wm);
    if (s.wi.z <= 0.0) {
      return s;
    }
    s.glossy = true;
    if (uc >= thinSlabReflectance(abs(dot(wo, wm)), b.eta)) {
      s.wi.z = -s.wi.z;
      s.transmission = true;
    }
    s.f = roughThinEval(b, wo, s.wi, s.pdf);
    s.valid = s.pdf > 0.0;
    return s;
  }
  if (smoothCoat(b) && uc < b.pSpecular) {
    float r = frDielectric(wo.z, b.eta);
    s.wi = vec3(-wo.x, -wo.y, wo.z);
    s.specular = true;
    s.glossy = true;
    s.pdf = b.pSpecular;
    s.f = vec4(r / wo.z);
    s.valid = r > 0.0;
    return s;
  }
  if (b.kind == kBsdfCoatedConductor) {
    vec3 wm = trowbridgeReitzSampleVisible(wo, u, uc < b.pSpecular ? b.alpha : b.alphaBase);
    s.wi = reflect(-wo, wm);
    s.glossy = true;
    if (s.wi.z <= 0.0) {
      return s;
    }
    s.f = coatedConductorEval(b, wo, s.wi, s.pdf);
    s.valid = s.pdf > 0.0;
    return s;
  }
  if (uc < b.pSpecular) {
    vec3 wm = trowbridgeReitzSampleVisible(wo, u, b.alpha);
    s.wi = reflect(-wo, wm);
    s.glossy = true;
    if (s.wi.z <= 0.0) {
      return s;
    }
  } else {
    s.wi = sampleCosineHemisphere(u);
    float v = (uc - b.pSpecular) / max(1.0 - b.pSpecular, 1.0e-6);
    if (v * (1.0 + b.transmit) >= 1.0) {
      s.wi.z = -s.wi.z;
      s.transmission = true;
    }
  }
  s.f = bsdfEvalOneSided(b, wo, s.wi, s.pdf);
  s.valid = s.pdf > 0.0;
  return s;
}

bool twoSidedKind(Bsdf b) {
  return b.kind == kBsdfCoatedDiffuse || b.kind == kBsdfCoatedConductor;
}

vec4 bsdfEval(Bsdf b, vec3 wo, vec3 wi, out float pdf) {
  if (twoSidedKind(b) && wo.z < 0.0) {
    return bsdfEvalOneSided(b, -wo, -wi, pdf);
  }
  return bsdfEvalOneSided(b, wo, wi, pdf);
}

vec4 bsdfDiffusePart(Bsdf b, vec3 wo, vec3 wi) {
  if (twoSidedKind(b) && wo.z < 0.0) {
    return bsdfDiffusePartOneSided(b, -wo, -wi);
  }
  return bsdfDiffusePartOneSided(b, wo, wi);
}

BsdfSample bsdfSample(Bsdf b, vec3 wo, float uc, vec2 u) {
  if (twoSidedKind(b) && wo.z < 0.0) {
    BsdfSample s = bsdfSampleOneSided(b, -wo, uc, u);
    s.wi = -s.wi;
    return s;
  }
  return bsdfSampleOneSided(b, wo, uc, u);
}

bool facesLight(Bsdf b, vec3 wi, vec3 ng) {
  return dot(wi, ng) > 0.0 || bsdfTransmits(b) || twoSidedKind(b);
}

#endif
