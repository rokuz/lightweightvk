#ifndef RESTIR_LIGHTTREE_GLSL
#define RESTIR_LIGHTTREE_GLSL

#include "common.glsl"

struct LightNode {
  vec3 bmin;
  float phi;
  vec3 bmax;
  float cosThetaO;
  vec3 w;
  float cosThetaE;
  uint twoSided;
  uint pad0;
  uint pad1;
  uint pad2;
};

layout(scalar, buffer_reference) buffer LightNodes { LightNode n[]; };

LightNode emptyLightNode() {
  return LightNode(vec3(1.0e30), 0.0, vec3(-1.0e30), 1.0, vec3(0.0, 0.0, 1.0), 1.0, 0u, 0u, 0u, 0u);
}

uint orderedFloat(float f) {
  uint u = floatBitsToUint(f);
  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

float unorderedFloat(uint u) {
  return uintBitsToFloat((u & 0x80000000u) != 0u ? (u & 0x7FFFFFFFu) : ~u);
}

float safeAcos(float x) {
  return acos(clamp(x, -1.0, 1.0));
}

vec3 rotateAround(vec3 v, vec3 axis, float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void unionCones(vec3 wa, float cosA, vec3 wb, float cosB, out vec3 w, out float cosTheta) {
  w = wa;
  cosTheta = cosA;
  if (cosA == 1.0 && wa == vec3(0.0)) {
    w = wb;
    cosTheta = cosB;
    return;
  }
  float thetaA = safeAcos(cosA);
  float thetaB = safeAcos(cosB);
  float thetaD = safeAcos(dot(wa, wb));
  if (min(thetaD + thetaB, kPi) <= thetaA) {
    return;
  }
  if (min(thetaD + thetaA, kPi) <= thetaB) {
    w = wb;
    cosTheta = cosB;
    return;
  }
  float thetaO = 0.5 * (thetaA + thetaD + thetaB);
  vec3 wr = cross(wa, wb);
  if (thetaO >= kPi || dot(wr, wr) == 0.0) {
    w = wa;
    cosTheta = -1.0;
    return;
  }
  w = normalize(rotateAround(wa, normalize(wr), thetaO - thetaA));
  cosTheta = cos(thetaO);
}

LightNode unionNodes(LightNode a, LightNode b) {
  if (a.phi <= 0.0) {
    return b;
  }
  if (b.phi <= 0.0) {
    return a;
  }
  LightNode r;
  r.bmin = min(a.bmin, b.bmin);
  r.bmax = max(a.bmax, b.bmax);
  r.phi = a.phi + b.phi;
  unionCones(a.w, a.cosThetaO, b.w, b.cosThetaO, r.w, r.cosThetaO);
  r.cosThetaE = min(a.cosThetaE, b.cosThetaE);
  r.twoSided = a.twoSided | b.twoSided;
  r.pad0 = 0u;
  r.pad1 = 0u;
  r.pad2 = 0u;
  return r;
}

float cosSubClamped(float sinA, float cosA, float sinB, float cosB) {
  return cosA > cosB ? 1.0 : cosA * cosB + sinA * sinB;
}

float sinSubClamped(float sinA, float cosA, float sinB, float cosB) {
  return cosA > cosB ? 0.0 : sinA * cosB - cosA * sinB;
}

float lightImportance(LightNode node, vec3 p, vec3 n) {
  if (node.phi <= 0.0) {
    return 0.0;
  }
  vec3 pc = 0.5 * (node.bmin + node.bmax);
  float d2 = dot(p - pc, p - pc);
  d2 = max(d2, 0.5 * length(node.bmax - node.bmin));
  vec3 wi = normalize(p - pc);
  float cosW = dot(node.w, wi);
  if (node.twoSided != 0u) {
    cosW = abs(cosW);
  }
  float sinW = sqrt(max(0.0, 1.0 - cosW * cosW));
  float radius2 = 0.25 * dot(node.bmax - node.bmin, node.bmax - node.bmin);
  float dist2 = dot(p - pc, p - pc);
  float cosB = dist2 < radius2 ? -1.0 : sqrt(max(0.0, 1.0 - radius2 / dist2));
  float sinB = sqrt(max(0.0, 1.0 - cosB * cosB));
  float sinO = sqrt(max(0.0, 1.0 - node.cosThetaO * node.cosThetaO));
  float cosX = cosSubClamped(sinW, cosW, sinO, node.cosThetaO);
  float sinX = sinSubClamped(sinW, cosW, sinO, node.cosThetaO);
  float cosP = cosSubClamped(sinX, cosX, sinB, cosB);
  if (cosP <= node.cosThetaE) {
    return 0.0;
  }
  float importance = node.phi * cosP / d2;
  if (n != vec3(0.0)) {
    float cosI = abs(dot(wi, n));
    float sinI = sqrt(max(0.0, 1.0 - cosI * cosI));
    importance *= cosSubClamped(sinI, cosI, sinB, cosB);
  }
  return max(importance, 0.0);
}

bool sampleLightTree(LightNodes nodes, uint leaves, vec3 p, vec3 n, float u, out uint leaf, out float pmf) {
  leaf = 0u;
  pmf = 0.0;
  if (leaves == 0u) {
    return false;
  }
  uint node = 1u;
  float prob = 1.0;
  while (node < leaves) {
    float c0 = lightImportance(nodes.n[2u * node], p, n);
    float c1 = lightImportance(nodes.n[2u * node + 1u], p, n);
    float total = c0 + c1;
    if (!(total > 0.0)) {
      return false;
    }
    float p0 = c0 / total;
    if (u < p0) {
      u = min(u / p0, 0.99999994);
      prob *= p0;
      node = 2u * node;
    } else {
      u = min((u - p0) / (1.0 - p0), 0.99999994);
      prob *= 1.0 - p0;
      node = 2u * node + 1u;
    }
  }
  leaf = node - leaves;
  pmf = prob;
  return nodes.n[node].phi > 0.0;
}

float lightTreePmf(LightNodes nodes, uint leaves, uint leaf, vec3 p, vec3 n) {
  if (leaves == 0u || leaf >= leaves) {
    return 0.0;
  }
  uint target = leaves + leaf;
  float prob = 1.0;
  uint depth = uint(findMSB(leaves));
  uint node = 1u;
  for (int level = int(depth) - 1; level >= 0; --level) {
    uint bit = (target >> uint(level)) & 1u;
    float c0 = lightImportance(nodes.n[2u * node], p, n);
    float c1 = lightImportance(nodes.n[2u * node + 1u], p, n);
    float total = c0 + c1;
    if (!(total > 0.0)) {
      return 0.0;
    }
    prob *= (bit == 0u ? c0 : c1) / total;
    node = 2u * node + bit;
  }
  return prob;
}

#endif
