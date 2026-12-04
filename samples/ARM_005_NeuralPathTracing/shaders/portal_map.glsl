#ifndef RESTIR_PORTAL_MAP_GLSL
#define RESTIR_PORTAL_MAP_GLSL

#include "pathtracer.glsl"

const float kMapMaxWeight = 64.0;

uint mapBin(PortalMapGroup g, vec3 d) {
  vec3 l = vec3(dot(d, g.u), dot(d, g.v), max(dot(d, g.outward), 0.0));
  vec2 p = l.xy / max(abs(l.x) + abs(l.y) + l.z, 1.0e-12);
  vec2 q = vec2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
  uvec2 b = min(uvec2(q * float(kMapDirections)), uvec2(kMapDirections - 1u));
  return b.y * kMapDirections + b.x;
}

vec3 mapBinDirection(PortalMapGroup g, uint bin, vec2 u) {
  vec2 q = (vec2(bin % kMapDirections, bin / kMapDirections) + u) / float(kMapDirections) * 2.0 - 1.0;
  vec2 p = 0.5 * vec2(q.x + q.y, q.x - q.y);
  float z = max(1.0 - abs(p.x) - abs(p.y), 0.0);
  return normalize(g.u * p.x + g.v * p.y + g.outward * z);
}

uint mapTexelAt(PortalMapGroup g, vec3 y) {
  vec3 r = y - g.origin;
  ivec2 c = ivec2(floor(vec2(dot(r, g.u), dot(r, g.v)) / g.texel));
  if (any(lessThan(c, ivec2(0))) || c.x >= int(g.nu) || c.y >= int(g.nv)) {
    return 0xFFFFFFFFu;
  }
  return pc.frame.f.mapGrid.u[g.gridBase + uint(c.y) * g.nu + uint(c.x)];
}

bool portalGroupContains(PortalGroup g, vec3 y) {
  PortalBuffer portals = pc.frame.f.portals;
  for (uint i = g.first; i < g.first + g.count; ++i) {
    Portal q = portals.p[i];
    vec3 n = cross(q.e1, q.e2);
    float d = dot(n, n);
    if (d <= 0.0) {
      continue;
    }
    vec3 w = y - q.p0;
    float b1 = dot(cross(w, q.e2), n) / d;
    float b2 = dot(cross(q.e1, w), n) / d;
    if (b1 >= 0.0 && b2 >= 0.0 && b1 + b2 <= 1.0) {
      return true;
    }
  }
  return false;
}

bool mapActive() {
  return pc.frame.f.mapEnabled != 0u && pc.frame.f.mapTexelCount > 0u && pc.frame.f.portalCount > 0u;
}

bool portalCrossing(vec3 o, vec3 d, float tMax, out uint texel, out vec3 y) {
  texel = 0xFFFFFFFFu;
  y = vec3(0.0);
  if (!mapActive()) {
    return false;
  }
  PortalBuffer portals = pc.frame.f.portals;
  PortalGroupBuffer groups = pc.frame.f.portalGroups;
  float best = tMax;
  uint bestGroup = 0xFFFFFFFFu;
  for (uint gi = 0u; gi < pc.frame.f.portalGroupCount; ++gi) {
    if (dot(pc.frame.f.mapGroups.g[gi].outward, d) <= 0.0) {
      continue;
    }
    PortalGroup g = groups.g[gi];
    if (!portalGroupReached(g, o, d)) {
      continue;
    }
    for (uint i = g.first; i < g.first + g.count; ++i) {
      Portal q = portals.p[i];
      vec3 pv = cross(d, q.e2);
      float det = dot(q.e1, pv);
      if (abs(det) < 1.0e-12) {
        continue;
      }
      vec3 tv = o - q.p0;
      float b1 = dot(tv, pv) / det;
      vec3 qv = cross(tv, q.e1);
      float b2 = dot(d, qv) / det;
      float t = dot(q.e2, qv) / det;
      if (b1 < 0.0 || b2 < 0.0 || b1 + b2 > 1.0 || t <= 0.0 || t >= best) {
        continue;
      }
      best = t;
      bestGroup = gi;
    }
  }
  if (bestGroup == 0xFFFFFFFFu) {
    return false;
  }
  y = o + d * best;
  texel = mapTexelAt(pc.frame.f.mapGroups.g[bestGroup], y);
  return texel != 0xFFFFFFFFu;
}

float mapTotal() {
  return pc.frame.f.mapCdf.f[pc.frame.f.mapTexelCount - 1u];
}

bool mapReady() {
  return mapActive() && mapTotal() > 0.0;
}

float mapTexelProbability(uint texel) {
  FloatBuffer cdf = pc.frame.f.mapCdf;
  return (cdf.f[texel] - (texel > 0u ? cdf.f[texel - 1u] : 0.0)) / mapTotal();
}

uint mapSampleTexel(float u) {
  FloatBuffer cdf = pc.frame.f.mapCdf;
  float target = u * mapTotal();
  uint lo = 0u;
  uint hi = pc.frame.f.mapTexelCount - 1u;
  while (lo < hi) {
    uint mid = (lo + hi) / 2u;
    if (cdf.f[mid] <= target) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return lo;
}

PortalMapGroup mapGroupOf(uint texel) {
  return pc.frame.f.mapGroups.g[pc.frame.f.mapTexels.t[texel].group];
}

vec3 mapRadiance(uint texel, vec3 dir) {
  return pc.frame.f.map.v[texel * kMapBins + mapBin(mapGroupOf(texel), dir)].rgb;
}

float mapLightPdf(vec3 p, vec3 y, vec3 dir, uint texel) {
  if (!mapReady() || !portalsActive(p)) {
    return 0.0;
  }
  PortalMapGroup g = mapGroupOf(texel);
  float c = dot(g.outward, dir);
  if (c <= 0.0) {
    return 0.0;
  }
  vec3 r = y - p;
  return mapTexelProbability(texel) / (g.texel * g.texel) * dot(r, r) / c;
}

#endif
