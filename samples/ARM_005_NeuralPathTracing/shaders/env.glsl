#ifndef RESTIR_ENV_GLSL
#define RESTIR_ENV_GLSL

#include "common.glsl"

layout(scalar, buffer_reference) buffer EnvPyramid { vec2 t[]; };

uvec2 envLevelDims(uvec2 base, uint level) {
  return max(base >> level, uvec2(1u));
}

uint envLevelOffset(uvec2 base, uint level) {
  uint offset = 0u;
  for (uint l = 0u; l < level; ++l) {
    uvec2 d = envLevelDims(base, l);
    offset += d.x * d.y;
  }
  return offset;
}

uint envNumLevels(uvec2 base) {
  uint levels = 1u;
  while (base.x > 1u || base.y > 1u) {
    base = max(base >> 1u, uvec2(1u));
    ++levels;
  }
  return levels;
}

vec3 envDirection(vec2 uv) {
  float phi = 2.0 * kPi * (uv.x - 0.5);
  float theta = kPi * uv.y;
  float s = sin(theta);
  return vec3(s * cos(phi), cos(theta), s * sin(phi));
}

vec2 envUv(vec3 d) {
  float phi = atan(d.z, d.x);
  float theta = acos(clamp(d.y, -1.0, 1.0));
  return vec2(fract(phi / (2.0 * kPi) + 0.5), clamp(theta / kPi, 0.0, 1.0));
}

float envTexelValue(EnvPyramid pyr, uvec2 base, uint level, uvec2 xy) {
  uvec2 d = envLevelDims(base, level);
  return pyr.t[envLevelOffset(base, level) + xy.y * d.x + xy.x].x;
}

float envTotal(EnvPyramid pyr, uvec2 base) {
  return envTexelValue(pyr, base, envNumLevels(base) - 1u, uvec2(0u));
}

vec3 envSample(EnvPyramid pyr, uvec2 base, vec2 u, out float pdf) {
  uint levels = envNumLevels(base);
  uvec2 xy = uvec2(0u);
  for (int level = int(levels) - 2; level >= 0; --level) {
    uvec2 d = envLevelDims(base, uint(level));
    uvec2 c = xy * 2u;
    bool hasX = c.x + 1u < d.x;
    bool hasY = c.y + 1u < d.y;
    float v00 = envTexelValue(pyr, base, uint(level), c);
    float v10 = hasX ? envTexelValue(pyr, base, uint(level), c + uvec2(1u, 0u)) : 0.0;
    float v01 = hasY ? envTexelValue(pyr, base, uint(level), c + uvec2(0u, 1u)) : 0.0;
    float v11 = hasX && hasY ? envTexelValue(pyr, base, uint(level), c + uvec2(1u, 1u)) : 0.0;
    float left = v00 + v01;
    float total = left + v10 + v11;
    if (total <= 0.0) {
      pdf = 0.0;
      return vec3(0.0, 1.0, 0.0);
    }
    float pLeft = left / total;
    uint ox;
    if (u.x < pLeft) {
      ox = 0u;
      u.x = u.x / pLeft;
    } else {
      ox = 1u;
      u.x = (u.x - pLeft) / (1.0 - pLeft);
    }
    float top = ox == 0u ? v00 : v10;
    float column = ox == 0u ? left : v10 + v11;
    float pTop = top / column;
    uint oy;
    if (u.y < pTop) {
      oy = 0u;
      u.y = u.y / pTop;
    } else {
      oy = 1u;
      u.y = (u.y - pTop) / (1.0 - pTop);
    }
    xy = c + uvec2(ox, oy);
  }
  u = min(u, vec2(0.99999994));
  vec2 uv = (vec2(xy) + u) / vec2(base);
  vec3 dir = envDirection(uv);
  float sinTheta = length(dir.xz);
  float p = envTexelValue(pyr, base, 0u, xy) / envTotal(pyr, base);
  pdf = sinTheta > 0.0 ? p * float(base.x * base.y) / (2.0 * kPi * kPi * sinTheta) : 0.0;
  return dir;
}

float envPdf(EnvPyramid pyr, uvec2 base, vec3 dir) {
  vec2 uv = envUv(dir);
  uvec2 xy = min(uvec2(uv * vec2(base)), base - 1u);
  float sinTheta = length(dir.xz);
  float total = envTotal(pyr, base);
  if (sinTheta <= 0.0 || total <= 0.0) {
    return 0.0;
  }
  float p = envTexelValue(pyr, base, 0u, xy) / total;
  return p * float(base.x * base.y) / (2.0 * kPi * kPi * sinTheta);
}

#endif
