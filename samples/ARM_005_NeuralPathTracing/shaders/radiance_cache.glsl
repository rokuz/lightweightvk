#ifndef RESTIR_RADIANCE_CACHE_GLSL
#define RESTIR_RADIANCE_CACHE_GLSL

#extension GL_EXT_shader_atomic_int64 : require

layout(scalar, buffer_reference) buffer CacheAccumBuffer { uint64_t v[]; };

const uint kCacheProbes = 8u;
const float kCacheScale = 1048576.0;
const float kCacheSampleClamp = 1.0e5;
const float kCacheVoxelScale = 0.02;
const float kCacheMinVoxel = 0.01;
const float kCacheMaxVoxel = 8.0;
const uint kCacheDirect = 0u;
const uint kCacheIndirect = 1u;

uint cacheMix(uint h, uint v) {
  h ^= v + 0x9e3779b9u + (h << 6u) + (h >> 2u);
  h *= 0x85ebca6bu;
  return h ^ (h >> 13u);
}

uint cacheFind(vec3 p, vec3 n, bool insert) {
  if (pc.frame.f.cacheEnabled == 0u || pc.frame.f.cacheCapacity == 0u) {
    return kCacheNone;
  }
  float size = exp2(floor(log2(clamp(distance(p, pc.frame.f.camPos.xyz) * kCacheVoxelScale, kCacheMinVoxel, kCacheMaxVoxel))));
  ivec3 q = ivec3(floor(p / size));
  uint level = uint(int(log2(size)) + 16);
  uint octant = (n.x >= 0.0 ? 1u : 0u) | (n.y >= 0.0 ? 2u : 0u) | (n.z >= 0.0 ? 4u : 0u);
  uint h = cacheMix(cacheMix(cacheMix(cacheMix(0x2545f491u, uint(q.x)), uint(q.y)), uint(q.z)), level * 8u + octant);
  uint tag = cacheMix(h, 0x68bc21ebu) | 1u;
  uint mask = pc.frame.f.cacheCapacity - 1u;
  UintBuffer keys = pc.frame.f.cacheKeys;
  for (uint i = 0u; i < kCacheProbes; ++i) {
    uint idx = (h + i) & mask;
    uint k = keys.u[idx];
    if (k == tag) {
      return idx;
    }
    if (k == 0u) {
      if (!insert) {
        return kCacheNone;
      }
      uint prev = atomicCompSwap(keys.u[idx], 0u, tag);
      if (prev == 0u || prev == tag) {
        return idx;
      }
    }
  }
  return kCacheNone;
}

void cacheCountSample(uint cell, uint channel) {
  cell &= kCacheNone;
  if (cell == kCacheNone) {
    return;
  }
  CacheAccumBuffer accum = CacheAccumBuffer(pc.frame.f.cacheAccum);
  atomicAdd(accum.v[cell * 8u + channel * 4u + 3u], uint64_t(1));
}

void cacheAccumulate(uint cell, uint channel, vec3 rgb) {
  cell &= kCacheNone;
  if (cell == kCacheNone || any(isnan(rgb)) || any(isinf(rgb)) || max(max(rgb.r, rgb.g), rgb.b) <= 0.0) {
    return;
  }
  CacheAccumBuffer accum = CacheAccumBuffer(pc.frame.f.cacheAccum);
  uint base = cell * 8u + channel * 4u;
  vec3 v = clamp(rgb, vec3(0.0), vec3(kCacheSampleClamp)) * kCacheScale + 0.5;
  atomicAdd(accum.v[base], uint64_t(v.x));
  atomicAdd(accum.v[base + 1u], uint64_t(v.y));
  atomicAdd(accum.v[base + 2u], uint64_t(v.z));
}

vec4 cacheValue(uint cell, uint channel) {
  cell &= kCacheNone;
  return cell == kCacheNone ? vec4(0.0) : pc.frame.f.cacheResolved.v[cell * 2u + channel];
}

#endif
