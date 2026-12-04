#ifndef RESTIR_SAMPLER_GLSL
#define RESTIR_SAMPLER_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

const uint kLog2SamplesPerPixel = 16u;
const uint kSamplesPerPixel = 1u << kLog2SamplesPerPixel;
const float kOneMinusEpsilon = 0.99999994;

const uint kBase4Permutations[24] = uint[24](
    0xE4u, 0xB4u, 0xD8u, 0x78u, 0x9Cu, 0x6Cu, 0xE1u, 0xB1u,
    0xC9u, 0x39u, 0x8Du, 0x2Du, 0xD2u, 0x72u, 0xC6u, 0x36u,
    0x4Eu, 0x1Eu, 0x93u, 0x63u, 0x87u, 0x27u, 0x4Bu, 0x1Bu);

struct PixelSampler {
  uint64_t mortonIndex;
  uint base4Digits;
};

uint64_t mixBits(uint64_t v) {
  v ^= v >> 31;
  v *= 0x7fb5d329728ea185UL;
  v ^= v >> 27;
  v *= 0x81dadef4bc2dd44dUL;
  v ^= v >> 33;
  return v;
}

uint64_t leftShift2(uint64_t x) {
  x &= 0xffffffffUL;
  x = (x ^ (x << 16)) & 0x0000ffff0000ffffUL;
  x = (x ^ (x << 8)) & 0x00ff00ff00ff00ffUL;
  x = (x ^ (x << 4)) & 0x0f0f0f0f0f0f0f0fUL;
  x = (x ^ (x << 2)) & 0x3333333333333333UL;
  x = (x ^ (x << 1)) & 0x5555555555555555UL;
  return x;
}

uint64_t encodeMorton2(uint x, uint y) {
  return (leftShift2(uint64_t(y)) << 1) | leftShift2(uint64_t(x));
}

PixelSampler pixelSampler(uvec2 pixel, uvec2 resolution, uint sampleIndex) {
  uint res = max(resolution.x, resolution.y);
  uint log2Res = res <= 1u ? 0u : uint(findMSB(res - 1u)) + 1u;
  PixelSampler s;
  s.base4Digits = log2Res + (kLog2SamplesPerPixel + 1u) / 2u;
  s.mortonIndex = (encodeMorton2(pixel.x, pixel.y) << kLog2SamplesPerPixel) | uint64_t(sampleIndex & (kSamplesPerPixel - 1u));
  return s;
}

uint64_t sampleIndex(PixelSampler s, uint dimension) {
  uint64_t index = 0UL;
  for (int i = int(s.base4Digits) - 1; i >= 0; --i) {
    uint shift = 2u * uint(i);
    uint digit = uint(s.mortonIndex >> shift) & 3u;
    uint64_t higher = s.mortonIndex >> (shift + 2u);
    uint p = uint((mixBits(higher ^ uint64_t(0x55555555u * dimension)) >> 24) % 24UL);
    digit = (kBase4Permutations[p] >> (2u * digit)) & 3u;
    index |= uint64_t(digit) << shift;
  }
  return index;
}

uint fastOwenScramble(uint v, uint seed) {
  v = bitfieldReverse(v);
  v ^= v * 0x3d20adeau;
  v += seed;
  v *= (seed >> 16) | 1u;
  v ^= v * 0x05526c56u;
  v ^= v * 0x53a22864u;
  return bitfieldReverse(v);
}

uint sobolDimension1(uint64_t a) {
  uint v = 0x80000000u;
  uint r = 0u;
  while (a != 0UL) {
    if ((a & 1UL) != 0UL) {
      r ^= v;
    }
    v ^= v >> 1;
    a >>= 1;
  }
  return r;
}

float toUnitFloat(uint v) {
  return min(float(v) * (1.0 / 4294967296.0), kOneMinusEpsilon);
}

uint64_t dimensionHash(uint dimension) {
  return mixBits(uint64_t(dimension) * 0x9e3779b97f4a7c15UL + 0x632be59bd9b4e019UL);
}

float get1D(PixelSampler s, uint dimension) {
  uint64_t index = sampleIndex(s, dimension);
  uint64_t h = dimensionHash(dimension);
  return toUnitFloat(fastOwenScramble(bitfieldReverse(uint(index)), uint(h)));
}

vec2 get2D(PixelSampler s, uint dimension) {
  uint64_t index = sampleIndex(s, dimension);
  uint64_t h = dimensionHash(dimension);
  return vec2(toUnitFloat(fastOwenScramble(bitfieldReverse(uint(index)), uint(h))),
              toUnitFloat(fastOwenScramble(sobolDimension1(index), uint(h >> 32))));
}

const float kFilterRadius = 1.5;
const float kFilterSigma = 0.5;

float erfApprox(float x) {
  float s = x < 0.0 ? -1.0 : 1.0;
  x = abs(x);
  float t = 1.0 / (1.0 + 0.3275911 * x);
  float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return s * y;
}

float erfInvApprox(float x) {
  float w = -log(max((1.0 - x) * (1.0 + x), 1.0e-30));
  float p;
  if (w < 5.0) {
    w -= 2.5;
    p = 2.81022636e-08;
    p = 3.43273939e-07 + p * w;
    p = -3.5233877e-06 + p * w;
    p = -4.39150654e-06 + p * w;
    p = 0.00021858087 + p * w;
    p = -0.00125372503 + p * w;
    p = -0.00417768164 + p * w;
    p = 0.246640727 + p * w;
    p = 1.50140941 + p * w;
  } else {
    w = sqrt(w) - 3.0;
    p = -0.000200214257;
    p = 0.000100950558 + p * w;
    p = 0.00134934322 + p * w;
    p = -0.00367342844 + p * w;
    p = 0.00573950773 + p * w;
    p = -0.0076224613 + p * w;
    p = 0.00943887047 + p * w;
    p = 1.00167406 + p * w;
    p = 2.83297682 + p * w;
  }
  return p * x;
}

vec2 gaussianFilterOffset(vec2 u) {
  float e = erfApprox(kFilterRadius / (kFilterSigma * sqrt(2.0)));
  vec2 v = mix(vec2(-e), vec2(e), clamp(u, vec2(0.0), vec2(0.99999994)));
  return kFilterSigma * sqrt(2.0) * vec2(erfInvApprox(v.x), erfInvApprox(v.y));
}

#endif
