#ifndef RESTIR_COMMON_GLSL
#define RESTIR_COMMON_GLSL

#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

const float kPi = 3.14159265358979323846;
const float kInvPi = 0.31830988618379067154;
const float kLambdaMin = 360.0;
const float kLambdaMax = 830.0;
const uint kCieSamples = 95u;
const uint kCieFineSamples = 283u;
const uint kRgbToSpecRes = 64u;
const float kCieYIntegral = 106.856895;

const mat3 kXyzToSrgb = mat3(
    3.240479, -0.969256, 0.055648,
    -1.537150, 1.875991, -0.204043,
    -0.498535, 0.041556, 1.057311);

const mat3 kSrgbToXyz = mat3(
    0.412453, 0.212671, 0.019334,
    0.357580, 0.715160, 0.119193,
    0.180423, 0.072169, 0.950227);

struct Vertex {
  float x, y, z;
  uint uv;
  uint16_t normal;
  uint16_t mtlIndex;
};

struct Material {
  vec4 ambient;
  vec4 diffuse;
  uint texAmbient;
  uint texDiffuse;
  uint texAlpha;
  uint texSpecular;
  uint texNormal;
  uint texEmissive;
  uint textureLogSizes;
  uint padding;
};

struct MaterialParams {
  vec4 emission;
  float ior;
  float dissolve;
  uint flags;
  float alpha;
  vec4 transmission;
  vec4 emissionSpectrum;
  uint model;
  float coatAlpha;
  float conductorAlpha;
  float padding;
  vec4 conductorF0;
  vec4 coat;
};

const uint kMaterialModelObj = 0u;
const uint kMaterialModelCoatedDiffuse = 1u;
const uint kMaterialModelCoatedConductor = 2u;
const uint kMaterialModelDielectric = 3u;
const uint kMaterialModelDiffuse = 4u;

struct EmissiveTriangle {
  uint triangle;
  uint material;
  float area;
  float power;
};

struct LightStats {
  uint count;
  uint argsX;
  uint argsY;
  uint argsZ;
  float totalPower;
  uint blocks;
  uint pad0;
  uint pad1;
};

layout(scalar, buffer_reference) buffer LightStatsBuffer { LightStats s; };
layout(scalar, buffer_reference) readonly buffer Vertices { Vertex v[]; };
layout(scalar, buffer_reference) readonly buffer Indices { uint i[]; };
layout(scalar, buffer_reference) readonly buffer Materials { Material m[]; };
layout(scalar, buffer_reference) readonly buffer MaterialParamsBuffer { MaterialParams m[]; };
layout(scalar, buffer_reference) buffer FloatBuffer { float f[]; };
layout(scalar, buffer_reference) buffer UintBuffer { uint u[]; };
layout(scalar, buffer_reference) buffer EmissiveTriangles { EmissiveTriangle t[]; };

float srgbToLinear(float c) {
  return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}

vec3 srgbToLinear(vec3 c) {
  return vec3(srgbToLinear(c.r), srgbToLinear(c.g), srgbToLinear(c.b));
}

const int kEmissionStrata = 4;

vec3 averageTriangleEmission(Material m, uint samplerId, vec2 uv0, vec2 uv1, vec2 uv2) {
  float texels = exp2(2.0 * float((m.textureLogSizes >> 24u) & 0xFFu) / 16.0);
  float uvArea = 0.5 * abs((uv1.x - uv0.x) * (uv2.y - uv0.y) - (uv2.x - uv0.x) * (uv1.y - uv0.y));
  float n = float(kEmissionStrata);
  float lod = 0.5 * log2(max(uvArea * texels / (n * n), 1.0));
  vec3 sum = vec3(0.0);
  for (int j = 0; j < kEmissionStrata; ++j) {
    for (int i = 0; i + j < kEmissionStrata; ++i) {
      for (int flip = 0; flip < 2; ++flip) {
        if (flip == 1 && i + j + 1 >= kEmissionStrata) {
          continue;
        }
        vec2 b = (vec2(i, j) + (flip == 0 ? vec2(1.0 / 3.0) : vec2(2.0 / 3.0))) / n;
        vec2 uv = uv0 + b.x * (uv1 - uv0) + b.y * (uv2 - uv0);
        sum += srgbToLinear(textureBindless2DLod(m.texEmissive, samplerId, uv, lod).rgb);
      }
    }
  }
  return sum / (n * n);
}

float luminance(vec3 rgb) {
  return dot(rgb, vec3(0.212671, 0.715160, 0.072169));
}

vec3 decodeOctahedral16(uint packed) {
  vec2 f = vec2(float(packed & 0xFFu), float(packed >> 8u)) / 255.0 * 2.0 - 1.0;
  vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
  float t = max(-n.z, 0.0);
  n.xy += vec2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
  return normalize(n);
}

vec2 octWrap(vec2 v) {
  return (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

uint encodeOctahedral32(vec3 n) {
  n /= abs(n.x) + abs(n.y) + abs(n.z);
  vec2 e = n.z >= 0.0 ? n.xy : octWrap(n.xy);
  return packSnorm2x16(e);
}

vec3 decodeOctahedral32(uint packed) {
  vec2 f = unpackSnorm2x16(packed);
  vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
  float t = max(-n.z, 0.0);
  n.xy += vec2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
  return normalize(n);
}

float sigmoidPolynomial(vec3 c, float lambda) {
  float x = (c.x * lambda + c.y) * lambda + c.z;
  if (!(abs(x) < 1.0e18)) {
    return x > 0.0 ? 1.0 : 0.0;
  }
  return 0.5 + x / (2.0 * sqrt(1.0 + x * x));
}

vec3 rgbToSpectrumCoefficients(FloatBuffer table, vec3 rgb) {
  rgb = clamp(rgb, vec3(0.0), vec3(1.0));
  if (rgb.r == rgb.g && rgb.g == rgb.b) {
    float v = rgb.r;
    if (v <= 0.0) {
      return vec3(0.0, 0.0, -1.0e30);
    }
    if (v >= 1.0) {
      return vec3(0.0, 0.0, 1.0e30);
    }
    return vec3(0.0, 0.0, (v - 0.5) / sqrt(v * (1.0 - v)));
  }
  uint maxc = rgb.r > rgb.g ? (rgb.r > rgb.b ? 0u : 2u) : (rgb.g > rgb.b ? 1u : 2u);
  float z = rgb[maxc];
  float res1 = float(kRgbToSpecRes - 1u);
  float x = rgb[(maxc + 1u) % 3u] * res1 / z;
  float y = rgb[(maxc + 2u) % 3u] * res1 / z;
  uint xi = min(uint(x), kRgbToSpecRes - 2u);
  uint yi = min(uint(y), kRgbToSpecRes - 2u);
  uint lo = 0u;
  uint hi = kRgbToSpecRes - 2u;
  while (lo < hi) {
    uint mid = (lo + hi + 1u) / 2u;
    if (table.f[mid] < z) {
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }
  uint zi = lo;
  float dx = x - float(xi);
  float dy = y - float(yi);
  float dz = (z - table.f[zi]) / max(table.f[zi + 1u] - table.f[zi], 1.0e-12);
  vec3 c = vec3(0.0);
  for (uint corner = 0u; corner < 8u; ++corner) {
    uint ox = corner & 1u;
    uint oy = (corner >> 1u) & 1u;
    uint oz = (corner >> 2u) & 1u;
    float w = (ox == 1u ? dx : 1.0 - dx) * (oy == 1u ? dy : 1.0 - dy) * (oz == 1u ? dz : 1.0 - dz);
    uint idx = (((maxc * kRgbToSpecRes + zi + oz) * kRgbToSpecRes + yi + oy) * kRgbToSpecRes + xi + ox) * 3u;
    uint base = kRgbToSpecRes + idx;
    c += w * vec3(table.f[base], table.f[base + 1u], table.f[base + 2u]);
  }
  return c;
}

#endif
