#ifndef RESTIR_SPECTRUM_GLSL
#define RESTIR_SPECTRUM_GLSL

#include "common.glsl"

const uint kCieX = 0u;
const uint kCieY = 1u;
const uint kCieZ = 2u;
const uint kCieD65 = 3u;

float cieTable(FloatBuffer cie, uint table, float lambda) {
  float x = (lambda - kLambdaMin) / 5.0;
  if (!(x >= 0.0 && x <= float(kCieSamples - 1u))) {
    return 0.0;
  }
  uint i = min(uint(x), kCieSamples - 2u);
  uint base = table * kCieSamples + i;
  return mix(cie.f[base], cie.f[base + 1u], x - float(i));
}

vec4 cieTable(FloatBuffer cie, uint table, vec4 lambda) {
  return vec4(cieTable(cie, table, lambda.x), cieTable(cie, table, lambda.y), cieTable(cie, table, lambda.z), cieTable(cie, table, lambda.w));
}

float sampleVisibleWavelength(float u) {
  float x = 0.85691062 - 1.82750197 * u;
  return 538.0 - 138.888889 * 0.5 * log((1.0 + x) / (1.0 - x));
}

float visibleWavelengthPdf(float lambda) {
  if (lambda < kLambdaMin || lambda > kLambdaMax) {
    return 0.0;
  }
  float c = cosh(0.0072 * (lambda - 538.0));
  return 0.0039398042 / (c * c);
}

void sampleVisibleWavelengths(float u, out vec4 lambda, out vec4 pdf) {
  for (uint i = 0u; i < 4u; ++i) {
    float up = u + float(i) * 0.25;
    up = up > 1.0 ? up - 1.0 : up;
    lambda[i] = sampleVisibleWavelength(up);
    pdf[i] = visibleWavelengthPdf(lambda[i]);
  }
}

vec4 sigmoidPolynomial(vec3 c, vec4 lambda) {
  return vec4(sigmoidPolynomial(c, lambda.x), sigmoidPolynomial(c, lambda.y), sigmoidPolynomial(c, lambda.z), sigmoidPolynomial(c, lambda.w));
}

vec4 albedoSpectrum(FloatBuffer table, vec3 rgb, vec4 lambda) {
  return sigmoidPolynomial(rgbToSpectrumCoefficients(table, clamp(rgb, vec3(0.0), vec3(1.0))), lambda);
}

vec4 illuminantSpectrum(FloatBuffer table, FloatBuffer cie, float d65Norm, vec3 rgb, vec4 lambda) {
  rgb = max(rgb, vec3(0.0));
  float m = max(max(rgb.r, rgb.g), rgb.b);
  if (m <= 0.0) {
    return vec4(0.0);
  }
  float scale = 2.0 * m;
  vec4 s = sigmoidPolynomial(rgbToSpectrumCoefficients(table, rgb / scale), lambda);
  return scale * s * cieTable(cie, kCieD65, lambda) * d65Norm;
}

vec3 spectrumToXyz(FloatBuffer cie, vec4 value, vec4 lambda, vec4 pdf) {
  vec4 w = vec4(0.0);
  for (uint i = 0u; i < 4u; ++i) {
    w[i] = pdf[i] > 0.0 ? value[i] / pdf[i] : 0.0;
  }
  vec3 xyz = vec3(dot(w, cieTable(cie, kCieX, lambda)), dot(w, cieTable(cie, kCieY, lambda)), dot(w, cieTable(cie, kCieZ, lambda)));
  return xyz / (4.0 * kCieYIntegral);
}

vec3 spectrumToLinearSrgb(FloatBuffer cie, vec4 value, vec4 lambda, vec4 pdf) {
  return kXyzToSrgb * spectrumToXyz(cie, value, lambda, pdf);
}

float blackbodyRadiance(float lambdaNm, float temperature) {
  const float c = 299792458.0;
  const float h = 6.62606957e-34;
  const float kb = 1.3806488e-23;
  float l = lambdaNm * 1.0e-9;
  float x = h * c / (l * kb * temperature);
  if (x > 80.0) {
    return 0.0;
  }
  return 2.0 * h * c * c / (pow(l, 5.0) * (exp(x) - 1.0)) * 1.0e-12;
}

#endif
