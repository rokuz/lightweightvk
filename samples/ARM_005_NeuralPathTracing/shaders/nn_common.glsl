#ifndef NN_COMMON_GLSL
#define NN_COMMON_GLSL

#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

// the Intel Open Image Denoise input and output transfer: an autoexposure brings the color to a key of 0.18, the PU2 curve
// (Aydin et al., 2008) normalized at 100 cd/m^2 compresses it into [0, 1]

layout(std430, buffer_reference) buffer NnFilm { vec4 v[]; };
layout(std430, buffer_reference) buffer NnTensor { float16_t v[]; };
layout(std430, buffer_reference) buffer NnFloats { float v[]; };
layout(std430, buffer_reference) buffer NnBytes { int8_t v[]; };
layout(std430, buffer_reference) buffer NnShorts { int16_t v[]; };
layout(std430, buffer_reference) buffer NnWords { uint v[]; };
layout(std430, buffer_reference, buffer_reference_align = 8) buffer NnHalf4 { f16vec4 v[]; };

layout(push_constant) uniform NnPush {
  NnFilm film;
  NnTensor inputTensor;
  NnTensor outputTensor;
  NnFloats bins;
  NnFloats exposure;
  uint width;
  uint height;
  uint paddedHeight;
  uint inputStride;
  uint outputStride;
  uint diffuseAlbedo;
  uint specularAlbedo;
  uint normalRoughness;
  uint numBinsX;
  uint numBinsY;
  uint accumulated;
  uint rowStride; // pixels between the rows of the input and the output tensors
  uint quantized; // 0: fp16 input and output, 1: int8 input (zero point -128, scale 1/255) and int16 output (scale 2^-14)
} pc;

const float kPuA = 1.41283765e+03;
const float kPuB = 1.64593172e+00;
const float kPuC = 4.31384981e-01;
const float kPuD = -2.94139609e-03;
const float kPuE = 1.92653254e-01;
const float kPuF = 6.26026094e-03;
const float kPuG = 9.98620152e-01;
const float kPuY0 = 1.57945760e-06;
const float kPuY1 = 3.22087631e-02;
const float kPuX0 = 2.23151711e-03;
const float kPuX1 = 3.70974749e-01;
const float kHdrMax = 65504.0;

float puForward(float y) {
  if (y <= kPuY0) {
    return kPuA * y;
  }
  if (y <= kPuY1) {
    return kPuB * pow(y, kPuC) + kPuD;
  }
  return kPuE * log(y + kPuF) + kPuG;
}

float puInverse(float x) {
  if (x <= kPuX0) {
    return x / kPuA;
  }
  if (x <= kPuX1) {
    return pow(max((x - kPuD) / kPuB, 0.0), 1.0 / kPuC);
  }
  return exp((x - kPuG) / kPuE) - kPuF;
}

float puNorm() {
  return 1.0 / puForward(kHdrMax);
}

float nnLuminance(vec3 c) {
  return 0.212671 * c.r + 0.715160 * c.g + 0.072169 * c.b;
}

vec3 filmColor(uint pixel) {
  vec3 c = pc.film.v[pixel].rgb / float(pc.accumulated + 1u);
  return clamp(mix(c, vec3(0.0), bvec3(isnan(c.r) || isinf(c.r), isnan(c.g) || isinf(c.g), isnan(c.b) || isinf(c.b))), vec3(0.0), vec3(kHdrMax));
}

#endif
