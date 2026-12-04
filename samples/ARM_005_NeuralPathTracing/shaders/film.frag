#include "common.glsl"

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform Push {
  uint image;
  uint tonemap;
  float exposure;
  uint encodeSrgb;
} pc;

const uint kToneNone = 0u;
const float kShoulderStart = 0.8;

float filmShoulder(float x) {
  if (x <= kShoulderStart) {
    return max(x, 0.0);
  }
  float t = (x - kShoulderStart) / (1.0 - kShoulderStart);
  return kShoulderStart + (1.0 - kShoulderStart) * t / (1.0 + t);
}

vec3 filmTone(vec3 c) {
  float peak = max(max(c.r, c.g), c.b);
  if (peak <= kShoulderStart) {
    return max(c, vec3(0.0));
  }
  return c * (filmShoulder(peak) / peak);
}

float linearToSrgb(float c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

void main() {
  vec3 c = textureBindless2DLod(pc.image, 0u, uv, 0.0).rgb;
  if (pc.tonemap != kToneNone) {
    c = filmTone(c * pc.exposure);
  }
  if (pc.encodeSrgb != 0u) {
    c = vec3(linearToSrgb(c.r), linearToSrgb(c.g), linearToSrgb(c.b));
  }
  outColor = vec4(c, 1.0);
}
