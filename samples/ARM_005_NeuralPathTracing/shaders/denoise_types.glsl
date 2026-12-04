#ifndef RESTIR_DENOISE_TYPES_GLSL
#define RESTIR_DENOISE_TYPES_GLSL

struct GSample {
  vec3 position;
  uint normal;
  float depth;
  float depthGradient;
  uint valid;
  uint specularRG;
  vec3 albedo;
  uint specularBRoughness;
  uint shadingNormal;
};

struct FilterSample {
  float depth;
  float depthGradient;
  uint valid;
  uint shadingNormal;
};

struct PackedFilterSample {
  float signedDepth;
  uint shadingNormal;
};

layout(scalar, buffer_reference) buffer GBuffer { GSample g[]; };
layout(scalar, buffer_reference) buffer FilterBuffer { PackedFilterSample f[]; };
layout(scalar, buffer_reference) buffer Vec2Buffer { vec2 v[]; };
layout(scalar, buffer_reference) buffer GuideBuffer { float v[]; };

struct DenoiseConstants {
  GBuffer gCur;
  GBuffer gPrev;
  Vec4Buffer illumination;
  Vec4Buffer historyCur;
  Vec4Buffer historyPrev;
  Vec2Buffer momentsCur;
  Vec2Buffer momentsPrev;
  Vec4Buffer ping;
  Vec4Buffer pong;
  FilterBuffer filterData;
  Vec4Buffer specular;
  Vec4Buffer illuminationSpec;
  Vec4Buffer historySpecCur;
  Vec4Buffer historySpecPrev;
  Vec2Buffer momentsSpecCur;
  Vec2Buffer momentsSpecPrev;
  Vec4Buffer pingSpec;
  Vec4Buffer pongSpec;
  Vec4Buffer stillCur;
  Vec4Buffer stillPrev;
  GuideBuffer guide;
  vec4 prevCamPos;
  vec4 prevCamForward;
  vec4 prevCamRight;
  vec4 prevCamUp;
  uint enabled;
  uint historyValid;
  uint cameraMoved;
  uint iterations;
  uint debugChannel;
  uint pad;
};

layout(scalar, buffer_reference) readonly buffer DenoiseConstantsBuffer { DenoiseConstants c; };

#endif
