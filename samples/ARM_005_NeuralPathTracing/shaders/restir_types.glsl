#ifndef RESTIR_TYPES_GLSL
#define RESTIR_TYPES_GLSL

#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : require

struct PrimarySurface {
  uint triangle;
  vec2 bary;
  vec3 dir;
  float weight;
  uint pad;
};

struct Reservoir {
  uint light;
  float W;
  float M;
  float p;
  vec3 data;
  float T;
};

struct PathSample {
  vec4 suffix;
  vec3 rcDir;
  uint rcTri;
  vec2 rcBary;
  float uLambda;
  uint valid;
};

struct PathRis {
  PathSample s;
  float wSum;
  float target;
  uint pad0;
  uint pad1;
};

struct PathReservoir {
  PathSample s;
  float W;
  float M;
  float p;
  uint pad;
};

layout(scalar, buffer_reference) buffer PrimaryBuffer { PrimarySurface s[]; };
layout(scalar, buffer_reference) buffer PathRisBuffer { PathRis r[]; };
layout(scalar, buffer_reference) buffer PathReservoirBuffer { PathReservoir r[]; };
layout(scalar, buffer_reference) buffer ReservoirBuffer { Reservoir r[]; };

struct RestirConstants {
  PrimaryBuffer surfaceCur;
  PrimaryBuffer surfacePrev;
  ReservoirBuffer initial;
  ReservoirBuffer temporal;
  ReservoirBuffer finalCur;
  ReservoirBuffer finalPrev;
  PathRisBuffer ptRis;
  PathReservoirBuffer ptTemporal;
  PathReservoirBuffer ptFinalCur;
  PathReservoirBuffer ptFinalPrev;
  vec4 prevCamPos;
  vec4 prevCamForward;
  vec4 prevCamRight;
  vec4 prevCamUp;
  uint enabled;
  uint candidates;
  uint neighbors;
  uint temporalReuse;
  uint historyValid;
  uint cameraMoved;
  float radius;
  uint ptEnabled;
  uint ptNeighbors;
  uint ptTemporalReuse;
  uint pad0;
  uint pad1;
};

layout(scalar, buffer_reference) readonly buffer RestirConstantsBuffer { RestirConstants c; };

#endif
