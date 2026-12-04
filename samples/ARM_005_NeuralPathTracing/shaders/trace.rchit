#include "wavefront.glsl"

struct TracePayload {
  vec2 bary;
  uint triangle;
  float t;
};

layout(location = 0) rayPayloadInEXT TracePayload payload;
hitAttributeEXT vec2 attribs;

void main() {
  payload.bary = attribs;
  payload.triangle = uint(gl_InstanceCustomIndexEXT) + uint(gl_PrimitiveID);
  payload.t = gl_HitTEXT;
}
