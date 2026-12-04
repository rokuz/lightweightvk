#include "wavefront.glsl"

struct TracePayload {
  vec2 bary;
  uint triangle;
  float t;
};

layout(location = 0) rayPayloadInEXT TracePayload payload;

void main() {
  payload.t = -1.0;
}
