#include "wavefront.glsl"
#include "shadow.glsl"

layout(location = 0) rayPayloadInEXT ShadowPayload payload;

void main() {
  payload.visible = 1.0;
}
