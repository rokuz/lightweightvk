#ifndef RESTIR_UPSCALE_GLSL
#define RESTIR_UPSCALE_GLSL

#include "pathtracer.glsl"

float upscaleTanY(float pinholeTanY) {
  vec2 size = vec2(pc.frame.f.size);
  if (pc.frame.f.cameraModel == kCameraLens && pc.frame.f.cameraState.s.focalLength > 0.0) {
    float x = sqrt(pc.frame.f.filmDiagonal * pc.frame.f.filmDiagonal / (1.0 + (size.y / size.x) * (size.y / size.x)));
    return 0.5 * x * size.y / size.x / pc.frame.f.cameraState.s.focalLength;
  }
  return pinholeTanY;
}

vec2 upscaleProject(vec3 d, vec3 right, vec3 up, vec3 forward, float tanY, float aspect) {
  float z = max(dot(d, forward), 1.0e-6);
  vec2 ndc = vec2(dot(d, right) / (z * tanY * aspect), -dot(d, up) / (z * tanY));
  return ndc * 0.5 + 0.5;
}

void writeUpscaleInputs(uint pixel, vec3 p, vec3 dir, bool hit) {
  if (pc.frame.f.upscale == 0u) {
    return;
  }
  uvec2 size = pc.frame.f.size;
  ivec2 xy = ivec2(pixel % size.x, pixel / size.x);
  DenoiseConstantsBuffer dc = pc.frame.f.denoise;
  vec3 camPos = pc.frame.f.camPos.xyz;
  vec3 forward = pc.frame.f.camForward.xyz;
  vec3 cur = dir;
  vec3 prev = dir;
  float depth = 1.0;
  if (hit) {
    cur = p - camPos;
    prev = p - dc.c.prevCamPos.xyz;
    float z = dot(cur, forward);
    float near = pc.frame.f.upscaleNear;
    float far = pc.frame.f.upscaleFar;
    depth = z > near ? far / (far - near) * (1.0 - near / z) : 0.0;
  }
  vec2 uvCur = upscaleProject(cur, pc.frame.f.camRight.xyz, pc.frame.f.camUp.xyz, forward, upscaleTanY(pc.frame.f.camPos.w), pc.frame.f.camForward.w);
  vec2 uvPrev = upscaleProject(prev, dc.c.prevCamRight.xyz, dc.c.prevCamUp.xyz, dc.c.prevCamForward.xyz, upscaleTanY(dc.c.prevCamPos.w), dc.c.prevCamForward.w);
  imageStoreBindless2D(pc.frame.f.depthImage, xy, vec4(depth));
  imageStoreBindless2D(pc.frame.f.motionImage, xy, vec4(uvPrev - uvCur, 0.0, 0.0));
}

void writeDenoiseGuides(uint pixel, vec3 diffuseAlbedo, vec3 specularAlbedo, vec3 normal, float roughness) {
  if (pc.frame.f.denoiseGuides == 0u) {
    return;
  }
  uvec2 size = pc.frame.f.size;
  ivec2 xy = ivec2(pixel % size.x, pixel / size.x);
  imageStoreBindless2D(pc.frame.f.diffuseAlbedoImage, xy, vec4(diffuseAlbedo, 1.0));
  imageStoreBindless2D(pc.frame.f.specularAlbedoImage, xy, vec4(specularAlbedo, 1.0));
  imageStoreBindless2D(pc.frame.f.normalRoughnessImage, xy, vec4(normal, roughness));
}

#endif
