layout (set = 0, binding = 0) uniform texture2D kTextures2D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2) writeonly uniform image2D kStorageImages2D[];

vec4 textureBindless2DLod(uint textureid, uint samplerid, vec2 uv, float lod) {
  return textureLod(nonuniformEXT(sampler2D(kTextures2D[textureid], kSamplers[samplerid])), uv, lod);
}
vec4 textureBindless2DGrad(uint textureid, uint samplerid, vec2 uv, vec2 dPdx, vec2 dPdy) {
  return textureGrad(nonuniformEXT(sampler2D(kTextures2D[textureid], kSamplers[samplerid])), uv, dPdx, dPdy);
}
ivec2 textureBindlessSize2D(uint textureid) {
  return textureSize(nonuniformEXT(kTextures2D[textureid]), 0);
}
vec4 texelFetchBindless2D(uint textureid, ivec2 coord, int lod) {
  return texelFetch(nonuniformEXT(kTextures2D[textureid]), coord, lod);
}
void imageStoreBindless2D(uint imageid, ivec2 coord, vec4 value) {
  imageStore(kStorageImages2D[nonuniformEXT(imageid)], coord, value);
}
