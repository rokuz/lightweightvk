/*
 * LightweightVK
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 Generates the motion of a character in real time with MotionBricks (Wang et al., SIGGRAPH 2026; the SOMA networks NVIDIA trained, 200M
 weights) and plays it on the body of Einar (Blender Studio, CC-BY): `einar_body.bin` is the character skinned to 49 joints (22 the
 network drives, 27 finger joints, whose bend comes from how far the network closes the hands, the middle and thumb tips against the wrist,
 and from the key poses, whose fists blend in over the frames before them), and its
 procedural Blender materials are baked into one 4096 atlas (and the satchel into its own 2048 one, the `einar_satchel_*.png` files; its
 straps follow the nearest vertices of the body, the bag moves as one piece with the joints where it hangs) over the UV islands the objects
 already have, repacked: the inputs of every Principled BSDF (`einar_albedo.png`; roughness, metalness, specular level and ambient
 occlusion in `einar_material.png`; sheen weight, sheen roughness, subsurface weight and the clear coat of the eyes in `einar_layers.png`;
 the albedo of subsurface materials is raised to the power 0.7, as the Principled BSDF darkens it for its random walk) and tangent-space
 normals (`einar_normal.png`). It is shaded after the PBR shaders of the GDS renderer (glTF-Sample-Renderer): GGX over a dielectric or a
 metal, a Charlie sheen lobe, a clear coat, diffuse transmission where the material scatters under the surface. The light is the HDR
 environment (`immenstadter_horn_8k.hdr` of Poly Haven, or the 2k one; L2 spherical harmonics for the diffuse part, its mip levels for the
 specular one) with its sun cut out into a directional light that casts a shadow map and its lower half replaced by the ground the demo
 draws (albedo 0.1); the baked ambient occlusion is applied as its square root; the tone mapper is Khronos PBR Neutral. The mesh is
 simplified at load to `--triangles` triangles (all 831696 by default; within `--simplify-error` metres, 0.02 by default, small parts
 pruned). The camera follows the character from behind with inertia, as in third-person games (it turns towards where the character moves,
 drags of the mouse orbit it, "Camera distance" in the UI); "Third-person camera" in the UI switches to a free camera, which `--camera X Y
 Z TX TY TZ` places with its target. `--no-ui` hides the UI. The hair, the beard and the eyebrows are the strands of `src/einar/hair.bin`
 of `ARM_006_NeuralSkin`, drawn as lines that follow the head, blended by the share of a pixel a strand covers, in the colour of each point
 half desaturated, Kajiya-Kay shaded and darker towards the roots.

 The network takes the last 4 poses and up to 4 poses of a target and returns the 24 to 64 frames between them, at 30 Hz: a root
 transformer picks the duration and the root path, a pose transformer picks the tokens of the poses, a convolutional decoder turns them
 into joints. It runs entirely in integers (`motion.bin`, `MotionNet.h`): four programs (root 1, root 2, pose, decoder) of twelve kinds of
 operations over int8, int16 and int32 tensors: convolutions of int8 pieces (the transformers multiply the high byte of an int16 stream by
 int8 weights, the rest multiplies 16-bit values by 16-bit weights as three int8 products), per-channel RESCALE, an integer LayerNorm
 (Newton square root) and an integer softmax (a 513-entry exponent table and a division). The programs run either as compute shaders with
 int8 `VK_KHR_cooperative_matrix` tiles for the convolutions, or as `VK_ARM_data_graph` pipelines whose TOSA graphs the sample writes at
 start-up (`--network graph`; the UI switches between them); both compute the same integers, bit for bit what the Python reference of the
 exporter computes. Between the programs the sample normalizes poses, converts root paths and builds masks on the CPU (`MotionEngine`), and
 the requests run a few dispatches per frame, on the async compute queue (data graphs on the graphics queue). The character follows the
 targets of `motion_scenario.bin` in a loop: 12 key poses of the CMU motion capture database placed around a circle (stand, walk, run, a
 shoulder roll as three poses 17 frames apart whose requests are held at 24 frames, run, a quick stop, a punch, a duck, a guard and a jab 17
 frames later, held the same way, stand) (the data was obtained from mocap.cs.cmu.edu; the database was created with funding from NSF
 EIA-0196217). A tape under the scene scrolls with the playback: the key poses the character passes through and the frames the network
 generated between them. `--verify` runs every program on the test vectors of `motion_test.bin` and compares every tensor, then the stage
 inputs with `motion_glue.bin` and the frames of the scenario with the reference. "Between two poses" in the UI (`--poses START END`, names
 of `motion_poses.bin`) generates motion between a start and an end pose picked in two combo boxes instead: the character alternates between
 them, each "Distance" further along.

 Every `--anim NAME` plays `NAME.anim` instead (a rotation and a translation per joint and frame at 30 Hz), side by side, `--spacing`
 metres apart.

 The network files come from https://huggingface.co/rokuz7/lvk-neural-motion (src/neural/motion; with the scripts that make them out of
 the NVIDIA checkpoint and the CMU clips), the body, its atlases and the hair from einar.zip of https://github.com/rokuz/oss_assets
 (src/einar), the 8k HDR from the same place.
*/

#include "VulkanApp.h"

#include "MotionNet.h"

#include <filesystem>

#include <meshoptimizer.h>
#include <stb/stb_image.h>

const char* codeFrame = R"(
struct Vertex {
  float x, y, z, u;
  float nx, ny, nz, v;
  uint joints;
  float w0, w1, w2;
  uint model;
};

layout(std430, buffer_reference) readonly buffer Vertices {
  Vertex v[];
};

layout(std430, buffer_reference) readonly buffer Joints {
  mat4 m[];
};

layout(std430, buffer_reference) readonly buffer Frame {
  mat4 viewProj;
  mat4 viewProjInverse;
  mat4 light;
  vec4 camera;
  vec4 sunDirection;
  vec4 sunIrradiance;
  vec4 environment;
  vec4 sh[9];
  uint texAlbedo[2];
  uint texNormal[2];
  uint texMaterial[2];
  uint texLayers[2];
  uint texEnvironment;
  uint texShadow;
  uint sampler0;
  uint samplerDepth;
  uint samplerEnvironment;
};

layout(push_constant) uniform PushConstants {
  Frame frame;
  Vertices vertices;
  Joints joints;
  vec4 tint;
  vec4 origin;
  uint isShadow;
  uint padding0;
  uint padding1;
  uint padding2;
} pc;
)";

const char* codeLighting = R"(
const float kPi = 3.14159265;

vec3 getEnvironment(vec3 d, float lod) {
  vec2 uv = vec2(atan(d.z, d.x) / (2.0 * kPi) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / kPi);
  return textureBindless2DLod(pc.frame.texEnvironment, pc.frame.samplerEnvironment, uv, lod).rgb;
}

vec3 getIrradiance(vec3 n) {
  vec3 e = pc.frame.sh[0].rgb * 0.282095 + pc.frame.sh[1].rgb * (0.488603 * n.y) + pc.frame.sh[2].rgb * (0.488603 * n.z) +
           pc.frame.sh[3].rgb * (0.488603 * n.x) + pc.frame.sh[4].rgb * (1.092548 * n.x * n.y) +
           pc.frame.sh[5].rgb * (1.092548 * n.y * n.z) +
           pc.frame.sh[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0)) + pc.frame.sh[7].rgb * (1.092548 * n.x * n.z) +
           pc.frame.sh[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
  return max(e, vec3(0.0)) / kPi;
}

float getShadow(vec3 world, vec3 n) {
  float texel = pc.frame.sunDirection.w;
  vec4 s = pc.frame.light * vec4(world + n * (2.0 * texel), 1.0);
  vec2 uv = vec2(s.x, -s.y) * 0.5 + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || s.z > 1.0) {
    return 1.0;
  }
  float size = 1.0 / float(textureBindlessSize2D(pc.frame.texShadow).x);
  float shadow = 0.0;
  for (int y = -2; y <= 2; y++) {
    for (int x = -2; x <= 2; x++) {
      shadow += textureBindless2DShadow(pc.frame.texShadow, pc.frame.samplerDepth, vec3(uv + size * vec2(x, y), s.z - 0.0015));
    }
  }
  return shadow / 25.0;
}

vec3 tonemap(vec3 color) {
  const float startCompression = 0.8 - 0.04;
  const float desaturation = 0.15;
  float x = min(color.r, min(color.g, color.b));
  float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  color -= offset;
  float peak = max(color.r, max(color.g, color.b));
  if (peak < startCompression) {
    return color;
  }
  const float d = 1.0 - startCompression;
  float newPeak = 1.0 - d * d / (peak + d - startCompression);
  color *= newPeak / peak;
  float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
  return mix(color, vec3(newPeak), g);
}

vec4 present(vec3 color) {
  return vec4(pow(tonemap(color * pc.frame.environment.z), vec3(1.0 / 2.2)), 1.0);
}
)";

const char* codeVS = R"(
layout (location=0) out vec3 v_Normal;
layout (location=1) out vec2 v_UV;
layout (location=2) out vec3 v_World;
layout (location=3) flat out uint v_Model;

void main() {
  Vertex v = pc.vertices.v[gl_VertexIndex];
  vec4 weights = vec4(v.w0, v.w1, v.w2, 1.0 - v.w0 - v.w1 - v.w2);
  vec4 position = vec4(v.x, v.y, v.z, 1.0);
  vec3 normal = vec3(v.nx, v.ny, v.nz);
  vec3 world = vec3(0.0);
  vec3 n = vec3(0.0);
  for (int i = 0; i != 4; i++) {
    mat4 m = pc.joints.m[(v.joints >> (8 * i)) & 0xffu];
    world += weights[i] * (m * position).xyz;
    n += weights[i] * (mat3(m) * normal);
  }
  gl_Position = (pc.isShadow != 0u ? pc.frame.light : pc.frame.viewProj) * vec4(world, 1.0);
  v_Normal = n;
  v_UV = vec2(v.u, v.v);
  v_World = world;
  v_Model = v.model == 1u ? 1u : 0u;
}
)";

const char* codeShadowFS = R"(
void main() {
}
)";

const char* codeFS = R"(
layout (location=0) in vec3 v_Normal;
layout (location=1) in vec2 v_UV;
layout (location=2) in vec3 v_World;
layout (location=3) flat in uint v_Model;
layout (location=0) out vec4 out_FragColor;

const vec3 kDielectricF0 = vec3(0.04);
const float kCoatRoughness = 0.05;
const float kOcclusionPower = 0.5;
const float kTransmission = 0.4;
const vec3 kTransmissionTint = vec3(1.0, 0.45, 0.3);

vec3 F_Schlick(vec3 f0, float vDotH) {
  float x = clamp(1.0 - vDotH, 0.0, 1.0);
  float x2 = x * x;
  return f0 + (1.0 - f0) * (x2 * x2 * x);
}

float V_GGX(float nDotL, float nDotV, float alpha) {
  float a2 = alpha * alpha;
  float ggxV = nDotL * sqrt(nDotV * nDotV * (1.0 - a2) + a2);
  float ggxL = nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2);
  float ggx = ggxV + ggxL;
  return ggx > 0.0 ? 0.5 / ggx : 0.0;
}

float D_GGX(float nDotH, float alpha) {
  float a2 = alpha * alpha;
  float f = (nDotH * nDotH) * (a2 - 1.0) + 1.0;
  return a2 / (kPi * f * f);
}

float lambdaSheenNumericHelper(float x, float alphaG) {
  float oneMinusAlphaSq = (1.0 - alphaG) * (1.0 - alphaG);
  float a = mix(21.5473, 25.3245, oneMinusAlphaSq);
  float b = mix(3.82987, 3.32435, oneMinusAlphaSq);
  float c = mix(0.19823, 0.16801, oneMinusAlphaSq);
  float d = mix(-1.97760, -1.27393, oneMinusAlphaSq);
  float e = mix(-4.32054, -4.85967, oneMinusAlphaSq);
  return a / (1.0 + b * pow(x, c)) + d * x + e;
}

float lambdaSheen(float cosTheta, float alphaG) {
  return abs(cosTheta) < 0.5 ? exp(lambdaSheenNumericHelper(cosTheta, alphaG))
                             : exp(2.0 * lambdaSheenNumericHelper(0.5, alphaG) - lambdaSheenNumericHelper(1.0 - cosTheta, alphaG));
}

float V_Sheen(float nDotL, float nDotV, float sheenRoughness) {
  float alphaG = sheenRoughness * sheenRoughness;
  return clamp(1.0 / ((1.0 + lambdaSheen(nDotV, alphaG) + lambdaSheen(nDotL, alphaG)) * (4.0 * nDotV * nDotL)), 0.0, 1.0);
}

float D_Charlie(float sheenRoughness, float nDotH) {
  float invR = 1.0 / (sheenRoughness * sheenRoughness);
  return (2.0 + invR) * pow(max(1.0 - nDotH * nDotH, 0.0), invR * 0.5) / (2.0 * kPi);
}

float sheenAlbedo(float cosTheta, float sheenRoughness) {
  float r = clamp(sheenRoughness, 0.07, 1.0);
  float a = cosTheta * (r < 0.25 ? -339.2 * r * r + 161.4 * r - 25.9 : -8.48 * r * r + 14.3 * r - 9.95);
  float b = r < 0.25 ? 44.0 * r * r - 23.7 * r + 3.26 : 1.97 * r * r - 3.27 * r + 0.72;
  float dg = exp(a + b) + (r < 0.25 ? 0.0 : 0.1 * (r - 0.25));
  return clamp(dg / kPi, 0.0, 1.0);
}

vec2 getEnvironmentBRDF(float roughness, float nDotV) {
  vec4 r = roughness * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
  float a004 = min(r.x * r.x, exp2(-9.28 * nDotV)) * r.x + r.y;
  return vec2(-1.04, 1.04) * a004 + r.zw;
}

vec3 getEnvironmentFresnel(vec3 f0, float roughness, float nDotV, vec2 fab, float specularWeight) {
  vec3 fr = max(vec3(1.0 - roughness), f0) - f0;
  vec3 kS = f0 + fr * pow(1.0 - nDotV, 5.0);
  vec3 fssEss = specularWeight * (kS * fab.x + fab.y);
  float ems = 1.0 - (fab.x + fab.y);
  vec3 favg = specularWeight * (f0 + (1.0 - f0) / 21.0);
  return fssEss + ems * fssEss * favg / (1.0 - favg * ems);
}

void main() {
  vec3 baseColor = textureBindless2D(pc.frame.texAlbedo[v_Model], pc.frame.sampler0, v_UV).rgb * pc.tint.rgb;
  vec3 tangentNormal = textureBindless2D(pc.frame.texNormal[v_Model], pc.frame.sampler0, v_UV).xyz * 2.0 - 1.0;
  vec4 material = textureBindless2D(pc.frame.texMaterial[v_Model], pc.frame.sampler0, v_UV);
  vec4 layers = textureBindless2D(pc.frame.texLayers[v_Model], pc.frame.sampler0, v_UV);
  float roughness = clamp(material.r, 0.045, 1.0);
  float metallic = material.g;
  float specularWeight = min(material.b * 2.0, 2.0);
  float ao = pow(material.a, kOcclusionPower);
  vec3 sheenColor = vec3(layers.r);
  float sheenRoughness = clamp(layers.g, 0.07, 1.0);
  float dtFactor = kTransmission * layers.b;
  vec3 dtColor = baseColor * kTransmissionTint;
  float coat = layers.a;

  vec3 ng = normalize(v_Normal);
  vec3 v = normalize(pc.frame.camera.xyz - v_World);
  ng = dot(ng, v) < 0.0 ? -ng : ng;
  vec3 n = ng;
  vec2 uv = vec2(v_UV.x, 1.0 - v_UV.y);
  vec3 dp1 = dFdx(v_World);
  vec3 dp2 = dFdy(v_World);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, ng);
  vec3 dp1perp = cross(ng, dp1);
  vec3 t = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 b = dp2perp * duv1.y + dp1perp * duv2.y;
  float scale = max(dot(t, t), dot(b, b));
  if (pc.frame.camera.w > 0.5 && scale > 0.0) {
    n = normalize(mat3(t * inversesqrt(scale), b * inversesqrt(scale), ng) * tangentNormal);
  }

  float nDotV = clamp(dot(n, v), 1e-4, 1.0);
  float alpha = roughness * roughness;
  vec3 l = pc.frame.sunDirection.xyz;
  vec3 h = normalize(l + v);
  float cosL = dot(n, l);
  float nDotL = clamp(cosL, 0.0, 1.0);
  float nDotH = clamp(dot(n, h), 0.0, 1.0);
  float vDotH = clamp(dot(v, h), 0.0, 1.0);
  vec3 radiance = pc.frame.sunIrradiance.rgb * getShadow(v_World, ng);

  vec3 metalFresnel = F_Schlick(baseColor, vDotH);
  vec3 dielectricFresnel = F_Schlick(kDielectricF0, vDotH) * specularWeight;
  vec3 diffuse = radiance * nDotL * baseColor * (1.0 - dtFactor) / kPi;
  if (cosL < 0.0) {
    diffuse += pc.frame.sunIrradiance.rgb * clamp(-cosL, 0.0, 1.0) * dtColor * dtFactor / kPi;
    vec3 mirrored = normalize(l + 2.0 * n * dot(-l, n));
    dielectricFresnel = F_Schlick(kDielectricF0, clamp(dot(v, normalize(mirrored + v)), 0.0, 1.0)) * specularWeight;
  }
  vec3 specular = radiance * nDotL * V_GGX(nDotL, nDotV, alpha) * D_GGX(nDotH, alpha);
  vec3 lit = mix(mix(diffuse, specular, dielectricFresnel), metalFresnel * specular, metallic);
  float sheenMax = max(sheenColor.r, max(sheenColor.g, sheenColor.b));
  if (sheenMax > 0.0) {
    vec3 sheen = nDotL > 0.0 ? radiance * nDotL * sheenColor * D_Charlie(sheenRoughness, nDotH) * V_Sheen(nDotL, nDotV, sheenRoughness)
                             : vec3(0.0);
    lit = sheen + lit * min(1.0 - sheenMax * sheenAlbedo(nDotV, sheenRoughness), 1.0 - sheenMax * sheenAlbedo(nDotL, sheenRoughness));
  }
  float coatNDotV = clamp(dot(ng, v), 1e-4, 1.0);
  float coatFresnel = 0.04 + 0.96 * pow(1.0 - coatNDotV, 5.0);
  if (coat > 0.0) {
    float coatNDotL = clamp(dot(ng, l), 0.0, 1.0);
    float coatAlpha = kCoatRoughness * kCoatRoughness;
    vec3 coatSpecular = radiance * coatNDotL * V_GGX(coatNDotL, coatNDotV, coatAlpha) * D_GGX(clamp(dot(ng, h), 0.0, 1.0), coatAlpha);
    lit = mix(lit, coatSpecular, coat * coatFresnel);
  }

  float maxLod = pc.frame.environment.y;
  vec3 frontIrradiance = getIrradiance(n);
  vec3 ambientDiffuse = frontIrradiance * baseColor;
  ambientDiffuse = mix(ambientDiffuse, getIrradiance(-n) * dtColor, dtFactor);
  vec3 ambientSpecular = getEnvironment(reflect(-v, n), roughness * maxLod);
  vec2 fab = getEnvironmentBRDF(roughness, nDotV);
  vec3 ambient = mix(mix(ambientDiffuse, ambientSpecular, getEnvironmentFresnel(kDielectricF0, roughness, nDotV, fab, specularWeight)),
                     getEnvironmentFresnel(baseColor, roughness, nDotV, fab, 1.0) * ambientSpecular,
                     metallic);
  if (sheenMax > 0.0) {
    float e = sheenAlbedo(nDotV, sheenRoughness);
    ambient = getEnvironment(reflect(-v, n), sheenRoughness * maxLod) * sheenColor * e + ambient * (1.0 - sheenMax * e);
  }
  if (coat > 0.0) {
    ambient = mix(ambient, getEnvironment(reflect(-v, ng), kCoatRoughness * maxLod), coat * coatFresnel);
  }
  lit += ambient * ao;
  out_FragColor = present(lit);
}
)";

const char* codeHairVS = R"(
layout (location=0) out vec3 v_Tangent;
layout (location=1) out vec3 v_Color;
layout (location=2) out vec3 v_World;
layout (location=3) out vec2 v_Strand;

struct HairPoint {
  float x, y, z;
  uint color;
  float tx, ty, tz;
  float radius;
  float along;
  float padding0, padding1, padding2;
};

layout(std430, buffer_reference) readonly buffer HairPoints {
  HairPoint p[];
};

const uint kHeadJoint = 5u;
const float kHairDesaturation = 0.5;

void main() {
  HairPoint h = HairPoints(pc.vertices).p[gl_VertexIndex];
  mat4 m = pc.joints.m[kHeadJoint];
  vec3 world = (m * vec4(h.x, h.y, h.z, 1.0)).xyz;
  gl_Position = pc.frame.viewProj * vec4(world, 1.0);
  v_Tangent = mat3(m) * vec3(h.tx, h.ty, h.tz);
  vec3 color = pow(unpackUnorm4x8(h.color).rgb, vec3(2.2));
  v_Color = mix(color, vec3(dot(color, vec3(0.2126, 0.7152, 0.0722))), kHairDesaturation);
  v_World = world;
  v_Strand = vec2(h.radius / (pc.frame.environment.w * gl_Position.w), h.along);
}
)";

const char* codeHairFS = R"(
layout (location=0) in vec3 v_Tangent;
layout (location=1) in vec3 v_Color;
layout (location=2) in vec3 v_World;
layout (location=3) in vec2 v_Strand;
layout (location=0) out vec4 out_FragColor;

const float kRootOcclusion = 0.25;
const float kSpecular = 0.12;
const float kShininess = 60.0;

void main() {
  vec3 t = normalize(v_Tangent);
  vec3 v = normalize(pc.frame.camera.xyz - v_World);
  vec3 l = pc.frame.sunDirection.xyz;
  vec3 across = v - t * dot(v, t);
  vec3 n = dot(across, across) > 1e-8 ? normalize(across) : v;
  float occlusion = mix(kRootOcclusion, 1.0, v_Strand.y);
  float tDotL = dot(t, l);
  float tDotH = dot(t, normalize(l + v));
  vec3 sun = pc.frame.sunIrradiance.rgb * getShadow(v_World, n);
  vec3 diffuse = v_Color * (getIrradiance(n) * occlusion + sun * sqrt(max(1.0 - tDotL * tDotL, 0.0)) / kPi);
  vec3 specular = sun * (kSpecular * pow(sqrt(max(1.0 - tDotH * tDotH, 0.0)), kShininess));
  out_FragColor = vec4(present(diffuse + specular * occlusion).rgb, clamp(2.0 * v_Strand.x, 0.0, 1.0));
}
)";

const char* codeGroundVS = R"(
layout (location=0) out vec3 v_World;

void main() {
  vec2 corner = vec2(gl_VertexIndex == 1 || gl_VertexIndex == 2 || gl_VertexIndex == 4 ? 1.0 : -1.0,
                     gl_VertexIndex == 2 || gl_VertexIndex == 4 || gl_VertexIndex == 5 ? 1.0 : -1.0);
  vec3 world = vec3(corner.x * 60.0, 0.0, corner.y * 60.0) + vec3(pc.frame.camera.x, 0.0, pc.frame.camera.z);
  gl_Position = pc.frame.viewProj * vec4(world, 1.0);
  v_World = world;
}
)";

const char* codeGroundFS = R"(
layout (location=0) in vec3 v_World;
layout (location=0) out vec4 out_FragColor;

float grid(vec2 p, float size) {
  vec2 g = abs(fract(p / size - 0.5) - 0.5) / fwidth(p / size);
  return 1.0 - min(min(g.x, g.y), 1.0);
}

void main() {
  vec2 p = v_World.xz + pc.origin.xz;
  float lines = max(0.5 * grid(p, 0.25), grid(p, 1.0));
  vec3 albedo = mix(vec3(0.1), vec3(0.06), lines);
  vec3 up = vec3(0.0, 1.0, 0.0);
  vec3 sun = pc.frame.sunIrradiance.rgb * max(pc.frame.sunDirection.y, 0.0) * getShadow(v_World, up);
  vec3 lit = albedo * (getIrradiance(up) + sun / kPi);
  vec3 view = v_World - pc.frame.camera.xyz;
  float fade = smoothstep(15.0, 55.0, length(view));
  out_FragColor = present(mix(lit, getEnvironment(normalize(view), 3.0), fade));
}
)";

const char* codeSkyVS = R"(
layout (location=0) out vec2 v_Clip;

void main() {
  vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2)) * 2.0 - 1.0;
  gl_Position = vec4(p, 1.0, 1.0);
  v_Clip = p;
}
)";

const char* codeSkyFS = R"(
layout (location=0) in vec2 v_Clip;
layout (location=0) out vec4 out_FragColor;

void main() {
  vec4 far = pc.frame.viewProjInverse * vec4(v_Clip, 1.0, 1.0);
  vec3 d = normalize(far.xyz / far.w - pc.frame.camera.xyz);
  out_FragColor = present(getEnvironment(d, 0.0));
}
)";

struct Vertex {
  vec3 position;
  float u;
  vec3 normal;
  float v;
  uint8_t joints[4];
  vec3 weights;
  uint32_t model;
};

struct FrameData {
  mat4 viewProj;
  mat4 viewProjInverse;
  mat4 light;
  vec4 camera;
  vec4 sunDirection;
  vec4 sunIrradiance;
  vec4 environment;
  vec4 sh[9];
  uint32_t texAlbedo[2];
  uint32_t texNormal[2];
  uint32_t texMaterial[2];
  uint32_t texLayers[2];
  uint32_t texEnvironment;
  uint32_t texShadow;
  uint32_t sampler0;
  uint32_t samplerShadow;
  uint32_t samplerEnvironment;
  uint32_t padding[3];
};

struct Environment {
  vec3 sunDirection = vec3(0.0f, 1.0f, 0.0f);
  vec3 sunIrradiance = vec3(0.0f);
  vec3 sh[9] = {};
  uint32_t numMipLevels = 1;
};

const float kExposure = 1.6f;
const float kGroundAlbedo = 0.1f;

struct HairPoint {
  vec3 position;
  uint32_t color;
  vec3 tangent;
  float radius;
  float along;
  float padding[3];
};

void loadHair(const std::vector<uint8_t>& data, std::vector<HairPoint>& outPoints, std::vector<uint32_t>& outIndices) {
  if (data.size() < 2 * sizeof(uint32_t)) {
    return;
  }
  uint32_t header[2] = {};
  memcpy(header, data.data(), sizeof(header));
  const size_t numStrands = header[0];
  const size_t numPoints = header[1];
  const size_t colorsOffset = sizeof(header) + sizeof(uint32_t) * numStrands + sizeof(vec4) * numPoints + 2 * sizeof(vec4);
  if (data.size() < colorsOffset + sizeof(uint32_t) * numPoints) {
    return;
  }
  const uint32_t* counts = (const uint32_t*)(data.data() + sizeof(header));
  const vec4* points = (const vec4*)(data.data() + sizeof(header) + sizeof(uint32_t) * numStrands);
  const uint32_t* colors = (const uint32_t*)(data.data() + colorsOffset);
  outPoints.reserve(numPoints);
  outIndices.reserve(2 * numPoints);
  size_t first = 0;
  for (size_t strand = 0; strand != numStrands && first + counts[strand] <= numPoints; strand++) {
    const size_t count = counts[strand];
    for (size_t i = 0; i != count; i++) {
      const vec3 d = vec3(points[first + (i + 1 < count ? i + 1 : i)]) - vec3(points[first + (i ? i - 1 : 0)]);
      if (i) {
        outIndices.push_back(uint32_t(outPoints.size() - 1));
        outIndices.push_back(uint32_t(outPoints.size()));
      }
      outPoints.push_back({
          .position = vec3(points[first + i]),
          .color = colors[first + i],
          .tangent = glm::dot(d, d) > 0.0f ? glm::normalize(d) : vec3(0.0f, 1.0f, 0.0f),
          .radius = points[first + i].w,
          .along = count > 1 ? float(i) / float(count - 1) : 1.0f,
      });
    }
    first += count;
  }
}

uint32_t packRGB9E5(const float* c) {
  const float kMax = 65408.0f;
  const float r = std::clamp(c[0], 0.0f, kMax);
  const float g = std::clamp(c[1], 0.0f, kMax);
  const float b = std::clamp(c[2], 0.0f, kMax);
  const float maxValue = std::max(r, std::max(g, b));
  int exponent = std::max(-16, int(floorf(log2f(std::max(maxValue, 1e-30f))))) + 16;
  float scale = exp2f(float(9 - exponent + 15));
  if (int(floorf(maxValue * scale + 0.5f)) == 512) {
    scale *= 0.5f;
    exponent++;
  }
  return (uint32_t(exponent) << 27) | (uint32_t(b * scale + 0.5f) << 18) | (uint32_t(g * scale + 0.5f) << 9) | uint32_t(r * scale + 0.5f);
}

std::vector<uint32_t> packEnvironment(const float* texels, size_t w, size_t h, uint32_t numMipLevels) {
  std::vector<uint32_t> packed;
  packed.reserve(w * h * 4 / 3 + 16);
  std::vector<float> level(w * h * 3);
  for (size_t i = 0; i != w * h; i++) {
    memcpy(&level[i * 3], &texels[i * 4], 3 * sizeof(float));
  }
  for (uint32_t mip = 0; mip != numMipLevels; mip++) {
    for (size_t i = 0; i != w * h; i++) {
      packed.push_back(packRGB9E5(&level[i * 3]));
    }
    const size_t nw = std::max<size_t>(w / 2, 1);
    const size_t nh = std::max<size_t>(h / 2, 1);
    std::vector<float> next(nw * nh * 3);
    for (size_t y = 0; y != nh; y++) {
      for (size_t x = 0; x != nw; x++) {
        const size_t x1 = std::min(2 * x + 1, w - 1);
        const size_t y1 = std::min(2 * y + 1, h - 1);
        for (size_t k = 0; k != 3; k++) {
          next[(y * nw + x) * 3 + k] = 0.25f * (level[(2 * y * w + 2 * x) * 3 + k] + level[(2 * y * w + x1) * 3 + k] +
                                                level[(y1 * w + 2 * x) * 3 + k] + level[(y1 * w + x1) * 3 + k]);
        }
      }
    }
    level = std::move(next);
    w = nw;
    h = nh;
  }
  return packed;
}

Environment extractSun(float* texels, size_t w, size_t h) {
  std::vector<double> cosPhi(w);
  std::vector<double> sinPhi(w);
  for (size_t x = 0; x != w; x++) {
    const double phi = (((double(x) + 0.5) / double(w)) - 0.5) * 2.0 * M_PI;
    cosPhi[x] = cos(phi);
    sinPhi[x] = sin(phi);
  }
  double averageLuminance = 0.0;
  for (size_t y = 0; y != h; y++) {
    const double solidAngle = 2.0 * M_PI * M_PI / double(w * h) * sin(M_PI * (double(y) + 0.5) / double(h));
    for (size_t x = 0; x != w; x++) {
      const float* c = &texels[4 * (y * w + x)];
      averageLuminance += double(0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]) * solidAngle / (4.0 * M_PI);
    }
  }
  const double sunThreshold = 64.0 * averageLuminance;
  glm::dvec3 sun = glm::dvec3(0.0);
  glm::dvec3 sunDirection = glm::dvec3(0.0);
  glm::dvec3 sh[9] = {};
  glm::dvec3 irradianceUp = glm::dvec3(0.0);
  const auto addSH = [&sh](const glm::dvec3& d, const glm::dvec3& radiance, double solidAngle) {
    const double basis[9] = {0.282095,
                             0.488603 * d.y,
                             0.488603 * d.z,
                             0.488603 * d.x,
                             1.092548 * d.x * d.y,
                             1.092548 * d.y * d.z,
                             0.315392 * (3.0 * d.z * d.z - 1.0),
                             1.092548 * d.x * d.z,
                             0.546274 * (d.x * d.x - d.y * d.y)};
    for (uint32_t i = 0; i != 9; i++) {
      sh[i] += radiance * (basis[i] * solidAngle);
    }
  };
  for (size_t y = 0; y != h / 2; y++) {
    const double theta = M_PI * (double(y) + 0.5) / double(h);
    const double sinTheta = sin(theta);
    const double cosTheta = cos(theta);
    const double solidAngle = 2.0 * M_PI * M_PI / double(w * h) * sinTheta;
    for (size_t x = 0; x != w; x++) {
      const glm::dvec3 d = glm::dvec3(sinTheta * cosPhi[x], cosTheta, sinTheta * sinPhi[x]);
      float* c = &texels[4 * (y * w + x)];
      const glm::dvec3 radiance = glm::dvec3(c[0], c[1], c[2]);
      const double luminance = glm::dot(radiance, glm::dvec3(0.2126, 0.7152, 0.0722));
      const bool isSun = luminance > sunThreshold;
      const glm::dvec3 sky = isSun ? radiance * (sunThreshold / luminance) : radiance;
      if (isSun) {
        sun += (radiance - sky) * solidAngle;
        sunDirection += d * ((luminance - sunThreshold) * solidAngle);
      }
      addSH(d, sky, solidAngle);
      irradianceUp += sky * (d.y * solidAngle);
      c[0] = float(sky.x);
      c[1] = float(sky.y);
      c[2] = float(sky.z);
    }
  }
  const glm::dvec3 sunUnit = glm::length(sunDirection) > 0.0 ? glm::normalize(sunDirection) : glm::dvec3(0.0, 1.0, 0.0);
  const glm::dvec3 ground = double(kGroundAlbedo) / M_PI * (irradianceUp + sun * std::max(sunUnit.y, 0.0));
  for (size_t y = h / 2; y != h; y++) {
    const double theta = M_PI * (double(y) + 0.5) / double(h);
    const double solidAngle = 2.0 * M_PI * M_PI / double(w * h) * sin(theta);
    for (size_t x = 0; x != w; x++) {
      addSH(glm::dvec3(sin(theta) * cosPhi[x], cos(theta), sin(theta) * sinPhi[x]), ground, solidAngle);
      float* c = &texels[4 * (y * w + x)];
      c[0] = float(ground.x);
      c[1] = float(ground.y);
      c[2] = float(ground.z);
    }
  }
  const double band[9] = {
      M_PI, 2.0 * M_PI / 3.0, 2.0 * M_PI / 3.0, 2.0 * M_PI / 3.0, M_PI / 4.0, M_PI / 4.0, M_PI / 4.0, M_PI / 4.0, M_PI / 4.0};
  Environment environment = {
      .sunDirection = vec3(sunUnit),
      .sunIrradiance = vec3(sun),
  };
  for (uint32_t i = 0; i != 9; i++) {
    environment.sh[i] = vec3(sh[i] * band[i]);
  }
  return environment;
}

struct ThirdPersonCamera {
  vec3 target = vec3(0.0f);
  vec3 lastHips = vec3(0.0f);
  vec2 velocity = vec2(0.0f);
  vec2 lastMouse = vec2(0.0f);
  float yaw = 0.0f;
  float orbit = 0.0f;
  float pitch = 0.28f;
  float distance = 3.5f;
  bool isValid = false;
  bool wasDragging = false;

  void update(const vec3& hips, float dt, const vec2& mouse, bool isDragging) {
    const vec3 desired = vec3(hips.x, 0.6f * hips.y + 0.7f, hips.z);
    const bool isTeleported = isValid && glm::length(vec2(hips.x - lastHips.x, hips.z - lastHips.z)) > 1.5f;
    if (!isValid || isTeleported) {
      target = desired;
      velocity = vec2(0.0f);
      isValid = true;
    } else if (dt > 0.0f) {
      const vec2 step = vec2(hips.x - lastHips.x, hips.z - lastHips.z) / dt;
      velocity += (step - velocity) * (1.0f - expf(-dt / kVelocityTime));
      if (glm::length(velocity) > kMinSpeed) {
        float turn = atan2f(velocity.x, velocity.y) - yaw;
        turn -= 2.0f * glm::pi<float>() * floorf((turn + glm::pi<float>()) / (2.0f * glm::pi<float>()));
        yaw += turn * (1.0f - expf(-dt / kTurnTime));
      }
      target += (desired - target) * (1.0f - expf(-dt / kFollowTime));
    }
    if (isDragging && wasDragging) {
      orbit -= (mouse.x - lastMouse.x) * 4.0f;
      pitch = std::clamp(pitch - (mouse.y - lastMouse.y) * 2.0f, -0.1f, 1.2f);
    }
    wasDragging = isDragging;
    lastMouse = mouse;
    lastHips = hips;
  }
  vec3 getPosition() const {
    const vec3 forward = vec3(sinf(yaw + orbit), 0.0f, cosf(yaw + orbit));
    const vec3 position = target - forward * (distance * cosf(pitch)) + vec3(0.0f, distance * sinf(pitch), 0.0f);
    return vec3(position.x, std::max(position.y, 0.2f), position.z);
  }

  static constexpr float kVelocityTime = 0.3f;
  static constexpr float kTurnTime = 0.9f;
  static constexpr float kFollowTime = 0.2f;
  static constexpr float kMinSpeed = 0.5f;
};

struct Animation {
  std::string name;
  uint32_t numFrames = 0;
  uint32_t numJoints = 0;
  std::vector<float> data;
  std::vector<float> contacts;
};

struct MotionScenario {
  struct Target {
    MotionPose poses[4];
    uint32_t used = 0; // target frames in the low byte, a fixed token count in the next one (0: the network picks it), bit 16: fists
    std::string name;
  };
  MotionPose start[4];
  std::string startName;
  std::vector<Target> targets;
  std::vector<int32_t> lengths;
  std::vector<double> positions;
  std::vector<double> joints;
};

void readPoses(MotionPose* poses, const MotionArray& positions, const MotionArray& rotations) {
  for (uint32_t f = 0; f != 4; f++) {
    memcpy(poses[f].position, positions.data + size_t(f) * 30 * 3 * sizeof(double), sizeof(poses[f].position));
    memcpy(poses[f].rotation, rotations.data + size_t(f) * 30 * 9 * sizeof(double), sizeof(poses[f].rotation));
  }
}

bool loadMotionScenario(const std::vector<uint8_t>& file, MotionScenario& scenario) {
  MotionReader r(file.data(), file.size());
  if (r.read<uint32_t>() != 0x5351424d) {
    return false;
  }
  scenario.targets.resize(r.read<uint32_t>());
  const MotionArray startPositions = r.array();
  const MotionArray startRotations = r.array();
  if (!r.isValid() || startPositions.count != 4 * 30 * 3 || startRotations.count != 4 * 30 * 9) {
    return false;
  }
  readPoses(scenario.start, startPositions, startRotations);
  for (MotionScenario::Target& t : scenario.targets) {
    t.used = r.read<uint32_t>();
    const MotionArray positions = r.array();
    const MotionArray rotations = r.array();
    const uint32_t tokens = (t.used >> 8) & 0xffu;
    const bool hasValidTokens = !tokens || (tokens >= MotionEngine::kMinTokens && tokens < MotionEngine::kMinTokens + 9);
    if (!r.isValid() || !hasValidTokens || positions.count != 4 * 30 * 3 || rotations.count != 4 * 30 * 9) {
      return false;
    }
    readPoses(t.poses, positions, rotations);
  }
  const MotionArray lengths = r.array();
  const MotionArray positions = r.array();
  const MotionArray joints = r.array();
  if (!r.isValid()) {
    return false;
  }
  scenario.lengths.resize(lengths.count);
  memcpy(scenario.lengths.data(), lengths.data, size_t(lengths.count) * sizeof(int32_t));
  scenario.positions.resize(positions.count);
  memcpy(scenario.positions.data(), positions.data, size_t(positions.count) * sizeof(double));
  scenario.joints.resize(joints.count);
  memcpy(scenario.joints.data(), joints.data, size_t(joints.count) * sizeof(double));
  scenario.startName = r.name16();
  for (MotionScenario::Target& t : scenario.targets) {
    t.name = r.name16();
  }
  return r.isValid();
}

struct MotionPoseLibrary {
  struct Entry {
    std::string name;
    MotionPose poses[4];
    bool isFist = false;
  };
  std::vector<Entry> entries;
};

bool loadMotionPoses(const std::vector<uint8_t>& file, MotionPoseLibrary& library) {
  MotionReader r(file.data(), file.size());
  if (r.read<uint32_t>() != 0x5051424d) {
    return false;
  }
  library.entries.resize(r.read<uint32_t>());
  for (MotionPoseLibrary::Entry& e : library.entries) {
    e.name = r.name16();
    const MotionArray positions = r.array();
    const MotionArray rotations = r.array();
    if (!r.isValid() || positions.count != 4 * 30 * 3 || rotations.count != 4 * 30 * 9) {
      return false;
    }
    readPoses(e.poses, positions, rotations);
  }
  for (MotionPoseLibrary::Entry& e : library.entries) {
    e.isFist = r.read<uint32_t>() != 0;
  }
  return r.isValid() && !library.entries.empty();
}

double getPoseSpeed(const MotionPoseLibrary::Entry& e) {
  const double dx = e.poses[3].position[0][0] - e.poses[0].position[0][0];
  const double dz = e.poses[3].position[0][2] - e.poses[0].position[0][2];
  return sqrt(dx * dx + dz * dz) * 10.0;
}

struct MotionRetarget {
  enum { kNumBodyJoints = 22, kMaxJoints = 64 };
  const MotionModel* model = nullptr;

  uint32_t getNumJoints() const {
    return uint32_t(model->constant("pivots").size() / 3);
  }

  static void rotate(double* v, const double* a, double c, double s) {
    const double d = (a[0] * v[0] + a[1] * v[1] + a[2] * v[2]) * (1.0 - c);
    const double r[3] = {v[0] * c + (a[1] * v[2] - a[2] * v[1]) * s + a[0] * d,
                         v[1] * c + (a[2] * v[0] - a[0] * v[2]) * s + a[1] * d,
                         v[2] * c + (a[0] * v[1] - a[1] * v[0]) * s + a[2] * d};
    memcpy(v, r, sizeof(r));
  }

  // distance from the wrist to the tip of finger `i` with every joint of it bent by `angle` about its axis
  double getReach(size_t i, double angle) const {
    const std::vector<int32_t>& fingers = model->array("RFINGER");
    const std::vector<double>& pivots = model->constant("pivots");
    const std::vector<double>& axes = model->constant("raxes");
    const std::vector<double>& tips = model->constant("rftip");
    const int32_t* f = &fingers[i * 6];
    const double c = cos(angle);
    const double s = sin(angle);
    double tip[3];
    for (int k = 0; k != 3; k++) {
      tip[k] = pivots[f[0] * 3 + k] - pivots[f[5] * 3 + k];
    }
    for (int n = 0; n != 3; n++) {
      double v[3];
      for (int k = 0; k != 3; k++) {
        v[k] = n == 2 ? tips[i * 3 + k] : pivots[f[n + 1] * 3 + k] - pivots[f[n] * 3 + k];
      }
      for (int j = n; j >= 0; j--) {
        rotate(v, &axes[f[j] * 3], c, s);
      }
      for (int k = 0; k != 3; k++) {
        tip[k] = tip[k] + v[k];
      }
    }
    return sqrt(tip[0] * tip[0] + tip[1] * tip[1] + tip[2] * tip[2]);
  }

  // the angle every joint of finger `i` bends by to bring its tip to `ratio` of its open reach, at most a right angle
  double getBend(size_t i, double ratio) const {
    const double open = getReach(i, 0.0);
    const double target = ratio * open;
    if (target >= open) {
      return 0.0;
    }
    double lo = 0.0;
    double hi = glm::half_pi<double>();
    if (target <= getReach(i, hi)) {
      return hi;
    }
    for (int iteration = 0; iteration != 40; iteration++) {
      const double mid = 0.5 * (lo + hi);
      if (getReach(i, mid) > target) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return 0.5 * (lo + hi);
  }

  // every joint of a finger bends alike, as far as the network closes the hand and further towards a fist by `grip`
  void curl(const MotionPose& pose, double grip, MotionMatrix* rotations, double (*translations)[3]) const {
    const std::vector<int32_t>& fingers = model->array("RFINGER");
    const std::vector<double>& pivots = model->constant("pivots");
    const std::vector<double>& axes = model->constant("raxes");
    const std::vector<double>& rest = model->constant("rfrest");
    for (size_t i = 0; i * 6 < fingers.size(); i++) {
      const int32_t* f = &fingers[i * 6];
      const double d[3] = {pose.position[f[3]][0] - pose.position[f[4]][0],
                           pose.position[f[3]][1] - pose.position[f[4]][1],
                           pose.position[f[3]][2] - pose.position[f[4]][2]};
      const double bent = getBend(i, sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / rest[i]);
      const double angle = bent + (glm::half_pi<double>() - bent) * grip;
      const double c = cos(angle);
      const double s = sin(angle);
      MotionMatrix g = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
      int parent = f[5];
      for (int n = 0; n != 3; n++) {
        const int j = f[n];
        const double* a = &axes[j * 3];
        const MotionMatrix skew = {{{0.0, -a[2], a[1]}, {a[2], 0.0, -a[0]}, {-a[1], a[0], 0.0}}};
        MotionMatrix turn;
        for (int r = 0; r != 3; r++) {
          for (int q = 0; q != 3; q++) {
            turn.m[r][q] = (r == q ? c : 0.0) + skew.m[r][q] * s + a[r] * a[q] * (1.0 - c);
          }
        }
        g = motionMul(g, turn);
        const double v[3] = {
            pivots[j * 3] - pivots[parent * 3], pivots[j * 3 + 1] - pivots[parent * 3 + 1], pivots[j * 3 + 2] - pivots[parent * 3 + 2]};
        for (int k = 0; k != 3; k++) {
          translations[j][k] = translations[parent][k] + rotations[parent].m[k][0] * v[0] + rotations[parent].m[k][1] * v[1] +
                               rotations[parent].m[k][2] * v[2];
        }
        rotations[j] = motionMul(rotations[f[5]], g);
        parent = j;
      }
    }
  }

  static MotionMatrix alignBone(const MotionPose& pose, int joint, int child, const double* direction) {
    const MotionMatrix& r = pose.rotation[joint];
    if (child < 0) {
      return r;
    }
    double a[3];
    double b[3];
    for (int k = 0; k != 3; k++) {
      a[k] = r.m[k][0] * direction[0] + r.m[k][1] * direction[1] + r.m[k][2] * direction[2];
      b[k] = pose.position[child][k] - pose.position[joint][k];
    }
    const double lengthA = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    const double lengthB = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if (lengthB <= 1e-9) {
      return r;
    }
    for (int k = 0; k != 3; k++) {
      a[k] /= lengthA;
      b[k] /= lengthB;
    }
    const double cosine = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if (cosine <= -0.999) {
      return r;
    }
    const double v[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    const MotionMatrix skew = {{{0.0, -v[2], v[1]}, {v[2], 0.0, -v[0]}, {-v[1], v[0], 0.0}}};
    const MotionMatrix skew2 = motionMul(skew, skew);
    MotionMatrix turn;
    for (int i = 0; i != 3; i++) {
      for (int j = 0; j != 3; j++) {
        turn.m[i][j] = (i == j ? 1.0 : 0.0) + skew.m[i][j] + skew2.m[i][j] / (1.0 + cosine);
      }
    }
    return motionMul(turn, r);
  }

  static void alignTwist(const MotionPose& pose, int joint, int child, int left, int right, const double* lateral, MotionMatrix& r) {
    double a[3];
    for (int k = 0; k != 3; k++) {
      a[k] = pose.position[child][k] - pose.position[joint][k];
    }
    const double length = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    for (int k = 0; k != 3; k++) {
      a[k] /= length;
    }
    double x[3];
    double t[3];
    for (int k = 0; k != 3; k++) {
      x[k] = r.m[k][0] * lateral[0] + r.m[k][1] * lateral[1] + r.m[k][2] * lateral[2];
      t[k] = pose.position[left][k] - pose.position[right][k];
    }
    const double ax = a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
    const double at = a[0] * t[0] + a[1] * t[1] + a[2] * t[2];
    for (int k = 0; k != 3; k++) {
      x[k] -= a[k] * ax;
      t[k] -= a[k] * at;
    }
    const bool isDegenerate = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) <= 1e-6 ||
                              sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) <= 1e-6;
    if (isDegenerate) {
      return;
    }
    const double c[3] = {x[1] * t[2] - x[2] * t[1], x[2] * t[0] - x[0] * t[2], x[0] * t[1] - x[1] * t[0]};
    const double angle = atan2(a[0] * c[0] + a[1] * c[1] + a[2] * c[2], x[0] * t[0] + x[1] * t[1] + x[2] * t[2]);
    const MotionMatrix skew = {{{0.0, -a[2], a[1]}, {a[2], 0.0, -a[0]}, {-a[1], a[0], 0.0}}};
    const MotionMatrix skew2 = motionMul(skew, skew);
    MotionMatrix turn;
    for (int i = 0; i != 3; i++) {
      for (int j = 0; j != 3; j++) {
        turn.m[i][j] = (i == j ? 1.0 : 0.0) + sin(angle) * skew.m[i][j] + (1.0 - cos(angle)) * skew2.m[i][j];
      }
    }
    r = motionMul(turn, r);
  }

  static void alignHinge(const MotionPose& pose, int top, int mid, int end, MotionMatrix& upper, MotionMatrix& lower) {
    double u[3];
    double w[3];
    for (int k = 0; k != 3; k++) {
      u[k] = pose.position[mid][k] - pose.position[top][k];
      w[k] = pose.position[end][k] - pose.position[mid][k];
    }
    double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const double ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    const double nn = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const double sine = nn / sqrt(uu * ww);
    const double cosine = (u[0] * w[0] + u[1] * w[1] + u[2] * w[2]) / sqrt(uu * ww);
    const double weight = std::min(std::max((atan2(sine, cosine) - 0.2) / 0.3, 0.0), 1.0);
    if (weight <= 0.0) {
      return;
    }
    for (int k = 0; k != 3; k++) {
      n[k] /= nn;
    }
    MotionMatrix* const bones[2] = {&upper, &lower};
    const double* const axes[2] = {u, w};
    for (int b = 0; b != 2; b++) {
      const double* axis = axes[b];
      const double length = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
      const double a[3] = {axis[0] / length, axis[1] / length, axis[2] / length};
      MotionMatrix& r = *bones[b];
      const double az = a[0] * r.m[0][2] + a[1] * r.m[1][2] + a[2] * r.m[2][2];
      const double z[3] = {r.m[0][2] - a[0] * az, r.m[1][2] - a[1] * az, r.m[2][2] - a[2] * az};
      const double c[3] = {z[1] * n[2] - z[2] * n[1], z[2] * n[0] - z[0] * n[2], z[0] * n[1] - z[1] * n[0]};
      const double angle = weight * atan2(a[0] * c[0] + a[1] * c[1] + a[2] * c[2], z[0] * n[0] + z[1] * n[1] + z[2] * n[2]);
      const MotionMatrix skew = {{{0.0, -a[2], a[1]}, {a[2], 0.0, -a[0]}, {-a[1], a[0], 0.0}}};
      const MotionMatrix skew2 = motionMul(skew, skew);
      MotionMatrix turn;
      for (int i = 0; i != 3; i++) {
        for (int j = 0; j != 3; j++) {
          turn.m[i][j] = (i == j ? 1.0 : 0.0) + sin(angle) * skew.m[i][j] + (1.0 - cos(angle)) * skew2.m[i][j];
        }
      }
      r = motionMul(turn, r);
    }
  }

  void apply(const MotionPose& pose, double grip, float* out) const {
    const std::vector<double>& matrices = model->constant("retarget");
    const std::vector<double>& pivots = model->constant("pivots");
    const std::vector<double>& misc = model->constant("misc");
    const std::vector<int32_t>& source = model->array("RSRC");
    const std::vector<int32_t>& parents = model->array("RPARENT");
    const std::vector<int32_t>& children = model->array("RCHILD");
    const std::vector<double>& directions = model->constant("rdir");
    const std::vector<int32_t>& limbs = model->array("RLIMB");
    const std::vector<int32_t>& twists = model->array("RTWIST");
    const std::vector<double>& laterals = model->constant("rlateral");
    MotionMatrix aligned[kNumBodyJoints];
    for (int i = 0; i != kNumBodyJoints; i++) {
      aligned[i] = alignBone(pose, source[i], children[i], &directions[size_t(i) * 3]);
      if (twists[i * 2] >= 0) {
        alignTwist(pose, source[i], children[i], twists[i * 2], twists[i * 2 + 1], &laterals[size_t(i) * 3], aligned[i]);
      }
    }
    for (size_t l = 0; l + 5 <= limbs.size(); l += 5) {
      alignHinge(pose, limbs[l + 2], limbs[l + 3], limbs[l + 4], aligned[limbs[l]], aligned[limbs[l + 1]]);
    }
    const uint32_t numJoints = getNumJoints();
    LVK_ASSERT(numJoints <= kMaxJoints);
    MotionMatrix rotations[kMaxJoints];
    double translations[kMaxJoints][3];
    for (int i = 0; i != kNumBodyJoints; i++) {
      rotations[i] = motionMul(aligned[i], motionMatrix(&matrices[size_t(i) * 9]));
      if (!i) {
        translations[0][0] = pose.position[0][0] * misc[0];
        translations[0][1] = pivots[1] + (pose.position[0][1] - misc[1]) * misc[0];
        translations[0][2] = pose.position[0][2] * misc[0];
      } else {
        const int p = parents[i];
        const double d[3] = {pivots[i * 3] - pivots[p * 3], pivots[i * 3 + 1] - pivots[p * 3 + 1], pivots[i * 3 + 2] - pivots[p * 3 + 2]};
        for (int k = 0; k != 3; k++) {
          translations[i][k] = translations[p][k] + rotations[p].m[k][0] * d[0] + rotations[p].m[k][1] * d[1] + rotations[p].m[k][2] * d[2];
        }
      }
    }
    separate(rotations, translations);
    curl(pose, grip, rotations, translations);
    for (uint32_t i = 0; i != numJoints; i++) {
      for (int k = 0; k != 9; k++) {
        out[i * 12 + k] = float(rotations[i].m[k / 3][k % 3]);
      }
      for (int k = 0; k != 3; k++) {
        out[i * 12 + 9 + k] = float(translations[i][k]);
      }
    }
  }

  void getSegment(const MotionMatrix* rotations, const double (*translations)[3], int j, double* a, double* b) const {
    const std::vector<int32_t>& ends = model->array("REND");
    const std::vector<double>& tips = model->constant("rtip");
    for (int k = 0; k != 3; k++) {
      a[k] = translations[j][k];
      b[k] = ends[j] >= 0 ? translations[ends[j]][k]
                          : translations[j][k] + rotations[j].m[k][0] * tips[j * 3] + rotations[j].m[k][1] * tips[j * 3 + 1] +
                                rotations[j].m[k][2] * tips[j * 3 + 2];
    }
  }

  static void getClosest(const double* a0, const double* a1, const double* b0, const double* b1, double* pa, double* pb) {
    double u[3];
    double v[3];
    double w[3];
    for (int k = 0; k != 3; k++) {
      u[k] = a1[k] - a0[k];
      v[k] = b1[k] - b0[k];
      w[k] = a0[k] - b0[k];
    }
    const double a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const double b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const double c = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const double d = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
    const double e = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
    const double den = a * c - b * b;
    double s = den > 1e-12 ? std::min(std::max((b * e - c * d) / den, 0.0), 1.0) : 0.0;
    double t = c > 1e-12 ? (b * s + e) / c : 0.0;
    if (t < 0.0) {
      t = 0.0;
      s = a > 1e-12 ? std::min(std::max(-d / a, 0.0), 1.0) : 0.0;
    } else if (t > 1.0) {
      t = 1.0;
      s = a > 1e-12 ? std::min(std::max((b - d) / a, 0.0), 1.0) : 0.0;
    }
    for (int k = 0; k != 3; k++) {
      pa[k] = a0[k] + u[k] * s;
      pb[k] = b0[k] + v[k] * t;
    }
  }

  void separate(MotionMatrix* rotations, double (*translations)[3]) const {
    const std::vector<int32_t>& collisions = model->array("RCOLL");
    const std::vector<double>& radius = model->constant("rradius");
    const size_t kStride = 7;
    for (int iteration = 0; iteration != 3; iteration++) {
      for (size_t c = 0; c + kStride <= collisions.size(); c += kStride) {
        const int root = collisions[c];
        for (size_t bone = 1; bone != 3; bone++) {
          const int j = collisions[c + bone];
          for (size_t leg = 3; leg != kStride; leg++) {
            const int k = collisions[c + leg];
            double a0[3];
            double a1[3];
            double b0[3];
            double b1[3];
            getSegment(rotations, translations, j, a0, a1);
            getSegment(rotations, translations, k, b0, b1);
            double pa[3];
            double pb[3];
            getClosest(a0, a1, b0, b1, pa, pb);
            const double d[3] = {pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]};
            const double dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double depth = radius[j] + radius[k] - dist;
            if (depth <= 0.0 || dist < 1e-6) {
              continue;
            }
            const double n[3] = {d[0] / dist, d[1] / dist, d[2] / dist};
            const double lever[3] = {pa[0] - translations[root][0], pa[1] - translations[root][1], pa[2] - translations[root][2]};
            double axis[3] = {lever[1] * n[2] - lever[2] * n[1], lever[2] * n[0] - lever[0] * n[2], lever[0] * n[1] - lever[1] * n[0]};
            const double length = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            if (length < 1e-6) {
              continue;
            }
            for (int q = 0; q != 3; q++) {
              axis[q] /= length;
            }
            const double angle = depth / sqrt(lever[0] * lever[0] + lever[1] * lever[1] + lever[2] * lever[2]);
            const MotionMatrix skew = {{{0.0, -axis[2], axis[1]}, {axis[2], 0.0, -axis[0]}, {-axis[1], axis[0], 0.0}}};
            const MotionMatrix skew2 = motionMul(skew, skew);
            MotionMatrix turn;
            for (int r = 0; r != 3; r++) {
              for (int q = 0; q != 3; q++) {
                turn.m[r][q] = (r == q ? 1.0 : 0.0) + sin(angle) * skew.m[r][q] + (1.0 - cos(angle)) * skew2.m[r][q];
              }
            }
            const int chain[3] = {root, collisions[c + 1], collisions[c + 2]};
            for (const int m : chain) {
              rotations[m] = motionMul(turn, rotations[m]);
              if (m == root) {
                continue;
              }
              const double rel[3] = {translations[m][0] - translations[root][0],
                                     translations[m][1] - translations[root][1],
                                     translations[m][2] - translations[root][2]};
              for (int q = 0; q != 3; q++) {
                translations[m][q] = translations[root][q] + turn.m[q][0] * rel[0] + turn.m[q][1] * rel[1] + turn.m[q][2] * rel[2];
              }
            }
          }
        }
      }
    }
  }
};

// chains requests through the targets of a scenario and keeps the frames it generated, retargeted
struct LiveMotion {
  struct Key {
    int32_t frame = 0;
    std::string name;
  };
  MotionEngine engine;
  std::vector<Key> keys;
  std::string requestedName;
  double requestedFist = 0.0;
  double lastFist = 0.0;
  MotionRetarget retarget;
  const MotionScenario* scenario = nullptr;
  const MotionPoseLibrary::Entry* pair[2] = {};
  double pairDistance = 0.0;
  MotionPose context[4];
  uint32_t nextTarget = 0;
  uint32_t numRequests = 0;
  uint32_t lastTokens = 0;
  double requestStarted = 0.0;
  double lastSeconds = 0.0;
  std::vector<float> joints;
  std::vector<float> contacts;
  std::vector<double> positions;

  uint32_t numFrames() const {
    return uint32_t(joints.size() / (retarget.getNumJoints() * 12));
  }
  void append(const MotionPose& pose, const double* contact, double grip) {
    const size_t size = size_t(retarget.getNumJoints()) * 12;
    joints.resize(joints.size() + size);
    retarget.apply(pose, grip, &joints[joints.size() - size]);
    for (int i = 0; i != 4; i++) {
      contacts.push_back(contact ? float(contact[i]) : 0.0f);
    }
    for (int j = 0; j != 30; j++) {
      positions.insert(positions.end(), pose.position[j], pose.position[j] + 3);
    }
  }
  void create(const MotionModel& model, const MotionScenario& s, IMotionRuntime* const runtimes[MotionEngine::kNumStages]) {
    scenario = &s;
    retarget.model = &model;
    engine.create(model, runtimes);
    restart(nullptr, nullptr, 0.0);
  }
  // follows the scenario, or alternates between two poses `distance` apart along +Z when they are given
  void restart(const MotionPoseLibrary::Entry* start, const MotionPoseLibrary::Entry* end, double distance) {
    LVK_ASSERT(!engine.isBusy());
    pair[0] = start;
    pair[1] = end;
    pairDistance = distance;
    nextTarget = 0;
    joints.clear();
    contacts.clear();
    positions.clear();
    memcpy(context, start ? start->poses : scenario->start, sizeof(context));
    lastFist = start && start->isFist ? 1.0 : 0.0;
    append(context[3], nullptr, lastFist);
    keys = {{.frame = 0, .name = start ? start->name : scenario->startName}};
  }
  MotionScenario::Target getPairTarget(uint32_t index) const {
    MotionScenario::Target t = {.used = 4};
    memcpy(t.poses, pair[(index + 1) % 2]->poses, sizeof(t.poses));
    for (MotionPose& pose : t.poses) {
      for (int j = 0; j != 30; j++) {
        pose.position[j][2] += pairDistance * double(index + 1);
      }
    }
    return t;
  }
  void request() {
    const MotionScenario::Target t = pair[0] ? getPairTarget(nextTarget) : scenario->targets[nextTarget];
    MotionPose poses[8];
    memcpy(poses, context, sizeof(context));
    memcpy(poses + 4, t.poses, sizeof(t.poses));
    const uint32_t used = t.used & 0xffu;
    const uint32_t tokens = (t.used >> 8) & 0xffu;
    int has[8];
    for (uint32_t i = 0; i != 8; i++) {
      has[i] = i < 4 + used ? 1 : 0;
    }
    int allowed[11] = {};
    for (uint32_t i = 0; i != 9; i++) {
      allowed[i] = !tokens || i + MotionEngine::kMinTokens == tokens ? 1 : 0;
    }
    engine.begin(poses, has, allowed);
    requestedName = pair[0] ? pair[(nextTarget + 1) % 2]->name : t.name;
    requestedFist = (pair[0] ? pair[(nextTarget + 1) % 2]->isFist : (t.used >> 16) & 1u) ? 1.0 : 0.0;
    requestStarted = glfwGetTime();
    nextTarget = pair[0] ? nextTarget + 1 : (nextTarget + 1) % uint32_t(scenario->targets.size());
  }
  void collect() {
    const std::vector<MotionPose>& frames = engine.frames();
    const uint32_t n = uint32_t(frames.size());
    for (uint32_t f = 4; f != n - 3; f++) {
      const double t = double(f - 3) / double(n - 7);
      append(frames[f], &engine.contacts()[size_t(f) * 4], lastFist + (requestedFist - lastFist) * (t * t * (3.0 - 2.0 * t)));
    }
    lastFist = requestedFist;
    for (uint32_t i = 0; i != 4; i++) {
      context[i] = frames[n - 7 + i];
    }
    keys.push_back({.frame = int32_t(numFrames()) - 1, .name = requestedName});
    lastTokens = engine.numTokens();
    lastSeconds = glfwGetTime() - requestStarted;
    numRequests++;
  }
  void trim(uint32_t count) {
    joints.erase(joints.begin(), joints.begin() + size_t(count) * retarget.getNumJoints() * 12);
    contacts.erase(contacts.begin(), contacts.begin() + size_t(count) * 4);
    positions.erase(positions.begin(), positions.begin() + size_t(count) * 90);
    for (Key& k : keys) {
      k.frame -= int32_t(count);
    }
  }
  // keeps `ahead` frames generated past `frame`
  void update(lvk::IContext* ctx, uint32_t frame, uint32_t ahead, uint32_t maxSteps) {
    if (engine.isBusy()) {
      if (engine.update(ctx, maxSteps)) {
        collect();
      }
      return;
    }
    if (numFrames() < frame + ahead) {
      request();
      engine.update(ctx, maxSteps);
    }
  }
};

// a tape scrolling under the playhead: the key poses the motion passes through and the frames the network generates between them
void drawTimeline(const LiveMotion& live, float frame) {
  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float line = ImGui::GetTextLineHeight();
  const float height = 4.5f * line + 2.0f * style.WindowPadding.y;
  ImGui::SetNextWindowPos({viewport->WorkPos.x + 10.0f, viewport->WorkPos.y + viewport->WorkSize.y - height - 10.0f});
  ImGui::SetNextWindowSize({viewport->WorkSize.x - 20.0f, height});
  ImGui::SetNextWindowBgAlpha(0.6f);
  ImGui::Begin("Timeline",
               nullptr,
               ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing);
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const ImVec2 area = ImGui::GetContentRegionAvail();
  const float kSecondsVisible = 8.0f;
  const float scale = area.x / (kSecondsVisible * 30.0f);
  const float playhead = origin.x + area.x * 0.35f;
  const float top = origin.y + 1.4f * line;
  const float bottom = top + 1.6f * line;
  const float below = bottom + 0.4f * line;
  const float numFrames = float(live.numFrames());
  const ImU32 colorsGenerated[2] = {IM_COL32(60, 110, 220, 255), IM_COL32(40, 80, 170, 255)};
  const ImU32 colorPending = IM_COL32(110, 110, 110, 255);
  const ImU32 colorKey = IM_COL32(255, 190, 60, 255);
  const ImU32 colorText = IM_COL32(235, 235, 235, 255);
  const auto toX = [&](float f) { return playhead + (f - frame) * scale; };
  draw->PushClipRect(origin, {origin.x + area.x, origin.y + area.y}, true);
  for (size_t i = 0; i + 1 < live.keys.size(); i++) {
    const float x0 = toX(float(live.keys[i].frame));
    const float x1 = toX(float(live.keys[i + 1].frame));
    draw->AddRectFilled({x0, top}, {x1, bottom}, colorsGenerated[i % 2]);
    char label[64];
    snprintf(label, sizeof(label), "AI: %d frames", live.keys[i + 1].frame - live.keys[i].frame);
    const ImVec2 size = ImGui::CalcTextSize(label);
    if (x1 - x0 > size.x + line) {
      draw->AddText({0.5f * (x0 + x1 - size.x), 0.5f * (top + bottom - size.y)}, colorText, label);
    }
  }
  if (live.engine.isBusy()) {
    const float x0 = toX(numFrames - 1.0f);
    const float x1 = x0 + 56.0f * scale;
    for (float x = x0; x < x1; x += 0.5f * line) {
      draw->AddLine({x, bottom}, {std::min(x + 0.5f * line, x1), top}, colorPending, 2.0f);
    }
    const ImVec2 size = ImGui::CalcTextSize("generating...");
    draw->AddText({0.5f * (x0 + x1 - size.x), 0.5f * (top + bottom - size.y)}, colorText, "generating...");
  }
  for (const LiveMotion::Key& k : live.keys) {
    const float x = toX(float(k.frame));
    draw->AddLine({x, top - 0.2f * line}, {x, bottom}, colorKey, 3.0f);
    draw->AddCircleFilled({x, top - 0.2f * line}, 0.25f * line, colorKey);
    const ImVec2 size = ImGui::CalcTextSize(k.name.c_str());
    draw->AddText({x - 0.5f * size.x, origin.y}, colorKey, k.name.c_str());
  }
  for (int s = int(ceilf((frame - (playhead - origin.x) / scale) / 30.0f)); s * 30.0f < frame + (origin.x + area.x - playhead) / scale;
       s++) {
    const float x = toX(s * 30.0f);
    draw->AddLine({x, bottom}, {x, bottom + 0.3f * line}, colorText);
  }
  draw->AddLine({playhead, top - 0.5f * line}, {playhead, below + line}, IM_COL32(255, 255, 255, 255), 2.0f);
  char now[32];
  snprintf(now, sizeof(now), "%.1f s", frame / 30.0f);
  draw->AddText({playhead + 0.3f * line, below}, colorText, now);
  const char* const legend[2] = {"generated by the network", "key pose"};
  const float legendWidth = ImGui::CalcTextSize(legend[0]).x + ImGui::CalcTextSize(legend[1]).x + 3.0f * line;
  const float lx = origin.x + area.x - legendWidth;
  draw->AddRectFilled({lx, below + 0.25f * line}, {lx + 0.6f * line, below + 0.85f * line}, colorsGenerated[0]);
  draw->AddText({lx + 0.9f * line, below}, colorText, legend[0]);
  const float kx = lx + 1.9f * line + ImGui::CalcTextSize(legend[0]).x;
  draw->AddCircleFilled({kx, below + 0.55f * line}, 0.25f * line, colorKey);
  draw->AddText({kx + 0.5f * line, below}, colorText, legend[1]);
  draw->PopClipRect();
  ImGui::End();
}

void verifyMotionNetwork(VulkanApp& app, const std::string& folder) {
  lvk::IContext* ctx = app.ctx_.get();
  MotionModel model;
  if (!loadMotionModel(app.loadFile((folder + "/motion.bin").c_str()), model)) {
    LLOGW("Cannot load motion.bin\n");
    return;
  }
  const std::vector<uint8_t> test = app.loadFile((folder + "/motion_test.bin").c_str());
  MotionReader reader(test.data(), test.size());
  if (reader.read<uint32_t>() != 0x5451424d || reader.read<uint32_t>() != model.programs.size()) {
    LLOGW("Cannot load motion_test.bin\n");
    return;
  }
  MotionPipelines pipelines;
  if (!pipelines.create(ctx, model.array("EXP"))) {
    LLOGW("No int8 cooperative matrices\n");
    return;
  }
  LLOGL("int8 cooperative matrices %ux%ux%u, subgroup %u\n",
        pipelines.tile.m,
        pipelines.tile.n,
        pipelines.tile.k,
        pipelines.tile.minSubgroupSize);
  for (const MotionProgram& program : model.programs) {
    const uint32_t numTensors = reader.read<uint32_t>();
    std::vector<MotionArray> expected(numTensors);
    for (MotionArray& a : expected) {
      a = reader.array();
    }
    if (!reader.isValid() || numTensors != program.tensors.size()) {
      LLOGW("Bad test vectors of %s\n", program.name.c_str());
      return;
    }
    MotionCooperative runtime;
    if (!runtime.create(ctx, program, pipelines)) {
      LLOGW("Cannot create %s\n", program.name.c_str());
      return;
    }
    for (const MotionPort& port : program.inputs) {
      uint32_t count = 0;
      int32_t* dst = runtime.port(port.name.c_str(), &count);
      LVK_ASSERT(count == expected[port.tensor].count);
      memcpy(dst, expected[port.tensor].data, size_t(count) * sizeof(int32_t));
    }
    runtime.flushInputs();
    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
    runtime.dispatch(buf, 0, runtime.numSteps(), true);
    ctx->wait(ctx->submit(buf));
    const int32_t* acts = runtime.dump();
    std::vector<bool> isWritten(numTensors, false);
    for (const MotionPort& port : program.inputs) {
      isWritten[port.tensor] = true;
    }
    uint32_t numBad = 0;
    for (const MotionOperation& o : program.ops) {
      isWritten[o.out] = true;
      const int32_t* e = (const int32_t*)expected[o.out].data;
      const int32_t* a = acts + runtime.offset(o.out);
      uint32_t numDifferent = 0;
      uint32_t first = 0;
      for (uint32_t i = 0; i != expected[o.out].count; i++) {
        int32_t v = 0;
        memcpy(&v, e + i, sizeof(v));
        if (v != a[i]) {
          first = numDifferent ? first : i;
          numDifferent++;
        }
      }
      if (numDifferent && numBad < 4) {
        int32_t v = 0;
        memcpy(&v, e + first, sizeof(v));
        const MotionTensor& t = program.tensors[o.out];
        LLOGW("%s: op %u (type %u) tensor %u [%ux%u]: %u of %u differ, first at %u: expected %d, got %d\n",
              program.name.c_str(),
              uint32_t(&o - program.ops.data()),
              o.type,
              o.out,
              t.rows,
              t.channels,
              numDifferent,
              expected[o.out].count,
              first,
              v,
              a[first]);
      }
      numBad += numDifferent ? 1 : 0;
    }
    const uint32_t numRuns = 20;
    const double t0 = glfwGetTime();
    for (uint32_t i = 0; i != numRuns; i++) {
      lvk::ICommandBuffer& b = ctx->acquireCommandBuffer();
      runtime.dispatch(b, 0, runtime.numSteps());
      ctx->wait(ctx->submit(b));
    }
    const double ms = (glfwGetTime() - t0) * 1000.0 / numRuns;
    LLOGL("%s: %zu ops, %u dispatches, %.1f MB of weights, %u tensors differ, %.2f ms\n",
          program.name.c_str(),
          program.ops.size(),
          runtime.numSteps(),
          double(runtime.numWeights()) / 1e6,
          numBad,
          ms);
  }
  MotionScenario scenario;
  if (!loadMotionScenario(app.loadFile((folder + "/motion_scenario.bin").c_str()), scenario)) {
    LLOGW("Cannot load motion_scenario.bin\n");
    return;
  }
  MotionGraph graphs[MotionEngine::kNumStages];
  bool hasGraphs = ctx->supportsTensorsARM() && ctx->supportsDataGraphARM();
  if (!hasGraphs) {
    LLOGW("VK_ARM_tensors and VK_ARM_data_graph are not available\n");
  }
  MotionReader graphReader(test.data(), test.size());
  graphReader.read<uint32_t>();
  graphReader.read<uint32_t>();
  for (uint32_t i = 0; i != MotionEngine::kNumStages && hasGraphs; i++) {
    const MotionProgram& program = model.programs[i];
    const uint32_t numTensors = graphReader.read<uint32_t>();
    std::vector<MotionArray> expected(numTensors);
    for (MotionArray& a : expected) {
      a = graphReader.array();
    }
    const double t0 = glfwGetTime();
    hasGraphs = graphs[i].create(ctx, program, model.array("EXP"));
    if (!hasGraphs) {
      break;
    }
    const double seconds = glfwGetTime() - t0;
    for (const MotionPort& port : program.inputs) {
      uint32_t count = 0;
      int32_t* dst = graphs[i].port(port.name.c_str(), &count);
      memcpy(dst, expected[port.tensor].data, size_t(count) * sizeof(int32_t));
    }
    graphs[i].flushInputs();
    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();
    graphs[i].dispatch(buf, 0, 1);
    ctx->wait(ctx->submit(buf));
    graphs[i].fetchOutputs();
    for (const MotionPort& port : program.outputs) {
      uint32_t count = 0;
      const int32_t* values = graphs[i].port(port.name.c_str(), &count);
      uint32_t numDifferent = 0;
      int32_t maxDifference = 0;
      for (uint32_t k = 0; k != count; k++) {
        int32_t v = 0;
        memcpy(&v, expected[port.tensor].data + size_t(k) * 4, 4);
        numDifferent += v != values[k] ? 1 : 0;
        maxDifference = std::max(maxDifference, abs(v - values[k]));
      }
      LLOGL("graph %s output %s: %u of %u differ, max %d\n", program.name.c_str(), port.name.c_str(), numDifferent, count, maxDifference);
    }
    const uint32_t numRuns = 10;
    const double t1 = glfwGetTime();
    for (uint32_t k = 0; k != numRuns; k++) {
      lvk::ICommandBuffer& b = ctx->acquireCommandBuffer();
      graphs[i].dispatch(b, 0, 1);
      ctx->wait(ctx->submit(b));
    }
    LLOGL("graph %s: %u TOSA operators, created in %.1f s, %.2f ms\n",
          program.name.c_str(),
          graphs[i].numOps(),
          seconds,
          (glfwGetTime() - t1) * 1000.0 / numRuns);
  }
  MotionCooperative stages[MotionEngine::kNumStages];
  IMotionRuntime* runtimes[MotionEngine::kNumStages];
  for (uint32_t i = 0; i != MotionEngine::kNumStages; i++) {
    stages[i].create(ctx, model.programs[i], pipelines);
    runtimes[i] = &stages[i];
  }
  LiveMotion live;
  live.create(model, scenario, runtimes);
  const std::vector<uint8_t> glue = app.loadFile((folder + "/motion_glue.bin").c_str());
  MotionReader trace(glue.data(), glue.size());
  if (trace.read<uint32_t>() == 0x4751424d && trace.read<uint32_t>() == MotionEngine::kNumStages) {
    live.request();
    for (uint32_t stage = 0; stage != MotionEngine::kNumStages; stage++) {
      const uint32_t numPorts = trace.read<uint32_t>();
      std::vector<std::pair<std::string, MotionArray>> expected(numPorts);
      for (std::pair<std::string, MotionArray>& e : expected) {
        e.first = trace.name16();
        e.second = trace.array();
      }
      const auto compare = [&](bool isInput) {
        for (const std::pair<std::string, MotionArray>& e : expected) {
          bool isInputPort = false;
          for (const MotionPort& port : model.programs[stage].inputs) {
            isInputPort = isInputPort || port.name == e.first;
          }
          if (isInputPort != isInput) {
            continue;
          }
          uint32_t count = 0;
          const int32_t* values = stages[stage].port(e.first.c_str(), &count);
          uint32_t numDifferent = 0;
          int32_t maxDifference = 0;
          for (uint32_t i = 0; i != std::min(count, e.second.count); i++) {
            int32_t v = 0;
            memcpy(&v, e.second.data + size_t(i) * 4, 4);
            numDifferent += v != values[i] ? 1 : 0;
            maxDifference = std::max(maxDifference, abs(v - values[i]));
          }
          LLOGL("stage %u %s %s: %u of %u differ, max %d\n",
                stage,
                isInput ? "input" : "output",
                e.first.c_str(),
                numDifferent,
                count,
                maxDifference);
        }
      };
      compare(true);
      while (live.engine.stage() == stage) {
        live.engine.update(ctx, ~0u);
        ctx->wait(live.engine.submitted());
        if (live.engine.stepsLeft() == 0) {
          compare(false);
          live.engine.update(ctx, ~0u);
        }
      }
    }
    live.collect();
    live = LiveMotion();
    live.create(model, scenario, runtimes);
  }
  for (uint32_t pass = 0; pass != (hasGraphs ? 2u : 1u); pass++) {
    IMotionRuntime* graphRuntimes[MotionEngine::kNumStages];
    for (uint32_t i = 0; i != MotionEngine::kNumStages; i++) {
      graphRuntimes[i] = &graphs[i];
    }
    live = LiveMotion();
    live.create(model, scenario, pass ? graphRuntimes : runtimes);
    const double t0 = glfwGetTime();
    for (size_t i = 0; i != scenario.targets.size(); i++) {
      live.request();
      live.engine.run(ctx);
      live.collect();
    }
    const double ms = (glfwGetTime() - t0) * 1000.0 / double(scenario.targets.size());
    double maxPosition = 0.0;
    double maxJoint = 0.0;
    for (size_t i = 0; i != std::min(live.positions.size(), scenario.positions.size()); i++) {
      maxPosition = std::max(maxPosition, fabs(live.positions[i] - scenario.positions[i]));
    }
    for (size_t i = 0; i != std::min(live.joints.size(), scenario.joints.size()); i++) {
      maxJoint = std::max(maxJoint, fabs(double(live.joints[i]) - scenario.joints[i]));
    }
    LLOGL(
        "scenario on %s: %u frames (expected %zu), max position difference %.6f m, max retargeted joint difference %.6f, %.2f ms per "
        "request\n",
        pass ? "the data graph" : "cooperative matrices",
        live.numFrames(),
        scenario.positions.size() / 90,
        maxPosition,
        maxJoint,
        ms);
  }
}

VULKAN_APP_MAIN {
  std::vector<std::string> animNames;
  float spacing = 1.2f;
  int numTargetTriangles = 0;
  float simplifyError = 0.02f;
  vec3 cameraPos = vec3(0.6f, 1.5f, 4.5f);
  bool isThirdPerson = true;
  vec3 cameraTarget = vec3(0.6f, 1.0f, 0.0f);
  bool isVerifying = false;
  bool isGraph = false;
  bool hasUI = true;
  std::string poseNames[2];
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--anim") && i + 1 < argc) {
      animNames.push_back(argv[++i]);
    } else if (!strcmp(argv[i], "--spacing") && i + 1 < argc) {
      spacing = (float)atof(argv[++i]);
    } else if (!strcmp(argv[i], "--camera") && i + 6 < argc) {
      cameraPos = vec3((float)atof(argv[i + 1]), (float)atof(argv[i + 2]), (float)atof(argv[i + 3]));
      isThirdPerson = false;
      cameraTarget = vec3((float)atof(argv[i + 4]), (float)atof(argv[i + 5]), (float)atof(argv[i + 6]));
      i += 6;
    } else if (!strcmp(argv[i], "--poses") && i + 2 < argc) {
      poseNames[0] = argv[i + 1];
      poseNames[1] = argv[i + 2];
      i += 2;
    } else if (!strcmp(argv[i], "--no-ui")) {
      hasUI = false;
    } else if (!strcmp(argv[i], "--verify")) {
      isVerifying = true;
    } else if (!strcmp(argv[i], "--network") && i + 1 < argc) {
      isGraph = !strcmp(argv[++i], "graph");
    } else if (!strcmp(argv[i], "--triangles") && i + 1 < argc) {
      numTargetTriangles = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--simplify-error") && i + 1 < argc) {
      simplifyError = (float)atof(argv[++i]);
    }
  }
  const bool isLive = animNames.empty();

  const VulkanAppConfig cfg{
      .width = 1920,
      .height = 1080,
      .initialCameraPos = cameraPos,
      .initialCameraTarget = cameraTarget,
      .contextConfig = {.enableValidationGpuAV = false, .layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"}},
  };
  VULKAN_APP_DECLARE(app, cfg);

  lvk::IContext* ctx = app.ctx_.get();

  const std::string folder = (std::filesystem::path(app.folderContentRoot_) / "src/neural/motion").string();
  if (isVerifying) {
    verifyMotionNetwork(app, folder);
    VULKAN_APP_EXIT();
  }
  const std::string einarFolder = (std::filesystem::path(app.folderContentRoot_) / "src/einar").string();
  const std::vector<uint8_t> body = app.loadFile((einarFolder + "/einar_body.bin").c_str());
  if (body.size() < 16 || memcmp(body.data(), "BOD3", 4)) {
    LLOGW("Cannot load einar_body.bin\n");
    std::terminate();
  }
  uint32_t header[3];
  memcpy(header, body.data() + 4, sizeof(header));
  const uint32_t numSourceVertices = header[0];
  const uint32_t numSourceIndices = header[1];
  const uint32_t numJoints = header[2];
  const size_t bodySize =
      16 + size_t(numSourceVertices) * sizeof(Vertex) + size_t(numSourceIndices) * sizeof(uint32_t) + size_t(numJoints) * sizeof(vec4);
  if (body.size() < bodySize || !numJoints) {
    LLOGW("einar_body.bin is truncated\n");
    std::terminate();
  }
  std::vector<Vertex> vertices(numSourceVertices);
  std::vector<uint32_t> indices(numSourceIndices);
  memcpy(vertices.data(), body.data() + 16, vertices.size() * sizeof(Vertex));
  memcpy(indices.data(), body.data() + 16 + vertices.size() * sizeof(Vertex), indices.size() * sizeof(uint32_t));
  std::vector<vec4> pivots(numJoints);
  memcpy(pivots.data(), body.data() + 16 + vertices.size() * sizeof(Vertex) + indices.size() * sizeof(uint32_t), numJoints * sizeof(vec4));
  if (numTargetTriangles > 0 && (uint32_t)numTargetTriangles < numSourceIndices / 3) {
    std::vector<float> attributes((size_t)numSourceVertices * 5);
    for (uint32_t i = 0; i != numSourceVertices; i++) {
      const Vertex& v = vertices[i];
      const float values[5] = {v.normal.x, v.normal.y, v.normal.z, v.u, v.v};
      memcpy(&attributes[(size_t)i * 5], values, sizeof(values));
    }
    const float weights[5] = {0.5f, 0.5f, 0.5f, 4.0f, 4.0f};
    const size_t target = (size_t)numTargetTriangles * 3;
    std::vector<uint32_t> simplified(numSourceIndices);
    simplified.resize(meshopt_simplifyWithAttributes(simplified.data(),
                                                     indices.data(),
                                                     indices.size(),
                                                     &vertices[0].position.x,
                                                     vertices.size(),
                                                     sizeof(Vertex),
                                                     attributes.data(),
                                                     5 * sizeof(float),
                                                     weights,
                                                     5,
                                                     nullptr,
                                                     target,
                                                     simplifyError,
                                                     meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPrune,
                                                     nullptr));
    meshopt_optimizeVertexCache(simplified.data(), simplified.data(), simplified.size(), vertices.size());
    std::vector<Vertex> remapped(vertices.size());
    remapped.resize(meshopt_optimizeVertexFetch(
        remapped.data(), simplified.data(), simplified.size(), vertices.data(), vertices.size(), sizeof(Vertex)));
    vertices = std::move(remapped);
    indices = std::move(simplified);
  }
  const uint32_t numVertices = (uint32_t)vertices.size();
  const uint32_t numIndices = (uint32_t)indices.size();
  const size_t vertexBytes = vertices.size() * sizeof(Vertex);
  const size_t indexBytes = indices.size() * sizeof(uint32_t);
  LLOGL("Body: %u -> %u triangles, %u -> %u vertices\n", numSourceIndices / 3, numIndices / 3, numSourceVertices, numVertices);

  const auto loadTexture = [&](const char* name, bool isColor) -> lvk::Holder<lvk::TextureHandle> {
    const std::vector<uint8_t> file = app.loadFile((einarFolder + "/" + name).c_str());
    int width = 0;
    int height = 0;
    int channels = 0;
    uint8_t* pixels = file.empty() ? nullptr : stbi_load_from_memory(file.data(), (int)file.size(), &width, &height, &channels, 4);
    if (!pixels) {
      LLOGW("Cannot load %s\n", name);
      std::terminate();
    }
    lvk::Holder<lvk::TextureHandle> texture = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = isColor ? lvk::Format_RGBA_SRGB8 : lvk::Format_RGBA_UN8,
        .dimensions = {(uint32_t)width, (uint32_t)height},
        .usage = lvk::TextureUsageBits_Sampled,
        .numMipLevels = lvk::calcNumMipLevels((uint32_t)width, (uint32_t)height),
        .data = pixels,
        .generateMipmaps = true,
        .debugName = name,
    });
    stbi_image_free(pixels);
    return texture;
  };
  lvk::Holder<lvk::TextureHandle> texAlbedo = loadTexture("einar_albedo.png", true);
  lvk::Holder<lvk::TextureHandle> texNormal = loadTexture("einar_normal.png", false);
  lvk::Holder<lvk::TextureHandle> texMaterial = loadTexture("einar_material.png", false);
  lvk::Holder<lvk::TextureHandle> texLayers = loadTexture("einar_layers.png", false);
  lvk::Holder<lvk::TextureHandle> texSatchelAlbedo = loadTexture("einar_satchel_albedo.png", true);
  lvk::Holder<lvk::TextureHandle> texSatchelNormal = loadTexture("einar_satchel_normal.png", false);
  lvk::Holder<lvk::TextureHandle> texSatchelMaterial = loadTexture("einar_satchel_material.png", false);
  lvk::Holder<lvk::TextureHandle> texSatchelLayers = loadTexture("einar_satchel_layers.png", false);
  lvk::Holder<lvk::SamplerHandle> sampler =
      ctx->createSampler({.mipMap = lvk::SamplerMip_Linear, .maxAnisotropic = 8, .debugName = "Sampler: body"});

  Environment environment;
  lvk::Holder<lvk::TextureHandle> texEnvironment;
  {
    std::vector<uint8_t> data = app.loadFile((app.folderContentRoot_ + "src/skybox_hdr/immenstadter_horn_8k.hdr").c_str());
    if (data.empty()) {
      data = app.loadFile((app.folderContentRoot_ + "src/skybox_hdr/immenstadter_horn_2k.hdr").c_str());
    }
    int width = 0;
    int height = 0;
    int channels = 0;
    float* texels = data.empty() ? nullptr : stbi_loadf_from_memory(data.data(), (int)data.size(), &width, &height, &channels, 4);
    if (!texels) {
      LLOGW("Cannot load the environment\n");
      std::terminate();
    }
    environment = extractSun(texels, (size_t)width, (size_t)height);
    environment.numMipLevels = lvk::calcNumMipLevels((uint32_t)width, (uint32_t)height);
    const std::vector<uint32_t> packed = packEnvironment(texels, (size_t)width, (size_t)height, environment.numMipLevels);
    stbi_image_free(texels);
    texEnvironment = ctx->createTexture({
        .type = lvk::TextureType_2D,
        .format = lvk::Format_E5B9G9R9_UF,
        .dimensions = {(uint32_t)width, (uint32_t)height},
        .usage = lvk::TextureUsageBits_Sampled,
        .numMipLevels = environment.numMipLevels,
        .data = packed.data(),
        .dataNumMipLevels = environment.numMipLevels,
        .debugName = "Texture: environment",
    });
    LLOGL("Environment: sun (%.2f %.2f %.2f), irradiance (%.2f %.2f %.2f)\n",
          environment.sunDirection.x,
          environment.sunDirection.y,
          environment.sunDirection.z,
          environment.sunIrradiance.x,
          environment.sunIrradiance.y,
          environment.sunIrradiance.z);
  }
  lvk::Holder<lvk::SamplerHandle> samplerEnvironment = ctx->createSampler({.mipMap = lvk::SamplerMip_Linear,
                                                                           .wrapU = lvk::SamplerWrap_Repeat,
                                                                           .wrapV = lvk::SamplerWrap_Clamp,
                                                                           .debugName = "Sampler: environment"});
  std::vector<HairPoint> hairPoints;
  std::vector<uint32_t> hairIndices;
  loadHair(app.loadFile((einarFolder + "/hair.bin").c_str()), hairPoints, hairIndices);
  lvk::Holder<lvk::BufferHandle> bufHairPoints;
  lvk::Holder<lvk::BufferHandle> bufHairIndices;
  if (!hairIndices.empty()) {
    bufHairPoints = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = hairPoints.size() * sizeof(HairPoint),
        .data = hairPoints.data(),
        .debugName = "Buffer: hair points",
    });
    bufHairIndices = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Index,
        .storage = lvk::StorageType_Device,
        .size = hairIndices.size() * sizeof(uint32_t),
        .data = hairIndices.data(),
        .debugName = "Buffer: hair indices",
    });
  }
  const uint32_t kShadowSize = 2048;
  lvk::Holder<lvk::TextureHandle> texShadow = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_Z_F32,
      .dimensions = {kShadowSize, kShadowSize},
      .usage = lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_Sampled,
      .debugName = "Texture: shadow map",
  });
  lvk::Holder<lvk::SamplerHandle> samplerShadow = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .depthCompareOp = lvk::CompareOp_LessEqual,
      .depthCompareEnabled = true,
      .debugName = "Sampler: shadow",
  });
  lvk::Holder<lvk::BufferHandle> bufFrame = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(FrameData),
      .debugName = "Buffer: frame",
  });

  MotionModel motionModel;
  MotionScenario scenario;
  MotionPoseLibrary poseLibrary;
  MotionPipelines motionPipelines;
  MotionCooperative motionStages[MotionEngine::kNumStages];
  MotionGraph motionGraphs[MotionEngine::kNumStages];
  IMotionRuntime* cooperativeRuntimes[MotionEngine::kNumStages] = {};
  IMotionRuntime* graphRuntimes[MotionEngine::kNumStages] = {};
  const bool hasGraphSupport = ctx->supportsTensorsARM() && ctx->supportsDataGraphARM();
  bool hasCooperative = false;
  bool hasGraphs = false;
  bool wantsGraph = isGraph;
  LiveMotion live;
  const auto createGraphs = [&]() -> bool {
    if (hasGraphs || !hasGraphSupport) {
      return hasGraphs;
    }
    const double t0 = glfwGetTime();
    for (uint32_t i = 0; i != MotionEngine::kNumStages; i++) {
      if (!motionGraphs[i].create(ctx, motionModel.programs[i], motionModel.array("EXP"))) {
        return false;
      }
      graphRuntimes[i] = &motionGraphs[i];
    }
    LLOGL("The data graphs were created in %.1f s\n", glfwGetTime() - t0);
    hasGraphs = true;
    return true;
  };
  struct GraphBuild {
    std::thread thread;
    std::atomic<uint32_t> numDone = 0;
    std::atomic<bool> isFinished = false;
    std::atomic<bool> isCancelled = false;
    bool isRunning = false;
    bool hasFailed = false;
    uint32_t numReported = 0;
    double startTime = 0.0;
    double stageTime = 0.0;
  };
  GraphBuild build;
  const auto startGraphs = [&]() -> bool {
    for (uint32_t i = 0; i != MotionEngine::kNumStages; i++) {
      if (!motionGraphs[i].prepare(ctx, motionModel.programs[i], motionModel.array("EXP"))) {
        return false;
      }
    }
    build.isRunning = true;
    build.startTime = glfwGetTime();
    build.stageTime = build.startTime;
    build.thread = std::thread([&]() {
      for (uint32_t i = 0; i != MotionEngine::kNumStages && !build.isCancelled; i++) {
        if (!motionGraphs[i].finish()) {
          break;
        }
        build.numDone++;
      }
      build.isFinished = true;
    });
    return true;
  };
  const auto getGraphProgress = [&]() -> float {
    const double now = glfwGetTime();
    const uint32_t numDone = build.numDone;
    if (numDone != build.numReported) {
      build.numReported = numDone;
      build.stageTime = now;
    }
    uint32_t numOpsDone = 0;
    uint32_t numOps = 0;
    for (uint32_t i = 0; i != MotionEngine::kNumStages; i++) {
      numOps += motionGraphs[i].numOps();
      numOpsDone += i < numDone ? motionGraphs[i].numOps() : 0;
    }
    if (numDone == MotionEngine::kNumStages) {
      return 1.0f;
    }
    const double secondsPerOp = numOpsDone ? (build.stageTime - build.startTime) / numOpsDone : 0.009;
    const uint32_t numOpsCurrent = motionGraphs[numDone].numOps();
    const double part = std::min(0.95, (now - build.stageTime) / (secondsPerOp * numOpsCurrent));
    return float((numOpsDone + numOpsCurrent * part) / numOps);
  };
  std::vector<Animation> animations;
  if (isLive) {
    if (!loadMotionModel(app.loadFile((folder + "/motion.bin").c_str()), motionModel) ||
        !loadMotionScenario(app.loadFile((folder + "/motion_scenario.bin").c_str()), scenario)) {
      LLOGW("Cannot load motion.bin or motion_scenario.bin\n");
      std::terminate();
    }
    loadMotionPoses(app.loadFile((folder + "/motion_poses.bin").c_str()), poseLibrary);
    hasCooperative = motionPipelines.create(ctx, motionModel.array("EXP"));
    for (uint32_t i = 0; i != MotionEngine::kNumStages && hasCooperative; i++) {
      motionStages[i].create(ctx, motionModel.programs[i], motionPipelines);
      cooperativeRuntimes[i] = &motionStages[i];
    }
    isGraph = !hasCooperative && createGraphs();
    if (!isGraph && !hasCooperative) {
      LLOGW("The network needs VK_KHR_cooperative_matrix with int8 matrices or VK_ARM_data_graph\n");
      std::terminate();
    }
    wantsGraph = isGraph || (wantsGraph && hasGraphSupport);
    live.create(motionModel, scenario, isGraph ? graphRuntimes : cooperativeRuntimes);
    if (live.retarget.getNumJoints() != numJoints) {
      LLOGW("The retargeting glue has %u joints, einar_body.bin %u\n", live.retarget.getNumJoints(), numJoints);
      std::terminate();
    }
    animations.push_back({.name = "network", .numFrames = 1, .numJoints = live.retarget.getNumJoints()});
  }
  for (const std::string& name : animNames) {
    const std::vector<uint8_t> file = app.loadFile((folder + "/" + name + ".anim").c_str());
    if (file.size() < 16 || memcmp(file.data(), "ANIM", 4)) {
      LLOGW("Cannot load %s.anim\n", name.c_str());
      continue;
    }
    uint32_t h[3];
    memcpy(h, file.data() + 4, sizeof(h));
    const size_t animSize = 16 + size_t(h[0]) * h[1] * 12 * sizeof(float) + size_t(h[0]) * 4 * sizeof(float);
    if (file.size() < animSize || !h[0] || h[1] != numJoints) {
      LLOGW("%s.anim is truncated or not for %u joints\n", name.c_str(), numJoints);
      continue;
    }
    Animation a = {.name = name, .numFrames = h[0], .numJoints = h[1]};
    a.data.resize((size_t)h[0] * h[1] * 12);
    memcpy(a.data.data(), file.data() + 16, a.data.size() * sizeof(float));
    a.contacts.resize((size_t)h[0] * 4);
    memcpy(a.contacts.data(), file.data() + 16 + a.data.size() * sizeof(float), a.contacts.size() * sizeof(float));
    animations.push_back(std::move(a));
  }
  if (animations.empty()) {
    std::terminate();
  }

  lvk::Holder<lvk::BufferHandle> bufVertices = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = vertexBytes,
      .data = vertices.data(),
      .debugName = "Buffer: vertices",
  });
  lvk::Holder<lvk::BufferHandle> bufIndices = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Index,
      .storage = lvk::StorageType_Device,
      .size = indexBytes,
      .data = indices.data(),
      .debugName = "Buffer: indices",
  });
  std::vector<lvk::Holder<lvk::BufferHandle>> bufJoints;
  for (size_t i = 0; i != animations.size(); i++) {
    bufJoints.push_back(ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = numJoints * sizeof(mat4),
        .debugName = "Buffer: joints",
    }));
  }

  const std::string sourceVS = std::string(codeFrame) + codeVS;
  const std::string sourceShadowFS = std::string(codeFrame) + codeShadowFS;
  const std::string sourceFS = std::string(codeFrame) + codeLighting + codeFS;
  const std::string sourceGroundVS = std::string(codeFrame) + codeGroundVS;
  const std::string sourceGroundFS = std::string(codeFrame) + codeLighting + codeGroundFS;
  const std::string sourceSkyVS = std::string(codeFrame) + codeSkyVS;
  const std::string sourceSkyFS = std::string(codeFrame) + codeLighting + codeSkyFS;
  lvk::Holder<lvk::ShaderModuleHandle> vert = ctx->createShaderModule({sourceVS.c_str(), lvk::Stage_Vert, "Shader Module: body (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> frag = ctx->createShaderModule({sourceFS.c_str(), lvk::Stage_Frag, "Shader Module: body (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> fragShadow =
      ctx->createShaderModule({sourceShadowFS.c_str(), lvk::Stage_Frag, "Shader Module: shadow (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> vertGround =
      ctx->createShaderModule({sourceGroundVS.c_str(), lvk::Stage_Vert, "Shader Module: ground (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> fragGround =
      ctx->createShaderModule({sourceGroundFS.c_str(), lvk::Stage_Frag, "Shader Module: ground (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> vertSky =
      ctx->createShaderModule({sourceSkyVS.c_str(), lvk::Stage_Vert, "Shader Module: sky (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> fragSky =
      ctx->createShaderModule({sourceSkyFS.c_str(), lvk::Stage_Frag, "Shader Module: sky (frag)"});
  lvk::Holder<lvk::RenderPipelineHandle> pipelineShadow = ctx->createRenderPipeline({
      .smVert = vert,
      .smFrag = fragShadow,
      .depthFormat = lvk::Format_Z_F32,
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: shadow",
  });
  const std::string sourceHairVS = std::string(codeFrame) + codeHairVS;
  const std::string sourceHairFS = std::string(codeFrame) + codeLighting + codeHairFS;
  lvk::Holder<lvk::ShaderModuleHandle> vertHair =
      ctx->createShaderModule({sourceHairVS.c_str(), lvk::Stage_Vert, "Shader Module: hair (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> fragHair =
      ctx->createShaderModule({sourceHairFS.c_str(), lvk::Stage_Frag, "Shader Module: hair (frag)"});
  lvk::Holder<lvk::RenderPipelineHandle> pipelineHair = ctx->createRenderPipeline({
      .topology = lvk::Topology_Line,
      .smVert = vertHair,
      .smFrag = fragHair,
      .color = {{.format = ctx->getSwapchainFormat(),
                 .blendEnabled = true,
                 .srcRGBBlendFactor = lvk::BlendFactor_SrcAlpha,
                 .dstRGBBlendFactor = lvk::BlendFactor_OneMinusSrcAlpha}},
      .depthFormat = app.getDepthFormat(),
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: hair",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineSky = ctx->createRenderPipeline({
      .smVert = vertSky,
      .smFrag = fragSky,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = app.getDepthFormat(),
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: sky",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineBody = ctx->createRenderPipeline({
      .smVert = vert,
      .smFrag = frag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = app.getDepthFormat(),
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: body",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelineGround = ctx->createRenderPipeline({
      .smVert = vertGround,
      .smFrag = fragGround,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .depthFormat = app.getDepthFormat(),
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: ground",
  });

  float time = 0.0f;
  float speed = 1.0f;
  bool isPlaying = true;
  bool isFollowing = true;
  const bool isOverlaid = false;
  const bool hasNormalMap = true;
  const float exposure = 0.0f;
  const int maxSteps = 64;
  const int framesAhead = 30;
  bool isPair = false;
  bool needsRestart = false;
  int poseStart = 0;
  int poseEnd = 0;
  float pairDistance = 0.0f;
  for (int i = 0; i != int(poseLibrary.entries.size()); i++) {
    poseStart = poseLibrary.entries[i].name == poseNames[0] ? i : poseStart;
    poseEnd = poseLibrary.entries[i].name == poseNames[1] ? i : poseEnd;
  }
  if (!poseNames[0].empty() && !poseLibrary.entries.empty()) {
    isPair = true;
    needsRestart = true;
    pairDistance = 0.75f * float(getPoseSpeed(poseLibrary.entries[poseStart]) + getPoseSpeed(poseLibrary.entries[poseEnd]));
  }

  ThirdPersonCamera thirdPerson;
  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    if (isLive) {
      const uint32_t kMaxFrames = 3600;
      if (live.numFrames() > kMaxFrames && time * 30.0f > float(kMaxFrames / 2 + 2)) {
        live.trim(kMaxFrames / 2);
        time -= float(kMaxFrames / 2) / 30.0f;
      }
      if (wantsGraph && !hasGraphs && !build.isRunning && !build.hasFailed) {
        build.hasFailed = !startGraphs();
      }
      if (build.isRunning && build.isFinished) {
        build.thread.join();
        build.isRunning = false;
        hasGraphs = build.numDone == MotionEngine::kNumStages;
        build.hasFailed = !hasGraphs;
        for (uint32_t i = 0; i != MotionEngine::kNumStages && hasGraphs; i++) {
          graphRuntimes[i] = &motionGraphs[i];
        }
        LLOGL("The data graphs were created in %.1f s\n", glfwGetTime() - build.startTime);
      }
      wantsGraph = wantsGraph && !build.hasFailed;
      if (wantsGraph != isGraph && !live.engine.isBusy() && (hasGraphs || !wantsGraph)) {
        isGraph = wantsGraph;
        live.engine.setRuntimes(isGraph ? graphRuntimes : cooperativeRuntimes);
      }
      if (needsRestart && !live.engine.isBusy()) {
        needsRestart = false;
        time = 0.0f;
        live.restart(isPair ? &poseLibrary.entries[poseStart] : nullptr, isPair ? &poseLibrary.entries[poseEnd] : nullptr, pairDistance);
      }
      live.update(ctx, uint32_t(time * 30.0f), uint32_t(framesAhead), uint32_t(maxSteps));
      animations[0].numFrames = live.numFrames();
    }
    uint32_t numFrames = animations[0].numFrames;
    for (const Animation& a : animations) {
      numFrames = std::min(numFrames, a.numFrames);
    }
    const float duration = float(numFrames - 1) / 30.0f;
    if (isPlaying) {
      time = isLive ? std::min(time + deltaSeconds * speed, duration) : fmodf(time + deltaSeconds * speed, duration);
    }
    const float framePosition = std::clamp(time * 30.0f, 0.0f, float(numFrames - 1));
    const uint32_t frame = std::min((uint32_t)framePosition, numFrames - 1);
    const uint32_t nextFrame = std::min(frame + 1, numFrames - 1);
    const float blend = framePosition - float(frame);

    vec3 origin = vec3(0.0f);
    vec3 hips = vec3(0.0f);
    vec3 shadowCenter = vec3(0.0f);
    std::vector<mat4> joints(numJoints);
    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();
    for (size_t i = 0; i != animations.size(); i++) {
      const Animation& a = animations[i];
      for (uint32_t j = 0; j != numJoints; j++) {
        const float* data = isLive && !i ? live.joints.data() : a.data.data();
        const float* f0 = &data[((size_t)frame * a.numJoints + j) * 12];
        const float* f1 = &data[((size_t)nextFrame * a.numJoints + j) * 12];
        float m[12];
        for (int k = 0; k != 12; k++) {
          m[k] = glm::mix(f0[k], f1[k], blend);
        }
        const mat3 rotation = mat3(vec3(m[0], m[3], m[6]), vec3(m[1], m[4], m[7]), vec3(m[2], m[5], m[8]));
        const vec3 translation = vec3(m[9], m[10], m[11]);
        if (!i && !j) {
          hips = translation;
          origin = isFollowing || isThirdPerson ? vec3(translation.x, 0.0f, translation.z) : vec3(0.0f);
        }
        const vec3 offset = vec3(isOverlaid ? 0.0f : spacing * float(i), 0.0f, 0.0f) - origin;
        mat4 matrix = mat4(rotation);
        matrix[3] = vec4(translation - rotation * vec3(pivots[j]) + offset, 1.0f);
        joints[j] = matrix;
        if (!j) {
          shadowCenter += (translation + offset) / float(animations.size());
        }
      }
      buffer.cmdUpdateBuffer(bufJoints[i], 0, numJoints * sizeof(mat4), joints.data());
    }

    const mat4 proj = glm::perspective(glm::radians(45.0f), views[0].aspectRatio, 0.05f, 200.0f);
    thirdPerson.update(hips, deltaSeconds, app.mouseState_.pos, app.mouseState_.pressedLeft && !ImGui::GetIO().WantCaptureMouse);
    const vec3 cameraPosition = isThirdPerson ? thirdPerson.getPosition() - origin : app.camera_.getPosition();
    const mat4 view = isThirdPerson ? glm::lookAt(cameraPosition, thirdPerson.target - origin, vec3(0.0f, 1.0f, 0.0f))
                                    : app.camera_.getViewMatrix();
    const mat4 viewProj = proj * view;
    const float shadowRadius = 1.8f + 0.5f * (isOverlaid ? 0.0f : spacing) * float(animations.size() - 1);
    const vec3 shadowTarget = vec3(shadowCenter.x, 1.0f, shadowCenter.z);
    const vec3 shadowUp = fabsf(environment.sunDirection.y) > 0.99f ? vec3(1.0f, 0.0f, 0.0f) : vec3(0.0f, 1.0f, 0.0f);
    const mat4 light = glm::ortho(-shadowRadius, shadowRadius, -shadowRadius, shadowRadius, 0.1f, 16.0f) *
                       glm::lookAt(shadowTarget + environment.sunDirection * 8.0f, shadowTarget, shadowUp);
    FrameData frameData = {
        .viewProj = viewProj,
        .viewProjInverse = glm::inverse(viewProj),
        .light = light,
        .camera = vec4(cameraPosition, hasNormalMap ? 1.0f : 0.0f),
        .sunDirection = vec4(environment.sunDirection, 2.0f * shadowRadius / float(kShadowSize)),
        .sunIrradiance = vec4(environment.sunIrradiance, 0.0f),
        .environment = vec4(0.0f,
                            float(environment.numMipLevels) - 3.0f,
                            kExposure * exp2f(exposure),
                            2.0f * tanf(glm::radians(22.5f)) / views[0].viewport.height),
        .texAlbedo = {texAlbedo.index(), texSatchelAlbedo.index()},
        .texNormal = {texNormal.index(), texSatchelNormal.index()},
        .texMaterial = {texMaterial.index(), texSatchelMaterial.index()},
        .texLayers = {texLayers.index(), texSatchelLayers.index()},
        .texEnvironment = texEnvironment.index(),
        .texShadow = texShadow.index(),
        .sampler0 = sampler.index(),
        .samplerShadow = samplerShadow.index(),
        .samplerEnvironment = samplerEnvironment.index(),
    };
    for (uint32_t i = 0; i != 9; i++) {
      frameData.sh[i] = vec4(environment.sh[i], 0.0f);
    }
    buffer.cmdUpdateBuffer(bufFrame, 0, sizeof(frameData), &frameData);
    struct PushConstants {
      uint64_t frame;
      uint64_t vertices;
      uint64_t joints;
      uint64_t padding;
      vec4 tint;
      vec4 origin;
      uint32_t isShadow;
      uint32_t padding1[3];
    };
    const auto getPushConstants = [&](size_t i, bool isShadow) -> PushConstants {
      return {
          .frame = ctx->gpuAddress(bufFrame),
          .vertices = ctx->gpuAddress(bufVertices),
          .joints = ctx->gpuAddress(bufJoints[i]),
          .tint = isOverlaid && i ? vec4(1.0f, 0.55f, 0.55f, 1.0f) : vec4(1.0f),
          .origin = vec4(origin, 0.0f),
          .isShadow = isShadow ? 1u : 0u,
      };
    };

    buffer.cmdBeginRendering(lvk::RenderPass{.depth = {.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store, .clearDepth = 1.0}},
                             lvk::Framebuffer{.depthStencil = {.texture = texShadow}});
    buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
    buffer.cmdBindRenderPipeline(pipelineShadow);
    buffer.cmdBindIndexBuffer(bufIndices, lvk::IndexFormat_UI32);
    for (size_t i = 0; i != animations.size(); i++) {
      buffer.cmdPushConstants(getPushConstants(i, true));
      buffer.cmdDrawIndexed(numIndices);
    }
    buffer.cmdEndRendering();

    const lvk::Framebuffer framebuffer = {
        .color = {{.texture = ctx->getCurrentSwapchainTexture()}},
        .depthStencil = {app.getDepthTexture()},
    };
    buffer.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_Clear, .storeOp = lvk::StoreOp_Store}},
                                             .depth = {.loadOp = lvk::LoadOp_Clear, .clearDepth = 1.0}},
                             framebuffer,
                             {.sampledImages = {lvk::TextureHandle(texShadow)}});
    buffer.cmdBindViewport(views[0].viewport);
    buffer.cmdBindScissorRect(views[0].scissorRect);
    buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = true});
    const PushConstants pcScene = getPushConstants(0, false);
    buffer.cmdBindRenderPipeline(pipelineGround);
    buffer.cmdPushConstants(&pcScene, offsetof(PushConstants, isShadow), 0);
    buffer.cmdDraw(6);
    buffer.cmdBindRenderPipeline(pipelineBody);
    buffer.cmdBindIndexBuffer(bufIndices, lvk::IndexFormat_UI32);
    for (size_t i = 0; i != animations.size(); i++) {
      buffer.cmdPushConstants(getPushConstants(i, false));
      buffer.cmdDrawIndexed(numIndices);
    }
    buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_LessEqual, .isDepthWriteEnabled = false});
    buffer.cmdBindRenderPipeline(pipelineSky);
    buffer.cmdPushConstants(&pcScene, offsetof(PushConstants, joints), 0);
    buffer.cmdDraw(3);
    if (!hairIndices.empty()) {
      buffer.cmdBindDepthState({.compareOp = lvk::CompareOp_Less, .isDepthWriteEnabled = false});
      buffer.cmdBindRenderPipeline(pipelineHair);
      buffer.cmdBindIndexBuffer(bufHairIndices, lvk::IndexFormat_UI32);
      for (size_t i = 0; i != animations.size(); i++) {
        PushConstants pcHair = getPushConstants(i, false);
        pcHair.vertices = ctx->gpuAddress(bufHairPoints);
        buffer.cmdPushConstants(&pcHair, offsetof(PushConstants, tint), 0);
        buffer.cmdDrawIndexed(uint32_t(hairIndices.size()));
      }
    }
    app.imgui_->beginFrame(framebuffer);
    if (hasUI) {
      ImGui::SetNextWindowPos({10, 10}, ImGuiCond_Once);
      ImGui::Begin("Motion", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
      if (ImGui::Button(isPlaying ? "Pause" : "Play", ImVec2(6.0f * ImGui::GetFrameHeight(), 0.0f))) {
        isPlaying = !isPlaying;
      }
      if (isLive) {
        ImGui::BeginDisabled(!hasCooperative);
        if (ImGui::RadioButton("Cooperative matrices", !wantsGraph)) {
          wantsGraph = false;
        }
        ImGui::EndDisabled();
        ImGui::BeginDisabled(!hasGraphSupport || build.hasFailed);
        if (ImGui::RadioButton("Data graph", wantsGraph)) {
          wantsGraph = true;
        }
        ImGui::EndDisabled();
        if (build.isRunning) {
          char label[64];
          snprintf(label,
                   sizeof(label),
                   "Creating data graph %u of %u",
                   std::min(build.numDone + 1, uint32_t(MotionEngine::kNumStages)),
                   uint32_t(MotionEngine::kNumStages));
          ImGui::ProgressBar(getGraphProgress(), ImVec2(-FLT_MIN, 0.0f), label);
        }
        ImGui::BeginDisabled(poseLibrary.entries.empty());
        if (ImGui::RadioButton("Scenario", !isPair)) {
          needsRestart = needsRestart || isPair;
          isPair = false;
        }
        ImGui::SameLine();
        bool isPicked = false;
        if (ImGui::RadioButton("Between two poses", isPair)) {
          isPicked = !isPair;
          isPair = true;
        }
        ImGui::EndDisabled();
        if (isPair) {
          const char* const titles[2] = {"Start pose", "End pose"};
          int* const picked[2] = {&poseStart, &poseEnd};
          for (int list = 0; list != 2; list++) {
            if (!ImGui::BeginCombo(titles[list], poseLibrary.entries[*picked[list]].name.c_str(), ImGuiComboFlags_HeightLargest)) {
              continue;
            }
            for (int i = 0; i != int(poseLibrary.entries.size()); i++) {
              if (ImGui::Selectable(poseLibrary.entries[i].name.c_str(), *picked[list] == i) && *picked[list] != i) {
                *picked[list] = i;
                isPicked = true;
              }
            }
            ImGui::EndCombo();
          }
          if (isPicked) {
            pairDistance = 0.75f * float(getPoseSpeed(poseLibrary.entries[poseStart]) + getPoseSpeed(poseLibrary.entries[poseEnd]));
            needsRestart = true;
          }
          if (ImGui::SliderFloat("Distance", &pairDistance, 0.0f, 6.0f, "%.2f m")) {
            needsRestart = true;
          }
        }
      } else {
        ImGui::SliderFloat("Time", &time, 0.0f, duration, "%.2f s");
      }
      ImGui::SliderFloat("Speed", &speed, 0.1f, 2.0f);
      if (isThirdPerson) {
        ImGui::SliderFloat("Camera distance", &thirdPerson.distance, 1.0f, 10.0f, "%.1f m");
      } else {
        ImGui::Checkbox("Follow", &isFollowing);
      }
      ImGui::End();
      if (isLive) {
        drawTimeline(live, framePosition);
      }
      app.drawFPS();
    }
    app.imgui_->endFrame(buffer);
    buffer.cmdEndRendering();
    ctx->submit(buffer, ctx->getCurrentSwapchainTexture());
  });

  build.isCancelled = true;
  if (build.thread.joinable()) {
    build.thread.join();
  }

  VULKAN_APP_EXIT();
}
