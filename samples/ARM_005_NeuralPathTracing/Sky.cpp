/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Sky.h"

#include <utility>
#include <vector>

#include <minilog/minilog.h>

#include "SkyData.h"

namespace npt {

namespace {

constexpr uint64_t kSkyStateSize = (11 * 9 + 11 + 11 + 11 * 6) * 4 + 16 + 16 + 16;

struct SetupPush {
  uint64_t data = 0;
  uint64_t sky = 0;
  float turbidity = 0.0f;
  float albedo = 0.0f;
  float elevation = 0.0f;
  float azimuth = 0.0f;
};
static_assert(sizeof(SetupPush) == 32);

struct BakePush {
  uint64_t sky = 0;
  uint64_t cie = 0;
  uint32_t image = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t pad = 0;
};
static_assert(sizeof(BakePush) == 32);

// same as Rust `f32::to_radians()`
float toRadians(float degrees) {
  return degrees * (3.14159265358979323846f / 180.0f);
}

template<size_t Bands, size_t N>
void appendBands(std::vector<float>& data, const float (&bands)[Bands][N]) {
  for (size_t i = 0; i != Bands; i++) {
    data.insert(data.end(), bands[i], bands[i] + N);
  }
}

} // namespace

bool PhysicalSky::init(lvk::IContext* ctx, const ShaderLibrary& shaders) {
  std::vector<float> data;
  appendBands(data, kSkyParameters);
  appendBands(data, kSkyRadiance);
  appendBands(data, kSolarRadiance);
  appendBands(data, kLimbDarkening);
  data_ = createStorageBuffer(ctx, data.size() * sizeof(float), data.data(), "Buffer: Hosek-Wilkie sky model");
  const std::vector<uint8_t> zeros(kSkyStateSize, 0);
  state = createStorageBuffer(ctx, zeros.size(), zeros.data(), "Buffer: sky state");
  if (!data_.valid() || !state.valid()) {
    LLOGW("PhysicalSky: cannot create buffers\n");
    return false;
  }
  lvk::Holder<lvk::TextureHandle> texture = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_RGBA_F32,
      .dimensions = {kSkyWidth, kSkyHeight},
      .usage = lvk::TextureUsageBits_Storage | lvk::TextureUsageBits_Sampled,
      .debugName = "Texture: physical sky",
  });
  if (!texture.valid()) {
    LLOGW("PhysicalSky: cannot create the sky texture\n");
    return false;
  }
  if (!env.initFromTexture(ctx, shaders, std::move(texture), kSkyWidth, kSkyHeight)) {
    return false;
  }
  dataAddress_ = ctx->gpuAddress(data_);
  stateAddress = ctx->gpuAddress(state);
  setup_ = shaders.createCompute("sky_setup.comp", "restir: sky setup");
  bake_ = shaders.createCompute("sky_bake.comp", "restir: sky bake");
  if (!setup_.valid() || !bake_.valid()) {
    LLOGW("PhysicalSky: cannot create compute pipelines\n");
    return false;
  }
  applied_.reset();
  return true;
}

bool PhysicalSky::record(lvk::ICommandBuffer& cmd, const SkySettings& settings, uint64_t cie) {
  if (applied_ == settings) {
    return false;
  }
  cmd.cmdBindComputePipeline(setup_);
  cmd.cmdPushConstants(SetupPush{
      .data = dataAddress_,
      .sky = stateAddress,
      .turbidity = settings.turbidity,
      .albedo = settings.groundAlbedo,
      .elevation = toRadians(settings.elevationDegrees),
      .azimuth = toRadians(settings.azimuthDegrees),
  });
  cmd.cmdDispatch({1, 1, 1});
  barrierComputeToCompute(cmd);
  const lvk::TextureHandle texture = env.texture;
  cmd.cmdTransitionToGeneral({texture}, lvk::Stage_Comp);
  cmd.cmdBindComputePipeline(bake_);
  cmd.cmdPushConstants(BakePush{
      .sky = stateAddress,
      .cie = cie,
      .image = texture.index(),
      .width = kSkyWidth,
      .height = kSkyHeight,
  });
  cmd.cmdDispatch({divUp(kSkyWidth, 8), divUp(kSkyHeight, 8), 1});
  barrierComputeToCompute(cmd);
  cmd.cmdTransitionToShaderReadOnly({texture}, lvk::Stage_Comp);
  env.record(cmd);
  applied_ = settings;
  return true;
}

} // namespace npt
