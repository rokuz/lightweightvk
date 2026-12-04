/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "Lights.h"

#include <algorithm>

#include <minilog/minilog.h>

namespace npt {

namespace {

constexpr uint32_t kScanBlock = 1024;

struct ScanPush {
  uint64_t data = 0;
  uint64_t other = 0;
  uint32_t count = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(ScanPush) == 24);

struct EmissivePush {
  uint64_t vertices = 0;
  uint64_t indices = 0;
  uint64_t materials = 0;
  uint64_t params = 0;
  uint64_t power = 0;
  uint64_t stats = 0;
  uint32_t numTriangles = 0;
  float sceneScale = 0.0f;
  uint32_t linearSampler = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(EmissivePush) == 64);

struct EnvPush {
  uint64_t pyramid = 0;
  uint32_t base[2] = {};
  uint32_t value = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(EnvPush) == 24);

struct EnvCompensatePush {
  uint64_t full = 0;
  uint64_t compensated = 0;
  uint32_t base[2] = {};
};

static_assert(sizeof(EnvCompensatePush) == 24);

struct EnvIlluminancePush {
  uint64_t info = 0;
  uint32_t texture = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t pad = 0;
};

static_assert(sizeof(EnvIlluminancePush) == 24);

bool allValid(std::initializer_list<bool> valid) {
  return std::all_of(valid.begin(), valid.end(), [](bool v) { return v; });
}

} // namespace

bool PrefixSum::init(lvk::IContext* ctx, const ShaderLibrary& shaders, uint32_t maxCount) {
  block_ = shaders.createCompute("scan_block.comp", "restir: scan block");
  add_ = shaders.createCompute("scan_add.comp", "restir: scan add");
  if (!block_.valid() || !add_.valid()) {
    return false;
  }
  levels_.clear();
  uint32_t count = std::max(maxCount, 1u);
  while (true) {
    const uint32_t blocks = divUp(count, kScanBlock);
    lvk::Holder<lvk::BufferHandle> sums = createStorageBuffer(ctx, size_t(std::max(blocks, 1u)) * 4, nullptr, "Buffer: scan block sums");
    if (!sums.valid()) {
      LLOGW("Cannot create the scan block sums\n");
      return false;
    }
    const uint64_t address = ctx->gpuAddress(sums);
    levels_.push_back(Level{.address = address, .sums = std::move(sums)});
    if (blocks <= 1) {
      break;
    }
    count = blocks;
  }
  return true;
}

void PrefixSum::record(lvk::ICommandBuffer& cmd, uint64_t data, uint32_t count) const {
  std::vector<std::pair<uint64_t, uint32_t>> chain = {{data, count}};
  for (size_t level = 0; level != levels_.size(); level++) {
    if (level >= chain.size()) {
      break;
    }
    const uint32_t n = chain[level].second;
    if (n <= kScanBlock) {
      break;
    }
    chain.emplace_back(levels_[level].address, divUp(n, kScanBlock));
  }
  if (chain.size() > levels_.size()) {
    LLOGW("PrefixSum: %u elements exceed the capacity of the scan\n", count);
    return;
  }
  cmd.cmdBindComputePipeline(block_);
  for (size_t level = 0; level != chain.size(); level++) {
    const ScanPush push = {
        .data = chain[level].first,
        .other = levels_[level].address,
        .count = chain[level].second,
    };
    cmd.cmdPushConstants(push);
    cmd.cmdDispatch({divUp(chain[level].second, kScanBlock), 1, 1});
    barrierComputeToCompute(cmd);
  }
  cmd.cmdBindComputePipeline(add_);
  for (size_t level = chain.size() - 1; level-- > 0;) {
    const ScanPush push = {
        .data = chain[level].first,
        .other = levels_[level].address,
        .count = chain[level].second,
    };
    cmd.cmdPushConstants(push);
    cmd.cmdDispatch({divUp(chain[level].second, 256), 1, 1});
    barrierComputeToCompute(cmd);
  }
}

bool EmissiveLights::init(lvk::IContext* ctx, const ShaderLibrary& shaders, uint32_t numTriangles) {
  cdf = createStorageBuffer(ctx, size_t(std::max(numTriangles, 1u)) * 4, nullptr, "Buffer: emissive power CDF");
  const LightStats initialStats = {};
  stats = createStorageBuffer(ctx, sizeof(LightStats), &initialStats, "Buffer: light stats");
  if (!cdf.valid() || !stats.valid()) {
    LLOGW("Cannot create the emissive light buffers\n");
    return false;
  }
  cdfAddress = ctx->gpuAddress(cdf);
  statsAddress = ctx->gpuAddress(stats);
  if (!scan_.init(ctx, shaders, numTriangles)) {
    return false;
  }
  emissive_ = shaders.createCompute("emissive.comp", "restir: emissive triangles");
  total_ = shaders.createCompute("cdf_total.comp", "restir: CDF total");
  normalize_ = shaders.createCompute("cdf_normalize.comp", "restir: CDF normalize");
  return allValid({emissive_.valid(), total_.valid(), normalize_.valid()});
}

void EmissiveLights::record(lvk::ICommandBuffer& cmd, const SceneGeometry& geometry, uint32_t linearSampler) const {
  cmd.cmdFillBuffer(stats, 0, kWholeSize, 0);
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(emissive_);
  const EmissivePush emissivePush = {
      .vertices = geometry.vertices,
      .indices = geometry.indices,
      .materials = geometry.materials,
      .params = geometry.params,
      .power = cdfAddress,
      .stats = statsAddress,
      .numTriangles = geometry.numTriangles,
      .sceneScale = geometry.sceneScale,
      .linearSampler = linearSampler,
  };
  cmd.cmdPushConstants(emissivePush);
  cmd.cmdDispatch({divUp(geometry.numTriangles, 256), 1, 1});
  barrierComputeToCompute(cmd);
  scan_.record(cmd, cdfAddress, geometry.numTriangles);
  const ScanPush push = {
      .data = cdfAddress,
      .other = statsAddress,
      .count = geometry.numTriangles,
  };
  cmd.cmdBindComputePipeline(total_);
  cmd.cmdPushConstants(push);
  cmd.cmdDispatch({1, 1, 1});
  barrierComputeToCompute(cmd);
  cmd.cmdBindComputePipeline(normalize_);
  cmd.cmdPushConstants(push);
  cmd.cmdDispatch({divUp(geometry.numTriangles, 256), 1, 1});
  barrierComputeToCompute(cmd);
}

bool EnvironmentMap::init(lvk::IContext* ctx,
                          const ShaderLibrary& shaders,
                          uint32_t width,
                          uint32_t height,
                          const std::vector<glm::vec3>& rgb) {
  std::vector<glm::vec4> rgba;
  rgba.reserve(rgb.size());
  for (const glm::vec3& c : rgb) {
    rgba.emplace_back(c, 1.0f);
  }
  lvk::Holder<lvk::TextureHandle> tex = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = lvk::Format_RGBA_F32,
      .dimensions = {width, height},
      .usage = lvk::TextureUsageBits_Sampled,
      .data = rgba.data(),
      .debugName = "Texture: environment",
  });
  if (!tex.valid()) {
    LLOGW("Cannot create the environment texture\n");
    return false;
  }
  return initFromTexture(ctx, shaders, std::move(tex), width, height);
}

bool EnvironmentMap::initFromTexture(lvk::IContext* ctx,
                                     const ShaderLibrary& shaders,
                                     lvk::Holder<lvk::TextureHandle>&& tex,
                                     uint32_t width,
                                     uint32_t height) {
  base[0] = std::max(width / 2, 1u);
  base[1] = std::max(height / 2, 1u);
  uint64_t texels = 0;
  uint32_t levels = 0;
  uint32_t w = base[0];
  uint32_t h = base[1];
  while (true) {
    texels += uint64_t(w) * h;
    levels++;
    if (w == 1 && h == 1) {
      break;
    }
    w = std::max(w / 2, 1u);
    h = std::max(h / 2, 1u);
  }
  full = createStorageBuffer(ctx, texels * 8, nullptr, "Buffer: environment importance");
  info = createStorageBuffer(ctx, 16, nullptr, "Buffer: environment illuminance");
  compensated = createStorageBuffer(ctx, texels * 8, nullptr, "Buffer: environment compensated importance");
  if (!full.valid() || !info.valid() || !compensated.valid()) {
    LLOGW("Cannot create the environment importance buffers\n");
    return false;
  }
  fullAddress = ctx->gpuAddress(full);
  compensatedAddress = ctx->gpuAddress(compensated);
  build_ = shaders.createCompute("env_build.comp", "restir: environment importance");
  reduce_ = shaders.createCompute("env_reduce.comp", "restir: environment reduce");
  compensate_ = shaders.createCompute("env_compensate.comp", "restir: environment compensate");
  illuminance_ = shaders.createCompute("env_illuminance.comp", "restir: environment illuminance");
  infoAddress = ctx->gpuAddress(info);
  size_[0] = width;
  size_[1] = height;
  texture = std::move(tex);
  levels_ = levels;
  return allValid({build_.valid(), reduce_.valid(), compensate_.valid(), illuminance_.valid()});
}

void EnvironmentMap::record(lvk::ICommandBuffer& cmd) const {
  const uint32_t bw = base[0];
  const uint32_t bh = base[1];
  cmd.cmdBindComputePipeline(build_);
  const EnvPush buildPush = {
      .pyramid = fullAddress,
      .base = {bw, bh},
      .value = texture.index(),
  };
  cmd.cmdPushConstants(buildPush);
  cmd.cmdDispatch({divUp(bw, 16), divUp(bh, 16), 1});
  barrierComputeToCompute(cmd);
  reduceAll(cmd, fullAddress);
  cmd.cmdBindComputePipeline(compensate_);
  const EnvCompensatePush compensatePush = {
      .full = fullAddress,
      .compensated = compensatedAddress,
      .base = {bw, bh},
  };
  cmd.cmdPushConstants(compensatePush);
  cmd.cmdDispatch({divUp(bw, 16), divUp(bh, 16), 1});
  barrierComputeToCompute(cmd);
  reduceAll(cmd, compensatedAddress);
  cmd.cmdBindComputePipeline(illuminance_);
  const EnvIlluminancePush illuminancePush = {
      .info = infoAddress,
      .texture = texture.index(),
      .width = size_[0],
      .height = size_[1],
  };
  cmd.cmdPushConstants(illuminancePush);
  cmd.cmdDispatch({1, 1, 1});
  barrierComputeToAll(cmd);
}

void EnvironmentMap::reduceAll(lvk::ICommandBuffer& cmd, uint64_t pyramid) const {
  const uint32_t bw = base[0];
  const uint32_t bh = base[1];
  cmd.cmdBindComputePipeline(reduce_);
  for (uint32_t level = 1; level < levels_; level++) {
    const EnvPush push = {
        .pyramid = pyramid,
        .base = {bw, bh},
        .value = level,
    };
    cmd.cmdPushConstants(push);
    const uint32_t lw = std::max(bw >> level, 1u);
    const uint32_t lh = std::max(bh >> level, 1u);
    cmd.cmdDispatch({divUp(lw, 16), divUp(lh, 16), 1});
    barrierComputeToCompute(cmd);
  }
}

} // namespace npt
