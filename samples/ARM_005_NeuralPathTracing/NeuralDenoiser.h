/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <lvk/LVK.h>

#include <memory>
#include <string>

namespace npt {

class ShaderLibrary;

enum class NeuralBackend {
  CooperativeMatrix,
  DataGraph,
};

// a render-resolution denoiser: the Intel Open Image Denoise U-Net fine-tuned on this path tracer, loaded from a VGF model and
// run either as the model's data graph (VK_ARM_data_graph) or as fp16 VK_KHR_cooperative_matrix convolutions built from the
// same weights; it reads the film and the albedo and normal guides and writes the denoised radiance back into the film
class NeuralDenoiser final {
 public:
  NeuralDenoiser();
  ~NeuralDenoiser();
  NeuralDenoiser(const NeuralDenoiser&) = delete;
  NeuralDenoiser& operator=(const NeuralDenoiser&) = delete;

  // the model's input must be [1, H, W, 9] with W == `width` and H the height rounded up to a multiple of 16
  bool init(lvk::IContext* ctx, const ShaderLibrary& shaders, const char* vgfPath, uint32_t width, uint32_t height, NeuralBackend backend, bool profile = false);

  [[nodiscard]] NeuralBackend backend() const;

  // `film` holds `accumulated + 1` summed samples per pixel (16 bytes each); the guides are the RGBA16F render-resolution images
  void record(lvk::ICommandBuffer& cmd,
              lvk::BufferHandle film,
              uint32_t accumulated,
              lvk::TextureHandle diffuseAlbedo,
              lvk::TextureHandle specularAlbedo,
              lvk::TextureHandle normalRoughness);

  // the network input and output of the last recorded frame, NHWC fp16 with the padded channel counts; waits for the GPU
  bool dump(const char* path) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace npt
