/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include <miniaudio.h>

namespace dawn {

class Music {
 public:
  ~Music() {
    if (hasDevice_) {
      ma_device_uninit(&device_);
    }
  }
  bool load(const std::vector<uint8_t>& file) {
    ma_decoder decoder;
    const ma_decoder_config config = ma_decoder_config_init(ma_format_f32, kChannels, 0);
    if (file.empty() || ma_decoder_init_memory(file.data(), file.size(), &config, &decoder) != MA_SUCCESS) {
      return false;
    }
    sampleRate_ = decoder.outputSampleRate;
    ma_uint64 numFrames = 0;
    if (ma_decoder_get_length_in_pcm_frames(&decoder, &numFrames) != MA_SUCCESS) {
      ma_decoder_uninit(&decoder);
      return false;
    }
    samples_.resize(size_t(numFrames) * kChannels);
    ma_uint64 numRead = 0;
    ma_decoder_read_pcm_frames(&decoder, samples_.data(), numFrames, &numRead);
    ma_decoder_uninit(&decoder);
    samples_.resize(size_t(numRead) * kChannels);
    ma_device_config deviceConfig = ma_device_config_init(ma_device_type_playback);
    deviceConfig.playback.format = ma_format_f32;
    deviceConfig.playback.channels = kChannels;
    deviceConfig.sampleRate = sampleRate_;
    deviceConfig.dataCallback = &Music::callback;
    deviceConfig.pUserData = this;
    if (ma_device_init(nullptr, &deviceConfig, &device_) != MA_SUCCESS) {
      return false;
    }
    hasDevice_ = true;
    return ma_device_start(&device_) == MA_SUCCESS;
  }
  void update(float time, bool isPlaying, float volume) {
    const int64_t wanted = int64_t(double(time) * double(sampleRate_));
    const int64_t drift = wanted - position_.load();
    const bool isOff = drift > int64_t(sampleRate_ * kMaxDrift) || drift < -int64_t(sampleRate_ * kMaxDrift);
    if (!isPlaying || isOff) {
      position_ = wanted;
    }
    isPlaying_ = isPlaying;
    volume_ = volume;
  }

 private:
  static void callback(ma_device* device, void* output, const void*, ma_uint32 numFrames) {
    Music* music = static_cast<Music*>(device->pUserData);
    float* out = static_cast<float*>(output);
    const int64_t total = int64_t(music->samples_.size() / kChannels);
    const float volume = music->volume_.load();
    if (!music->isPlaying_.load()) {
      std::fill(out, out + size_t(numFrames) * kChannels, 0.0f);
      return;
    }
    int64_t position = music->position_.load();
    for (ma_uint32 i = 0; i != numFrames; i++, position++) {
      const bool isInside = position >= 0 && position < total;
      for (uint32_t c = 0; c != kChannels; c++) {
        out[size_t(i) * kChannels + c] = isInside ? volume * music->samples_[size_t(position) * kChannels + c] : 0.0f;
      }
    }
    music->position_ = position;
  }

  static constexpr uint32_t kChannels = 2;
  static constexpr double kMaxDrift = 0.08;
  std::vector<float> samples_;
  uint32_t sampleRate_ = 48000;
  ma_device device_ = {};
  bool hasDevice_ = false;
  std::atomic<int64_t> position_ = 0;
  std::atomic<bool> isPlaying_ = false;
  std::atomic<float> volume_ = 1.0f;
};

} // namespace dawn
