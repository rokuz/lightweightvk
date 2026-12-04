#ifndef RESTIR_EXPOSURE_GLSL
#define RESTIR_EXPOSURE_GLSL

#include "wavefront.glsl"

const float kLensTransmission = 0.65 * 4.0 / kPi;
const float kSaturationExposure = 78.0;
const float kMeterCalibration = 12.5;
const float kMeterTarget = 0.65 * kMeterCalibration / kSaturationExposure;
const float kMinIso = 50.0;
const float kMaxIso = 102400.0;

float ratioForIso(float iso) {
  return pc.frame.f.shutter * iso / kSaturationExposure * kLensTransmission;
}

bool exposedMode() {
  return pc.frame.f.mode == kModePathTraced || pc.frame.f.mode == kModeEmission;
}

float exposureRatio() {
  float ratio = pc.frame.f.autoExposure != 0u ? pc.frame.f.cameraState.s.exposure : pc.frame.f.imagingRatio;
  return ratio * exp2(pc.frame.f.exposureCompensation);
}

#endif
