# License notice for ARM_005_NeuralPathTracing

Parts of this directory are derived from pbrt-v4 (https://github.com/mmp/pbrt-v4), Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob and Greg Humphreys, Apache License 2.0:

- `SpectraData.h` holds the CIE 1931 color matching functions and the CIE D65 illuminant sampled at 5 nm, as tabulated in `src/pbrt/cmd/rgb2spec_opt.cpp`.
- `shaders/rgb2spec_tables.comp` and `shaders/rgb2spec_opt.comp` port the RGB to spectrum optimization of `rgb2spec_opt.cpp` (Jakob and Hanika 2019) to compute shaders. The Gauss-Newton step uses an analytic Jacobian in single precision instead of the finite differences in double precision of the original.
- `shaders/common.glsl` ports the lookup of `RGBToSpectrumTable` from `src/pbrt/util/color.cpp`.
- `shaders/env*.comp` and `shaders/env.glsl` build the compensated environment sampling distribution of `ImageInfiniteLight` (`src/pbrt/lights.cpp`) for an equirectangular map, as a hierarchical pyramid sampled from the top level down.
- `shaders/spectrum.glsl` ports `SampledWavelengths::SampleVisible`, `RGBAlbedoSpectrum`, `RGBIlluminantSpectrum` and the conversion of sampled spectra to XYZ (`src/pbrt/util/spectrum.h`, `src/pbrt/util/spectrum.cpp`).
- `shaders/sampler.glsl` ports `ZSobolSampler` (`src/pbrt/samplers.h`) with `FastOwenScrambler`, `MixBits` and `EncodeMorton2` (`src/pbrt/util/lowdiscrepancy.h`, `src/pbrt/util/hash.h`, `src/pbrt/util/math.h`). The two Sobol generator matrices it needs are computed in the shader, and the dimension hash differs from pbrt's MurmurHash.
- `shaders/bsdf.glsl` ports `TrowbridgeReitzDistribution` with visible normal sampling, `FrComplex`, `FrDielectric`, `ThinDielectricBxDF`, the conductor absorption derived from a reflectance, and `PowerHeuristic` (`src/pbrt/util/scattering.h`, `src/pbrt/bxdfs.h`, `src/pbrt/materials.h`, `src/pbrt/util/sampling.h`).
- `shaders/camera.glsl`, `shaders/lens_setup.comp`, `shaders/exit_pupil.comp` and `shaders/camera.comp` port `RealisticCamera` (`src/pbrt/cameras.h`, `src/pbrt/cameras.cpp`): tracing rays through the lens elements from the film and from the scene, the thick lens approximation and focusing, the exit pupil bounds and their sampling, and the ray weight. The aperture stop follows an f-number through the paraxial entrance pupil instead of pbrt's aperture diameter, and the setup runs in compute shaders.
- `shaders/sensor_setup.comp` ports `PixelSensor` (`src/pbrt/film.h`, `src/pbrt/film.cpp`): the projection of the 24 swatch reflectances under the white balance illuminant, the least squares fit of the XYZ from sensor RGB matrix, the Bradford white balance of the CIE 1931 sensor, and `Spectra::D` for daylight and blackbody illuminants (`src/pbrt/util/spectrum.cpp`, `src/pbrt/util/colorspace.cpp`).
- `CameraData.h` holds data tables of pbrt-v4: the measured camera sensor responses and the CIE daylight basis functions S0, S1 and S2 of `src/pbrt/util/spectrum.cpp`, and the ColorChecker swatch reflectances of `src/pbrt/film.cpp`, which pbrt takes from Danny Pascale's measurements (BabelColor ColorChecker data, Copyright (c) 2004-2012 Danny Pascale, www.babelcolor.com, used by permission in pbrt-v4). Its lens prescriptions come from the `lenses` directory of pbrt-v4-scenes (https://github.com/mmp/pbrt-v4-scenes): a double Gauss lens (US patent 2,673,491, Tronnier), a wide angle lens (Nakamura), a telephoto lens (Sigler) and a fisheye lens (Muller), as published in Smith, Modern Lens Design, and scaled by pbrt to the focal lengths in their names.
- The film exposure does not use pbrt's imaging ratio of exposure time times ISO over 100: it follows the saturation based speed of ISO 12232 (saturation at 78/ISO lux seconds with a lens factor q = 0.65), and `shaders/meter.comp` meters 64 by 64 zones of the sensor values, clipped at saturation like the through the lens meter of a mirrorless camera, either as a log average (matrix) or as a center weighted average, with the reflected light calibration constant K = 12.5 of ISO 2720. In aperture priority it picks the shutter time between 1/8000 s and 1/30 s at ISO 100 and raises the ISO only beyond the slowest shutter.
- `LightTree.cpp`, `shaders/lighttree.glsl` and `shaders/light_*.comp` build and sample a light BVH after `BVHLightSampler` (`src/pbrt/lightsamplers.h`, `src/pbrt/lightsamplers.cpp`, `src/pbrt/lights.h`): `LightBounds` with their `Importance` at a point and normal, the union of `DirectionCone`s, sampling by importance from the root and the PMF of a light along its path from the root. The tree is built on the GPU over Morton sorted emissive triangles as a complete binary tree, instead of pbrt's surface area heuristic on the CPU.
- `shaders/env_illuminance.comp` computes the illuminance of the environment map, which `ImageInfiniteLight` uses for its `illuminance` parameter, so the sky is set in lux.
- `shaders/pathtracer.glsl` and `shaders/shade.comp` follow the integrator of `PathIntegrator` and the wavefront `RayQueue`/`ShadowRayQueue` split (`src/pbrt/cpu/integrators.cpp`, `src/pbrt/wavefront/`): light sampling with multiple importance sampling, Russian roulette, `SampleUniformTriangle`, and the ray origin offset of `OffsetRayOrigin` and `SpawnRayTo` with floating point error bounds (`src/pbrt/interaction.h`, `src/pbrt/ray.h`).
- `PbrtSky.cpp` ports the equal-area octahedral mapping of `EqualAreaSquareToSphere` and `EqualAreaSphereToSquare` (Clarberg 2008, `src/pbrt/util/math.cpp`) to read the sky map of the pbrt-v4 Bistro scenes.

`shaders/omm_bake.comp` ports the opacity micromap rasterization of meshoptimizer (`src/opacitymap.cpp`, https://github.com/zeux/meshoptimizer), Copyright (c) 2016-2026 Arseny Kapoulkine, MIT License: the recursive subdivision order of the micro triangles, the fixed point bilinear alpha lookup and the state estimate from corner, center and edge samples. The shader bakes one triangle per workgroup at a fixed subdivision level on the GPU.

`SkyData.h`, `shaders/sky.glsl`, `shaders/sky_setup.comp` and `shaders/sky_bake.comp` port the spectral sky dome and solar radiance models of Hosek and Wilkie ("An Analytic Model for Full Spectral Sky-Dome Radiance", SIGGRAPH 2012, and "Adding a Solar Radiance Function to the Hosek Skylight Model", IEEE CG&A 2013) from their reference implementation version 1.4a (`ArHosekSkyModel.c` and `ArHosekSkyModelData_Spectral.h`, as shipped in `src/ext/skymodel` of pbrt-v4), Copyright (c) 2012 - 2013, Lukas Hosek and Alexander Wilkie, 3-clause BSD License: the spectral datasets, the cooking of the configuration and radiance for a turbidity, ground albedo and solar elevation, the sky radiance function and the solar radiance with limb darkening. The shaders evaluate them in single precision, extend the bands beyond 720 nm with the last band, bake the sky dome to an RGB environment map on the GPU and sample the solar disk as a separate light.

The source files carry the LightweightVK license header; this file is the notice for the parts listed above.

## Apache License 2.0

```

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## MIT License (meshoptimizer)

```
Copyright (c) 2016-2026 Arseny Kapoulkine

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```

## 3-clause BSD License (Hosek-Wilkie sky model)

```
Copyright (c) 2012 - 2013, Lukas Hosek and Alexander Wilkie
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * None of the names of the contributors may be used to endorse or promote
      products derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
