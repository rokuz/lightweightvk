# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.27)

set(PROJECT_NAME "LVK Samples")

if(MSVC)
  add_definitions(-D_CONSOLE)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  add_compile_options(-Wno-deprecated-volatile)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_options(-Wno-init-list-lifetime)
endif()

if(WIN32)
  add_definitions("-DVK_USE_PLATFORM_WIN32_KHR=1")
  add_definitions("-DNOMINMAX")
endif()

if(ANDROID)
  if(DEFINED ENV{ANDROID_NDK})
    cmake_path(SET NDK_PATH $ENV{ANDROID_NDK})
  else()
    cmake_path(SET NDK_PATH $ENV{NDK_ROOT})
  endif()
endif()

add_library(LVKVulkanApp
  VulkanApp.cpp
  VulkanApp.h
  "${LVK_ROOT_DIR}/third-party/deps/src/3D-Graphics-Rendering-Cookbook/shared/UtilsCubemap.cpp"
)
lvk_set_cxxstd(LVKVulkanApp 20)
lvk_set_folder(LVKVulkanApp "LVK")
target_link_libraries(LVKVulkanApp PUBLIC LVKLibrary)
target_link_libraries(LVKVulkanApp PUBLIC LVKstb)
target_link_libraries(LVKVulkanApp PUBLIC LUtils)
target_link_libraries(LVKVulkanApp PUBLIC ktx)
target_compile_definitions(LVKVulkanApp PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE)
if(ANDROID)
  target_sources(LVKVulkanApp PRIVATE "${NDK_PATH}/sources/android/native_app_glue/android_native_app_glue.c")
  target_include_directories(LVKVulkanApp PUBLIC "${NDK_PATH}/sources/android/native_app_glue")
  target_link_libraries(LVKVulkanApp PUBLIC android log)
  target_link_options(LVKVulkanApp INTERFACE "LINKER:-u,ANativeActivity_onCreate")
endif()
if(LVK_WITH_ML_EMULATION_LAYER AND NOT ANDROID)
  target_compile_definitions(LVKVulkanApp PUBLIC "LVK_ML_EMULATION_LAYER_PATH=\"${LVK_ML_EMULATION_LAYER_PATH}\"")
  add_dependencies(LVKVulkanApp MLEmulationLayer)
endif()

macro(ADD_DEMO_TARGET app target_name defs)
  add_executable(${target_name} "${app}.cpp")
  lvk_set_cxxstd(${target_name} 20)
  lvk_set_folder(${target_name} ${PROJECT_NAME})
  target_link_libraries(${target_name} PRIVATE LVKLibrary)
  target_link_libraries(${target_name} PRIVATE meshoptimizer)
  target_link_libraries(${target_name} PRIVATE fast_obj_lib)
  target_link_libraries(${target_name} PRIVATE LVKVulkanApp)
  if(NOT "${defs}" STREQUAL "")
    target_compile_definitions(${target_name} PRIVATE ${defs})
  endif()
endmacro()

macro(ADD_DEMO app) # optional args: `demo_has_slang` `demo_has_openxr`
  if(NOT ANDROID)
    # default values for optional args
    set(demo_has_slang FALSE)
    set(demo_has_openxr FALSE)

    if(${ARGC} GREATER 1)
      set(demo_has_slang ${ARGV1})
    endif()
    if(${ARGC} GREATER 2)
      set(demo_has_openxr ${ARGV2})
    endif()

    # GLSL
    ADD_DEMO_TARGET(${app} ${app} "")

    # Slang
    if(LVK_WITH_SLANG AND demo_has_slang)
      ADD_DEMO_TARGET(${app} ${app}_Slang "LVK_DEMO_WITH_SLANG=1")
    endif()

    # OpenXR
    if(LVK_WITH_OPENXR AND demo_has_openxr)
      ADD_DEMO_TARGET(${app} ${app}_OpenXR "LVK_DEMO_WITH_OPENXR=1")
      lvk_set_folder(${app}_OpenXR "${PROJECT_NAME} OpenXR")
    endif()

    # Slang + OpenXR
    if(LVK_WITH_SLANG AND demo_has_slang AND LVK_WITH_OPENXR AND demo_has_openxr)
      ADD_DEMO_TARGET(${app} ${app}_Slang_OpenXR "LVK_DEMO_WITH_SLANG=1;LVK_DEMO_WITH_OPENXR=1")
      lvk_set_folder(${app}_Slang_OpenXR "${PROJECT_NAME} OpenXR")
    endif()
  endif()

  # Android
  if(LVK_WITH_SAMPLES_ANDROID)
    if((NOT DEFINED ENV{ANDROID_NDK}) AND (NOT DEFINED ENV{NDK_ROOT}))
      message(FATAL_ERROR "ANDROID_NDK (or NDK_ROOT) environment variable is not set")
    endif()

    # One CMakeLists file is used for generation Android Project and for building native library.
    # The native library is built only if ANDROID is defined, otherwise Android project is generated.
    if(NOT ANDROID)
      file(COPY "${LVK_ROOT_DIR}/android/build.gradle"
           DESTINATION "${CMAKE_BINARY_DIR}/android/${app}")
      file(COPY "${LVK_ROOT_DIR}/android/gradle.properties"
           DESTINATION "${CMAKE_BINARY_DIR}/android/${app}")
      file(COPY "${LVK_ROOT_DIR}/android/gradlew"
           DESTINATION "${CMAKE_BINARY_DIR}/android/${app}")
      file(COPY "${LVK_ROOT_DIR}/android/gradlew.bat"
           DESTINATION "${CMAKE_BINARY_DIR}/android/${app}")
      file(COPY "${LVK_ROOT_DIR}/android/gradle/wrapper/gradle-wrapper.jar"
           DESTINATION "${CMAKE_BINARY_DIR}/android/${app}/gradle/wrapper")
      file(COPY "${LVK_ROOT_DIR}/android/gradle/wrapper/gradle-wrapper.properties"
           DESTINATION "${CMAKE_BINARY_DIR}/android/${app}/gradle/wrapper")
      set(APP_NAME ${app})

      set(ABI_STRING "")
      foreach(str ${LVK_ANDROID_ABI})
        if(NOT ${ABI_STRING} STRLESS "")
          set(ABI_STRING "${ABI_STRING}, ")
        endif()
        set(ABI_STRING "${ABI_STRING}'${str}'")
      endforeach()
      set(ANDROID_ABI_FILTERS ${ABI_STRING})
      set(ANDROID_JNI_LIBS "")
      if(LVK_ANDROID_JNI_LIBS)
        set(ANDROID_JNI_LIBS "'${LVK_ANDROID_JNI_LIBS}'")
      endif()

      configure_file("${LVK_ROOT_DIR}/android/settings.gradle.in"
                     "${CMAKE_BINARY_DIR}/android/${app}/settings.gradle")
      configure_file("${LVK_ROOT_DIR}/android/app/build.gradle.in"
                     "${CMAKE_BINARY_DIR}/android/${app}/app/build.gradle")
      configure_file("${LVK_ROOT_DIR}/android/app/AndroidManifest.xml.in"
                     "${CMAKE_BINARY_DIR}/android/${app}/app/src/main/AndroidManifest.xml")
      configure_file("${LVK_ROOT_DIR}/android/app/MainActivity.java.in"
                     "${CMAKE_BINARY_DIR}/android/${app}/app/src/main/java/org/lvk/samples/MainActivity.java")

      set_property(GLOBAL APPEND PROPERTY LVK_ANDROID_PACKAGES "org.lvk.samples.lvk_${app}")

      if(LVK_WITH_ANDROID_VALIDATION)
        list(APPEND abdroid_abi arm64-v8a armeabi-v7a x86 x86_64)
        foreach(abi ${abdroid_abi})
          string(FIND ${ABI_STRING} "${abi}" abi_substr_index)
          if(abi_substr_index GREATER -1)
            file(COPY "${LVK_ROOT_DIR}/third-party/deps/src/android-validation-layers/${abi}/libVkLayer_khronos_validation.so"
                 DESTINATION "${CMAKE_BINARY_DIR}/android/${app}/app/src/main/jniLibs/${abi}")
          endif()
        endforeach()
      endif()
    endif()

    if(ANDROID)
      add_library(lvk_android_native_${app} SHARED "${app}.cpp")
      lvk_set_cxxstd(lvk_android_native_${app} 20)
      target_link_libraries(lvk_android_native_${app} PUBLIC
                            LVKVulkanApp LVKLibrary LVKVulkan LVKstb meshoptimizer fast_obj_lib)
    endif()
  endif()
endmacro()

macro(ADD_DEMO_SOURCES app srcs)
  if(ANDROID)
    target_sources(lvk_android_native_${app} PRIVATE ${srcs})
  else()
    foreach(suffix "" "_Slang" "_OpenXR" "_Slang_OpenXR")
      if(TARGET ${app}${suffix})
        target_sources(${app}${suffix} PRIVATE ${srcs})
      endif()
    endforeach()
  endif()
endmacro()

macro(ADD_DEMO_LINK_LIBRARIES app libs)
  if(ANDROID)
    target_link_libraries(lvk_android_native_${app} PRIVATE ${libs})
  else()
    target_link_libraries(${app} PRIVATE ${libs})
  endif()
endmacro()

ADD_DEMO("001_HelloTriangle" LVK_WITH_SLANG)
ADD_DEMO("002_RenderToCubeMap" LVK_WITH_SLANG)
ADD_DEMO("003_RenderToCubeMapSinglePass" LVK_WITH_SLANG)
ADD_DEMO("004_YUV" LVK_WITH_SLANG)
if(WIN32 OR UNIX AND NOT (APPLE))
  # Windows and Linux
  ADD_DEMO("005_MeshShaders" LVK_WITH_SLANG)
  ADD_DEMO("008_MeshShaderFireworks" LVK_WITH_SLANG LVK_WITH_OPENXR)
endif()
ADD_DEMO("006_SwapchainHDR" LVK_WITH_SLANG)
ADD_DEMO("007_DynamicRenderingLocalRead" LVK_WITH_SLANG)
ADD_DEMO("009_TriplanarMapping" LVK_WITH_SLANG)
ADD_DEMO("010_OmniShadows" LVK_WITH_SLANG)
ADD_DEMO("011_VariableRateShading" LVK_WITH_SLANG)
if((WIN32 OR UNIX AND NOT (APPLE)) OR LVK_WITH_SAMPLES_ANDROID)
  # Windows, Linux and Android
  ADD_DEMO("RTX_001_Hello" LVK_WITH_SLANG)
  ADD_DEMO("RTX_002_AO" LVK_WITH_SLANG)
  ADD_DEMO("RTX_003_Pipeline" LVK_WITH_SLANG)
  ADD_DEMO("RTX_004_Textures" LVK_WITH_SLANG)
endif()

if(LVK_WITH_TENSORS)
  ADD_DEMO("ARM_001_NeuralSuperSampling" FALSE)
  ADD_DEMO("ARM_002_NeuralOIT" FALSE)
  ADD_DEMO("ARM_003_NeuralGI" FALSE)
  ADD_DEMO("ARM_004_NeuralClouds" FALSE)
  ADD_DEMO("ARM_006_NeuralSkin" FALSE)
  ADD_DEMO("ARM_007_NeuralMotion" FALSE)
  ADD_DEMO("DEMO_003_DawnOfNeuralRendering" FALSE)
  file(GLOB DAWN_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/DawnOfNeuralRendering/*.h")
  list(APPEND DAWN_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/BistroScene.cpp"
       "${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/PbrtLoader.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/Dlss.cpp")
  ADD_DEMO_SOURCES("DEMO_003_DawnOfNeuralRendering" "${DAWN_SOURCES}")
  if(ANDROID)
    target_include_directories(lvk_android_native_DEMO_003_DawnOfNeuralRendering PRIVATE "${LVK_ROOT_DIR}/third-party/deps/src/miniaudio")
  elseif(TARGET DEMO_003_DawnOfNeuralRendering)
    target_include_directories(DEMO_003_DawnOfNeuralRendering PRIVATE "${LVK_ROOT_DIR}/third-party/deps/src/miniaudio")
  endif()
  set(DAWN_DLSS_DIR "${LVK_ROOT_DIR}/third-party/deps/src/dlss")
  if(NOT ANDROID
     AND TARGET DEMO_003_DawnOfNeuralRendering
     AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64"
     AND EXISTS "${DAWN_DLSS_DIR}/include/nvsdk_ngx_vk.h")
    target_include_directories(DEMO_003_DawnOfNeuralRendering SYSTEM PRIVATE "${DAWN_DLSS_DIR}/include")
    target_compile_definitions(DEMO_003_DawnOfNeuralRendering PRIVATE "LVK_NPT_WITH_DLSS=1")
    if(WIN32)
      set(DAWN_DLSS_LIB_DIR "${DAWN_DLSS_DIR}/lib/Windows_x86_64/x64")
      target_link_libraries(DEMO_003_DawnOfNeuralRendering
                            PRIVATE "$<IF:$<CONFIG:Debug>,${DAWN_DLSS_LIB_DIR}/nvsdk_ngx_d_dbg.lib,${DAWN_DLSS_LIB_DIR}/nvsdk_ngx_d.lib>")
      set(DAWN_DLSS_RUNTIME "${DAWN_DLSS_DIR}/lib/Windows_x86_64/rel/nvngx_dlss.dll" "${DAWN_DLSS_DIR}/lib/Windows_x86_64/rel/nvngx_dlssd.dll")
    else()
      target_link_libraries(DEMO_003_DawnOfNeuralRendering PRIVATE "${DAWN_DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a" ${CMAKE_DL_LIBS})
      set(DAWN_DLSS_RUNTIME "${DAWN_DLSS_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16"
                            "${DAWN_DLSS_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlssd.so.310.9.16")
    endif()
    add_custom_command(TARGET DEMO_003_DawnOfNeuralRendering POST_BUILD
                       COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DAWN_DLSS_RUNTIME} "$<TARGET_FILE_DIR:DEMO_003_DawnOfNeuralRendering>"
                       VERBATIM)
  endif()
endif()
if((WIN32 OR UNIX AND NOT (APPLE)) OR LVK_WITH_SAMPLES_ANDROID)
  # Windows, Linux and Android
  ADD_DEMO("ARM_005_NeuralPathTracing" FALSE)
  include("${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/EmbedShaders.cmake")
  set(NPT_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/ARM_005_NeuralPathTracing")
  npt_embed_shaders("${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/shaders" "${NPT_GENERATED_DIR}/NeuralPathTracingShaders.h")
  file(GLOB NPT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/*.cpp"
       "${CMAKE_CURRENT_SOURCE_DIR}/ARM_005_NeuralPathTracing/*.h")
  # the neural denoiser loads its VGF model with `lvk::VgfModel`, which only LVK_WITH_TENSORS builds
  if(NOT LVK_WITH_TENSORS)
    list(FILTER NPT_SOURCES EXCLUDE REGEX "NeuralDenoiser\\.(cpp|h)$")
  endif()
  ADD_DEMO_SOURCES("ARM_005_NeuralPathTracing" "${NPT_SOURCES}")
  if(LVK_WITH_TENSORS AND TARGET ARM_005_NeuralPathTracing)
    target_compile_definitions(ARM_005_NeuralPathTracing PRIVATE "LVK_NPT_WITH_NEURAL=1")
  elseif(LVK_WITH_TENSORS AND TARGET lvk_android_native_ARM_005_NeuralPathTracing)
    target_compile_definitions(lvk_android_native_ARM_005_NeuralPathTracing PRIVATE "LVK_NPT_WITH_NEURAL=1")
  endif()
  if(ANDROID)
    target_include_directories(lvk_android_native_ARM_005_NeuralPathTracing PRIVATE "${NPT_GENERATED_DIR}")
  elseif(TARGET ARM_005_NeuralPathTracing)
    target_include_directories(ARM_005_NeuralPathTracing PRIVATE "${NPT_GENERATED_DIR}")
  endif()
  # NVIDIA DLSS (NGX SDK) on Windows and Linux x86-64; other builds compile `Dlss.cpp` to stubs
  set(NPT_DLSS_DIR "${LVK_ROOT_DIR}/third-party/deps/src/dlss")
  if(NOT ANDROID AND TARGET ARM_005_NeuralPathTracing AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    if(EXISTS "${NPT_DLSS_DIR}/include/nvsdk_ngx_vk.h")
      target_include_directories(ARM_005_NeuralPathTracing SYSTEM PRIVATE "${NPT_DLSS_DIR}/include")
      target_compile_definitions(ARM_005_NeuralPathTracing PRIVATE "LVK_NPT_WITH_DLSS=1")
      if(WIN32)
        # `_d` libraries use the dynamic CRT (/MD and /MDd) like the rest of the build
        set(NPT_DLSS_LIB_DIR "${NPT_DLSS_DIR}/lib/Windows_x86_64/x64")
        target_link_libraries(ARM_005_NeuralPathTracing
                              PRIVATE "$<IF:$<CONFIG:Debug>,${NPT_DLSS_LIB_DIR}/nvsdk_ngx_d_dbg.lib,${NPT_DLSS_LIB_DIR}/nvsdk_ngx_d.lib>")
        set(NPT_DLSS_RUNTIME "${NPT_DLSS_DIR}/lib/Windows_x86_64/rel/nvngx_dlss.dll"
                             "${NPT_DLSS_DIR}/lib/Windows_x86_64/rel/nvngx_dlssd.dll")
      else()
        target_link_libraries(ARM_005_NeuralPathTracing PRIVATE "${NPT_DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a" ${CMAKE_DL_LIBS})
        set(NPT_DLSS_RUNTIME "${NPT_DLSS_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16"
                             "${NPT_DLSS_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlssd.so.310.9.16")
      endif()
      add_custom_command(TARGET ARM_005_NeuralPathTracing POST_BUILD
                         COMMAND ${CMAKE_COMMAND} -E copy_if_different ${NPT_DLSS_RUNTIME} "$<TARGET_FILE_DIR:ARM_005_NeuralPathTracing>"
                         VERBATIM)
    else()
      message(STATUS "ARM_005_NeuralPathTracing: the DLSS SDK is not in third-party/deps/src/dlss, building without DLSS")
    endif()
  endif()
endif()
ADD_DEMO("DEMO_001_SolarSystem" LVK_WITH_SLANG)
ADD_DEMO("Tiny_MeshLarge" LVK_WITH_SLANG)
ADD_DEMO_SOURCES("Tiny_MeshLarge" "${LVK_ROOT_DIR}/third-party/deps/src/imgui/imgui_demo.cpp")

if(LVK_WITH_SAMPLES_ANDROID AND LVK_ANDROID_OBB_CONTENT AND NOT ANDROID)
  get_property(LVK_ANDROID_PACKAGES GLOBAL PROPERTY LVK_ANDROID_PACKAGES)
  if(LVK_ANDROID_PACKAGES)
    add_custom_target(LVKAndroidContent
                      COMMAND ${Python3_EXECUTABLE} "${LVK_ROOT_DIR}/deploy_content_android.py" --obb ${LVK_ANDROID_PACKAGES}
                      WORKING_DIRECTORY "${LVK_ROOT_DIR}"
                      COMMENT "Installing the sample content as an OBB for every Android demo"
                      USES_TERMINAL)
    lvk_set_folder(LVKAndroidContent ${PROJECT_NAME})
  endif()
endif()
