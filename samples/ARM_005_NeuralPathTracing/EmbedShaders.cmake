# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Embeds every file of `shader_dir` into `output` as a null-terminated char array (MSVC limits string literals to 64 KB)
function(npt_embed_shaders shader_dir output)
  file(GLOB shader_files RELATIVE "${shader_dir}" "${shader_dir}/*")
  list(SORT shader_files)
  set(arrays "")
  set(entries "")
  foreach(name ${shader_files})
    file(READ "${shader_dir}/${name}" hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," hex "${hex}")
    string(MAKE_C_IDENTIFIER "${name}" id)
    string(APPEND arrays "static const char kShader_${id}[] = {${hex}0x00};\n")
    string(APPEND entries "    {\"${name}\", kShader_${id}},\n")
    if(NOT CMAKE_SCRIPT_MODE_FILE)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_dir}/${name}")
    endif()
  endforeach()
  set(content "#pragma once\n\nstruct EmbeddedShader {\n  const char* name;\n  const char* source;\n};\n\n")
  string(APPEND content "${arrays}\nstatic const EmbeddedShader kEmbeddedShaders[] = {\n${entries}};\n")
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_dir}")
  endif()
  file(CONFIGURE OUTPUT "${output}" CONTENT "${content}" @ONLY)
endfunction()
