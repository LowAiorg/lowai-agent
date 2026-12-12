# Generate a header with a content hash of the engine sources. Runs as a build
# step so the hash cannot go stale when a file changes without a reconfigure.
file(GLOB_RECURSE _files
  "${ROOT}/src/*.cpp" "${ROOT}/src/*.hpp" "${ROOT}/src/*.in"
  "${ROOT}/kernels/gen9/*.cl")
list(SORT _files)
set(_blob "")
foreach(_file IN LISTS _files)
  file(READ "${_file}" _text)
  string(APPEND _blob "${_text}")
endforeach()
file(READ "${ROOT}/CMakeLists.txt" _cmake_text)
string(APPEND _blob "${_cmake_text}")
string(SHA256 _hash "${_blob}")
file(WRITE "${OUT}" "#pragma once\n#define IH_SOURCE_HASH \"${_hash}\"\n#define IH_BUILD_TYPE \"${BUILD_TYPE}\"\n#define IH_ENGINE_VERSION \"${VERSION}\"\n")
