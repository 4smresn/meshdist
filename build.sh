ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
LINUX_COMPAT_HEADER="${ROOT_DIR}/src/linux_compat.h"

cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build" \
      -DCMAKE_BUILD_TYPE=Release \
      "-DCMAKE_CXX_FLAGS=-D__forceinline=inline -include ${LINUX_COMPAT_HEADER}" \
      -DCMAKE_CXX_STANDARD_LIBRARIES='-lGLU'
cmake --build "${ROOT_DIR}/build" -j8
