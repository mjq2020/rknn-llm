set -e

ARCH="${ARCH:-armhf}"
SDK_ROOT="${SDK_ROOT:-/home/dq/github/RV1126B_Linux_IPC_SDK}"

case "${ARCH}" in
  armhf)
    TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-${SDK_ROOT}/tools/linux/toolchain/arm-rockchip1240-linux-gnueabihf}"
    CC="${CC:-${TOOLCHAIN_DIR}/bin/arm-rockchip1240-linux-gnueabihf-gcc}"
    CXX="${CXX:-${TOOLCHAIN_DIR}/bin/arm-rockchip1240-linux-gnueabihf-g++}"
    CMAKE_SYSTEM_PROCESSOR="armhf"
    ;;
  aarch64)
    TOOLCHAIN_DIR="${TOOLCHAIN_DIR:-${SDK_ROOT}/tools/linux/toolchain/aarch64-rockchip1240-linux-gnu}"
    CC="${CC:-${TOOLCHAIN_DIR}/bin/aarch64-rockchip1240-linux-gnu-gcc}"
    CXX="${CXX:-${TOOLCHAIN_DIR}/bin/aarch64-rockchip1240-linux-gnu-g++}"
    CMAKE_SYSTEM_PROCESSOR="aarch64"
    ;;
  *)
    echo "Unsupported ARCH=${ARCH}. Use ARCH=armhf or ARCH=aarch64." >&2
    exit 1
    ;;
esac

echo "Building deploy demo for ARCH=${ARCH}"
echo "Using toolchain: ${TOOLCHAIN_DIR}"

rm -rf build
mkdir build
cd build

cmake .. \
  -DCMAKE_CXX_COMPILER="${CXX}" \
  -DCMAKE_C_COMPILER="${CC}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR="${CMAKE_SYSTEM_PROCESSOR}"

make -j8
make install
