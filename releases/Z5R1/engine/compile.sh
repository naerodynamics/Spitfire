set -eu
test "$(x86_64-linux-gnu-gcc-15 -dumpfullversion)" = 15.2.0
test "$(x86_64-linux-gnu-g++-15 -dumpfullversion)" = 15.2.0
export CC=x86_64-linux-gnu-gcc-15 CXX=x86_64-linux-gnu-g++-15
cmake -G 'Unix Makefiles' -S . -B build -DCMAKE_BUILD_TYPE=Release \
 -DGGML_NATIVE=ON -DGGML_HIP=OFF -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
 -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_RPC=OFF \
 -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMIT=6790357d4-zr527-mtp1 -DLLAMA_BUILD_NUMBER=13235
flags=build/ggml/src/CMakeFiles/ggml-cpu.dir/flags.make
for lang in C CXX; do
 grep "^${lang}_FLAGS =" "$flags" | grep -F -- '-march=znver5 -mtune=znver5' | grep -F -- '-fopenmp'
done
cmake --build build --target ggml-cpu --parallel "$JOBS"
mkdir -p /out/z5
cp -a build/bin/libggml-cpu.so* /out/z5/
cp "$flags" /out/z5/
sha256sum /out/z5/libggml-cpu.so
