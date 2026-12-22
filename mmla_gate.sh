set -uo pipefail
H=$PWD/h; mkdir -p art; exec > >(tee art/gate.log) 2>&1
lscpu | grep -iE 'model name|^cpu\(s\)|L1d|L2|L3|flags' | cut -c1-400; free -g | head -2; g++-14 --version | head -1; clang++ --version | head -1
git clone -q --filter=blob:none https://github.com/unslothai/stable-diffusion.cpp fork; cd fork; git checkout -q 4fe4c76603cf3a4a80e1cc5975c0a5bc390152e1
git submodule update -q --init --depth 1 ggml
cp -r ggml ../g_base; rm -rf ../g_base/.git; git apply "$H/mmla_item.patch"; cd ..
(cd g_base && git init -q . && for p in ../fork/scripts/unsloth/ggml-patches/*.patch; do case "$p" in *0089*) ;; *) git apply "$p" || echo "PATCH FAIL $p";; esac; done)
cp -r g_base g_head; (cd g_head && git apply ../fork/scripts/unsloth/ggml-patches/0089*.patch || echo "PATCH FAIL 0089")
cp -r g_head g_dev; cp "$H/mmla_dev.cpp" g_dev/src/ggml-cpu/bf16-mmla.cpp
b() { # name src cc cxx
  cmake -S $2 -B b_$1 -DCMAKE_C_COMPILER=$3 -DCMAKE_CXX_COMPILER=$4 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON \
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16+i8mm -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF > art/cfg_$1.log 2>&1 && cmake --build b_$1 -j4 > art/build_$1.log 2>&1 || { echo "BUILD FAIL $1"; grep -A8 -m5 'error' art/build_$1.log; return; }
  grep -A6 'bf16-mmla.*warning' art/build_$1.log | head -30
  $4 -std=c++17 -O2 -I$2/include fork/scripts/unsloth/test-bf16-mmla.cpp -Wl,--start-group $(find b_$1 -name 'libggml*.a') -Wl,--end-group -lpthread -ldl -o t_$1 && echo "built $1"; }
b base g_base gcc-14 g++-14; b head g_head gcc-14 g++-14; b dev g_dev gcc-14 g++-14; b hclang g_head clang clang++
echo "== master without 0089 (must fail)"; ./t_base; echo "rc=$?"
for v in head hclang; do for m in 0 1 2; do echo "== $v mode $m"; GGML_CPU_ARM_BF16_MMLA=$m ./t_$v; echo "rc=$?"; done; done
for m in 3 4; do echo "== dev mode $m"; GGML_CPU_ARM_BF16_MMLA=$m ./t_dev; echo "rc=$?"; done
echo "== base"; GGML_CPU_ARM_BF16_MMLA=0 ./t_base --time 4
for v in head hclang; do for th in 4 3; do echo "== time $v $th"; for m in 0 2 1 1 2 0; do GGML_CPU_ARM_BF16_MMLA=$m ./t_$v --time $th; done; done; done
echo "== time dev"; for m in 0 3 4 2 2 4 3 0; do GGML_CPU_ARM_BF16_MMLA=$m ./t_dev --time 4; done
echo "== sweep"; for m in 1 2 3; do for kc in 256 512 1024; do for nc in 192 512; do echo "KC $kc NC $nc: $(MM_KC=$kc MM_NC=$nc GGML_CPU_ARM_BF16_MMLA=$m ./t_dev --time 4 | sed -n '1,2p' | tr '\n' '|')"; done; done; done
echo "== time dev again"; for m in 0 3 4 2 1 1 2 4 3 0; do GGML_CPU_ARM_BF16_MMLA=$m ./t_dev --time 4 | head -2; done
echo "== bits: this CPU with mode 0, and an emulated CPU without BF16"
F="-DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF"
l() { g++-14 -std=c++17 -O2 -Ig_$1/include $2 -Wl,--start-group $(find $3 -name 'libggml*.a') -Wl,--end-group -lpthread -ldl -o $4; }
for v in base head; do
 cmake -S g_$v -B b0_$v $F -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 > /dev/null && cmake --build b0_$v -j4 > art/build_b0_$v.log 2>&1 || echo "BUILD FAIL b0_$v"
 l $v $H/mmla_bits.cpp b_$v bits_$v; l $v $H/mmla_bits.cpp b0_$v bits0_$v
 echo "$v, this CPU, mode 0"; GGML_CPU_ARM_BF16_MMLA=0 ./bits_$v; echo "$v, cortex-a76 (no BF16), no variable"; qemu-aarch64 -cpu cortex-a76 ./bits0_$v; done
echo "head, this CPU, default mode"; ./bits_head
echo "== test on cortex-a76"; l head fork/scripts/unsloth/test-bf16-mmla.cpp b0_head t0_head; qemu-aarch64 -cpu cortex-a76 ./t0_head; echo rc=$?
echo "=== DONE"
