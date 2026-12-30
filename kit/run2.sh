#!/bin/bash
# run2.sh LIBDIR ROUNDS : the state of the PCs with the slow saves: most of the RAM is the experts of a model (shared memory, pinned), the rest is the cached model file, swap is on. SPDX-License-Identifier: AGPL-3.0-only
# arms: P as published, begun while idle | S4 LLAMA_STATE_POPULATE=4 | D as P, the cached file is given back first (all of it) | L as P, the pinned memory is also mlocked
cd "$(dirname "$0")"; L=$1; T=/sys/kernel/mm/transparent_hugepage; g++ -O2 -o st st.cpp -ldl && g++ -O2 -o frag frag.cpp || exit 1
export LD_LIBRARY_PATH=$L; LIB=$L/libllama-common.so.1; [ -e $LIB ] || LIB=$L/libllama-common.so; echo madvise > $T/enabled; echo madvise > $T/defrag; uname -r; nproc; free -m
[ "$(swapon --show --noheadings | wc -l)" = 0 ] && { fallocate -l 6G /mnt/sw1277 2>/dev/null || fallocate -l 6G /sw1277; for s in /mnt/sw1277 /sw1277; do [ -f $s ] && chmod 600 $s && mkswap $s >/dev/null && swapon $s; done; }; swapon --show; cat /proc/sys/vm/swappiness /sys/kernel/mm/lru_gen/enabled; [ -n "$SWAPPINESS" ] && echo $SWAPPINESS > /proc/sys/vm/swappiness; echo "swappiness $(cat /proc/sys/vm/swappiness)"
F=/big1277; dd if=/dev/zero of=$F bs=1M count=${FILE_MB:-12000} status=none; sync; vm() { awk -v r="$1" '$1 ~ r {s+=$2} END {print s+0}' /proc/vmstat; }
for r in $(seq ${2:-3}); do for a in ${ARMS:-P S4 D L P}; do for size in ${SIZES:-8 6}; do
  [ -n "$K" ] && { kill $K; wait $K 2>/dev/null; }; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory; swapoff -a; for s in /mnt/sw1277 /sw1277; do [ -f $s ] && swapon $s; done; k=0; [ $a = L ] && k=1
  ./frag shm $size $k 1.5 > f.log 2>&1 & K=$!; for i in $(seq 200); do grep -q READY f.log && break; sleep 0.3; done; tail -1 f.log; cat $F > /dev/null; [ -n "$TWICE" ] && cat $F > /dev/null; e="ST_BIGFIRST=1 ST_PREP=1"; [ $a = S4 ] && e="$e LLAMA_STATE_POPULATE=4"
  [ $a = D ] && { t=$(date +%s%N); dd if=$F of=/dev/null iflag=nocache count=0 status=none; echo "drop ms $(( ($(date +%s%N) - t) / 1000000 ))"; }
  echo "== R $r PIN $size ARM $a | $(free -m | awk '/Mem/{print "free",$4,"shared",$5,"cache",$6,"avail",$7}')"; s0=$(vm '^pgscan_direct$') t0=$(vm '^pgsteal_direct$') w0=$(vm '^pswpout$') l0=$(vm '^allocstall')
  timeout 200 env LLAMA_STATE_BUDDYINFO=/nonexistent/x $e ./st $LIB || echo "ST FAILED rc $?"
  echo "DELTA scan $(( $(vm '^pgscan_direct$') - s0 )) freed $(( $(vm '^pgsteal_direct$') - t0 )) swapout $(( $(vm '^pswpout$') - w0 )) allocstall $(( $(vm '^allocstall') - l0 ))"
done; done; done; echo RUN DONE
