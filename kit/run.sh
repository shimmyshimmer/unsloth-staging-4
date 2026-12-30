#!/bin/bash
# run.sh LIBDIR ARMS : every setting of the kernel for huge pages x every state of the memory x arms. For a throwaway CI machine (a container that may change /sys and /proc/sys). SPDX-License-Identifier: AGPL-3.0-only
cd "$(dirname "$0")"; L=$1; ARMS=${2:-P S4 N P}; T=/sys/kernel/mm/transparent_hugepage
g++ -O2 -o st st.cpp -ldl && g++ -O2 -o frag frag.cpp || exit 1
uname -r; nproc; free -m | head -3; cat $T/enabled $T/defrag; cat /proc/sys/vm/swappiness /proc/sys/vm/compaction_proactiveness /proc/sys/vm/min_free_kbytes; swapoff -a; free -m | tail -1; ls -la /proc/buddyinfo; echo $(cat $T/enabled) > /dev/null
export LD_LIBRARY_PATH=$L; LIB=$L/libllama-common.so.1; [ -e $LIB ] || LIB=$L/libllama-common.so
fill() { rm -f /tmp/hole; [ -n "$F" ] && { kill $F; wait $F 2>/dev/null; F=; }; sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory
  case $1 in holes*|pinned*) ulimit -l unlimited; ./frag $2 $3 $4 > frag.log & F=$!; while ! grep -q READY frag.log; do sleep 0.2; done; cat frag.log;; esac
  case $1 in cache|*+cache) truncate -s 40G /tmp/hole; ./frag fill /tmp/hole ${FILL:-16};; esac; }
IFS=, read -ra THPS <<< "${THPLIST:-madvise madvise,always madvise,always always,always defer+madvise}"
for thp in "${THPS[@]}"; do set -- $thp; echo $1 > $T/enabled; echo $2 > $T/defrag; [[ "$(cat $T/enabled)" == *"[$1]"* && "$(cat $T/defrag)" == *"[$2]"* ]] || { echo "SETTING NOT TAKEN $thp"; continue; }
  IFS=, read -ra MEMS <<< "${MEMLIST:-free,cache,holes 10 10,holes+cache 10 10,pinned+cache 9 10 lock}"
  for mem in "${MEMS[@]}"; do for a in $ARMS; do
    fill $mem; b=$(awk '/Normal/{print $13+0, $14+0, $15+0}' /proc/buddyinfo | tr '\n' ' '); echo "== THP $thp | MEM $mem | ARM $a | free 2M+ blocks (order 8 9 10) $b | $(free -m | awk '/Mem/{print "free",$4,"cache",$6,"avail",$7}')"
    case $a in P) e=;; S4) e="LLAMA_STATE_POPULATE=4";; I) e="ST_PREP=1";; BI) e="ST_BIGFIRST=1 ST_PREP=1";; BP) e="ST_BIGFIRST=1";; BIS4) e="ST_BIGFIRST=1 ST_PREP=1 LLAMA_STATE_POPULATE=4";; BN) e="ST_BIGFIRST=1 ST_NOTHP=1 LLAMA_STATE_POPULATE=1";; IS4) e="ST_PREP=1 LLAMA_STATE_POPULATE=4";; N) e="ST_NOTHP=1 LLAMA_STATE_POPULATE=1";; O) e="LLAMA_STATE_HUGE_STALL=0";; esac
    timeout ${LIM:-240} env LLAMA_STATE_BUDDYINFO=/nonexistent/x $e ./st $LIB || echo "ST FAILED rc $?"
  done; done; done; echo RUN DONE
