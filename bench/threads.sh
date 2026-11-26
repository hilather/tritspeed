#!/usr/bin/env bash
# Print "T_PERF T_ALL" for this host (spec §6: all performance cores, and all cores). Thread counts are never hardcoded.
#  T_ALL  = online logical CPUs.
#  T_PERF = physical performance cores, one thread each:
#    - Intel hybrid: /sys/devices/cpu_core/cpus (P-cores), counted by unique core id;
#    - non-x86 big.LITTLE (e.g. GB10 X925+A725): cores with the highest cpu_capacity, else highest cpuinfo_max_freq;
#    - otherwise (homogeneous): unique physical cores (SMT siblings counted once).
# Override with TS_T_PERF / TS_T_ALL. Prints the method used on stderr.
set -euo pipefail
all=$(nproc --all 2>/dev/null || nproc)
cores_of() { # cpu list -> unique (package,core) count
  local n=0; declare -A seen=()
  for c in "$@"; do
    local d=/sys/devices/system/cpu/cpu$c/topology
    local k="$(cat $d/physical_package_id 2>/dev/null || echo 0):$(cat $d/core_id 2>/dev/null || echo $c)"
    [ -n "${seen[$k]:-}" ] || { seen[$k]=1; n=$((n+1)); }
  done; echo $n; }
expand() { local out=() r; IFS=, read -ra parts <<< "$1"; for r in "${parts[@]}"; do
  if [[ $r == *-* ]]; then out+=($(seq ${r%-*} ${r#*-})); else out+=($r); fi; done; echo "${out[@]}"; }
online=$(expand "$(cat /sys/devices/system/cpu/online)")
method=""
if [ -r /sys/devices/cpu_core/cpus ]; then
  perf=$(cores_of $(expand "$(cat /sys/devices/cpu_core/cpus)")); method="intel-hybrid cpu_core"
else
  key=""; flist="cpu_capacity cpufreq/cpuinfo_max_freq"
  # x86 without cpu_core: per-core max freq differs on Turbo Boost Max 3.0 parts, so do not treat it as big.LITTLE
  [ "$(uname -m)" = x86_64 ] && flist=""
  for f in $flist; do [ -r /sys/devices/system/cpu/cpu0/$f ] && { key=$f; break; }; done
  if [ -n "$key" ]; then
    max=0; for c in $online; do v=$(cat /sys/devices/system/cpu/cpu$c/$key); [ "$v" -gt "$max" ] && max=$v; done
    top=(); n_dist=0; declare -A vals=()
    for c in $online; do v=$(cat /sys/devices/system/cpu/cpu$c/$key); vals[$v]=1; [ "$v" = "$max" ] && top+=($c); done
    if [ "${#vals[@]}" -gt 1 ]; then perf=$(cores_of "${top[@]}"); method="heterogeneous by $key (max $max)";
    else perf=$(cores_of $online); method="homogeneous, physical cores"; fi
  else perf=$(cores_of $online); method="homogeneous, physical cores (no freq info)"; fi
fi
perf=${TS_T_PERF:-$perf}; all=${TS_T_ALL:-$all}
echo "threads: T_PERF=$perf T_ALL=$all ($method)" >&2
echo "$perf $all"
