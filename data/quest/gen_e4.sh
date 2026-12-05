#!/bin/bash
# E4: generate Quest synthetic datasets (N series + d series) and convert to one-transaction-per-line.
set -e
GEN="E:/2026 Tensor Core for FIM/Manuscript/datasets/quest_gen/gen.exe"
OUT="E:/2026 Tensor Core for FIM/Manuscript/paper/e4_quest_synth_20261205"
cd "$OUT"

gen_one() {  # tag ntrans tlen nitems
  local tag=$1 ntrans=$2 tlen=$3 nitems=$4
  if [ ! -f "${tag}.data" ]; then
    "$GEN" lit -ntrans "$ntrans" -tlen "$tlen" -nitems "$nitems" -npats 2000 -patlen 8 -corr 0.25 -conf 0.75 -fname "$tag" -ascii
  fi
  if [ ! -f "${tag}_trans.txt" ]; then
    awk '{if($2!=t && NR>1){print line} ; if($2!=t){line=$3; t=$2} else {line=line" "$3}} END{print line}' "${tag}.data" > "${tag}_trans.txt"
  fi
  echo "$tag: $(wc -l < ${tag}_trans.txt) transactions"
}

gen_one synN1M  1000  20 20
gen_one synN4M  4000  20 20
gen_one synN16M 16000 20 20
gen_one synd5k  4000  20 5
gen_one synd80k 4000  20 80
echo "generation done: $(date)"
