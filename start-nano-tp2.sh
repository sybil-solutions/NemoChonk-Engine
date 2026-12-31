#!/usr/bin/env bash
# Start (or manage) mistralai/NemoChonk-Nano-95B-A7B-Preview in TP=2 across the two DGX Sparks
# configured in scripts/local.sh (HEAD_HOST = rank 0 + API/NFS, WORKER1 = rank 1).
#
# Weights live once on the head node (~/models/hf/NemoChonk-Nano-95B-A7B-Preview) and are exported
# read-only over ConnectX-7 via userspace NFSv4.2; the compiled build/nemochonk_engine binary is
# synced to the worker inside a thin CUDA 13 + NCCL 2 + RDMA/RoCE runtime container.
#
# Usage:
#   ./start-nano-tp2.sh                    Start TP=2 (default: 1M ctx, 16 slots, 40,960 KV pages = 10.49M pooled tokens)
#   ./start-nano-tp2.sh restart            Restart
#   ./start-nano-tp2.sh status             Show NFS sidecar, download progress, ranks, /health
#   ./start-nano-tp2.sh nfs-setup          Start/verify NFS-Ganesha + worker NFS volumes only
#   ./start-nano-tp2.sh download           Start/check background max-speed HF download (+ PCA sidecar on start)
#   DRY_RUN=1 ./start-nano-tp2.sh          Print resolved cluster plan & docker commands
#   ./start-nano-tp2.sh -h|--help          Show this help
#
# Common overrides (exported env > scripts/local.sh > .env > scripts/tp4_config.sh defaults):
#   TP=2 HEAD_HOST=192.168.1.200 WORKER1=192.168.1.201 MASTER_ADDR=192.168.100.1
#   MODEL_DIR=~/models/hf/NemoChonk-Nano-95B-A7B-Preview MODEL_NAME=NemoChonk-Nano
#   MAX_SEQ_LEN=1048576 MAX_SLOTS=16 MAX_BATCH=16384 HTTP_WORKERS=2 MTP_STEPS=3
#   NC_KV_POOL_PAGES=40960 (10.49M pooled KV tokens = 58.0 GiB/rank) NC_PREFIX_GLOBAL_LRU=16
#   NC_DENSE_PREFILL_MX8=0 NC_MOE_PREFILL_QMMA=0 (strict Track A prefill; faster than Track B on Nano TP=2)
#   NC_SPARK_MEM_RESERVE_GIB=6 NC_FITQ2_TP2_VISION_RANK1=1
#   GDP_QUANT=mxfp8 TRUNK_QUANT=mxfp8 LM_HEAD_QUANT=mxfp8
#   NC_COALESCE_MOE_AR=1 NC_FUSED_AR_WIDE=1 NC_SHARD_MOE_UP=1 NC_SHARD_MOE_PRE=1
#   NC_SHARD_MTP_LINEAR=1 NC_DIST_STOCH_VERIFY=1 NC_SHARD_LM_HEAD=1
#   NC_DENSE_PREFILL_MX8=0 NC_MOE_PREFILL_QMMA=0 (strict Track A prefill default on TP=2)
#   MEM_NEED_GIB=96 MEM_CHECK=1 SMOKE_TEST=1 SKIP_TP_FLAG_CHECK=0
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"

case "${1:-}" in
  -h|--help|help)
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
    ;;
esac

export NANO_TP2=1
export TP="${TP:-2}"
export NC_USE_SYSTEMD="${NC_USE_SYSTEMD:-0}"
export NC_PCA_LOCAL_MINP="${NC_PCA_LOCAL_MINP:-1}"
exec "${ROOT}/start-flash-tp4.sh" "$@"
