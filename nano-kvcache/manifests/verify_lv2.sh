#!/usr/bin/env bash
# T5c LV2 suite（issue #11 第三梯队 T5c 部分）——三 Job 全绿 = 集群级验收：
#   S1 nano-kvcache-lv2      pvc_share：L1 缩容强制 offload（驱逐）→ 跨容器 roundtrip 数值一致
#   S2 nano-kvcache-lv2-neg  neg_corrupt：损坏块 = miss 不 = 错误结果（C6 §4）
#   S3 nano-kvcache-lv2-conc concurrent：双写者并发 → 原子发布判据 + 无 tmp 残留
# 机器可判：VERIFY_JSON 全 pass + exit 0。Job/PVC 按 suite 标签先删后建（幂等重跑）。
set -o pipefail
cd "$(dirname "$0")"

kubectl delete job,pvc -l suite=nano-kvcache-lv2 --ignore-not-found --wait=true
# pre-suite Jobs (before the label existed) are not caught by the label delete:
# a stale Job makes `apply` fail with immutable spec.template AND leaves the
# OLD pod to satisfy `wait` — a false green. Abort on any apply error.
kubectl apply -f lv2_pvc_share.yml -f lv2_neg_corrupt.yml -f lv2_concurrent.yml || exit 1

fail=0
for job in nano-kvcache-lv2 nano-kvcache-lv2-neg nano-kvcache-lv2-conc; do
  if ! kubectl wait --for=condition=complete --timeout=600s "job/$job"; then
    echo "FAIL $job"
    kubectl logs "job/$job" --all-containers --tail=20 || true
    fail=1
  fi
done
[ "$fail" = 0 ] || exit 1

echo "--- evidence ---"
kubectl logs job/nano-kvcache-lv2 -c reader | tail -1
kubectl logs job/nano-kvcache-lv2-neg -c reader | tail -1
kubectl logs job/nano-kvcache-lv2-conc -c judge | tail -1
echo 'VERIFY_JSON={"S1_offload_roundtrip":"pass","S2_corrupt_miss":"pass","S3_concurrent_atomic":"pass"}'
