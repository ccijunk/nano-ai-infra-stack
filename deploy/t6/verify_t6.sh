#!/usr/bin/env bash
# t6 E2E verification — E1–E6 (doc/topics/t6_e2e_demo.md §4).
#
# C5 verify contract: R1 — drives minikube end to end; R4 — machine-readable
# VERIFY_JSON + non-zero exit on failure.
#
# Stage order: cluster/images → manifests → E1 engine → E2 route → E3/E4
# (loadgen + scale-up) → E5 (to-zero + GPU cold-start from-zero) → E6 (metrics).
set -uo pipefail

cd "$(dirname "$0")"
NS=nano-demo
NODE_PORT=30080
# 集群钉死 nano-stack（minikube/AGENTS.md §1；默认 profile `minikube` 是历史误建，
# 无 GPU checkpoint——T2b 权重与 device plugin 都只在 nano-stack 节点上）
PROFILE=nano-stack
RESULTS=()
FAILED=0
pass() { RESULTS+=("\"$1\":\"pass\""); echo "PASS $1 ${2:-}"; }
fail() { RESULTS+=("\"$1\":\"fail\""); echo "FAIL $1 ${2:-}"; FAILED=1; }
# stage-0 基础设施硬检查（issue #6）：use-context/apply/wait 失败必须 fast-fail，
# 不得漏进 E1 空转 420s 把 infra 错误误报为 E1 失败；E1–E6 fail-continue 不受影响
hard() { fail PRE "$1"; printf 'VERIFY_JSON={%s}\n' "$(IFS=,; echo "${RESULTS[*]}")"; exit 1; }
kubectl config current-context 2>/dev/null | grep -q "^$PROFILE$" || kubectl config use-context "$PROFILE" \
  || hard "use-context $PROFILE failed"

replicas() { kubectl -n "$NS" get deploy nano-vllm-engine -o jsonpath='{.spec.replicas}'; }
poll_replicas() { # poll_replicas <desc> <timeout_s> <want> — re-read every tick
  local desc=$1 timeout=$2 want=$3
  for _ in $(seq 1 $((timeout / 5))); do
    [ "$(replicas)" = "$want" ] && { echo "  $desc: ok"; return 0; }
    sleep 5
  done
  echo "  $desc: TIMEOUT (${timeout}s, replicas=$(replicas))"; return 1
}
completions() { curl -s -m 90 -X POST "http://$(minikube -p "$PROFILE" ip):$NODE_PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano-model","prompt":"hello nano","max_tokens":16,"temperature":0}'; }

# ---------- stage 0: cluster, weights, images ------------------------------
minikube -p "$PROFILE" status >/dev/null 2>&1 || minikube -p "$PROFILE" start
# GPU device plugin sanity (minikube/AGENTS: resume 后 allocatable=0 是常态)
ALLOC=$(kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com\/gpu}')
if [ "${ALLOC:-0}" = "0" ]; then
  echo "  GPU allocatable=0 → 重建 device plugin pod（minikube/AGENTS §3.2）"
  kubectl -n kube-system delete pods -l name=nvidia-device-plugin
  sleep 10
  ALLOC=$(kubectl get nodes -o jsonpath='{.items[0].status.allocatable.nvidia\.com\/gpu}')
fi
[ "${ALLOC:-0}" != "0" ] || hard "no GPU allocatable"
# 权重存在性（T2b V9 产物；缺失则先跑 deploy/cluster/train/train-job.yaml）
minikube -p "$PROFILE" ssh -- "test -f /mnt/nano-stack/train/v9/ckpt/step000020/model/model.safetensors" \
  || hard "checkpoint missing in minikube VM (run train-job first)"

# image refresh discipline（train/002 坑 1：rm → load → sha 比对，不信 tag）。
# rm 必须节点侧 docker rmi -f：`minikube image rm` 遇到退出容器仍引用镜像时 conflict 失败
# （exit 0 吞错 → 同 tag load 静默跳过 → 节点留旧镜像，run9 实证）
for IMG in nano-stack/engine:vllm nano-stack/loadgen:t6 nano-stack/gateway:t5 nano-stack/autoscaler:t5; do
  minikube -p "$PROFILE" ssh -- "docker rmi -f $IMG" >/dev/null 2>&1 || true
  minikube -p "$PROFILE" image load "$IMG" >/dev/null
done
LOCAL_SHA=$(docker images --format '{{.ID}}' nano-stack/engine:vllm)
# minikube image ls 在本版本只列名字无 ID 列 → sha 取自节点内 docker 视角（远端命令单字符串，train/002 坑 3）；
# ssh 输出带 \r（command substitution 只剥 \n），必须 tr -d '\r' 否则字符串比较假失败
NODE_SHA=$(minikube -p "$PROFILE" ssh -- "docker images --format '{{.ID}}' nano-stack/engine:vllm" 2>/dev/null | tr -d '\r' | head -1)
[ "$LOCAL_SHA" = "$NODE_SHA" ] || hard "engine image sha mismatch ($LOCAL_SHA vs $NODE_SHA)"

kubectl apply -f 00-namespace.yml -f 01-rbac.yml -f 02-engine.yml \
  -f 03-prometheus.yml -f 04-gateway.yml -f 05-autoscaler.yml \
  || hard "kubectl apply rejected manifests"
kubectl -n "$NS" wait --for=condition=available --timeout=420s \
  deploy/nano-prometheus deploy/nano-gateway deploy/nano-autoscaler \
  || hard "core deployments not available (420s)"
kubectl -n "$NS" wait --for=condition=available --timeout=420s deploy/nano-vllm-engine \
  || hard "engine deployment not available (420s)"

# ---------- E1: demand-wake from zero → GPU pod serving ---------------------
# autoscaler min=0 是终态语义：全链 apply 后引擎即被拉到 0（queue=0 无 demand）。
# E1 改为需求先行（platform/008② 闭环）：请求打 gateway → 502 计入
# nano_gateway_no_upstream_total → demand floor 抬 1 → GPU 冷启动 → informer 收编 → 200。
E1_OK=0
CODE=000
for _ in $(seq 1 84); do
  CODE=$(curl -s -o /tmp/t6_wake.json -w '%{http_code}' -m 90 -X POST \
    "http://$(minikube -p "$PROFILE" ip):$NODE_PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"nano-model","prompt":"hello nano","max_tokens":16,"temperature":0}' || echo 000)
  if [ "$CODE" = "200" ] && grep -q '"object": *"text_completion"' /tmp/t6_wake.json; then E1_OK=1; break; fi
  sleep 5
done
GPU_REQ=$(kubectl -n "$NS" get deploy nano-vllm-engine -o jsonpath='{.spec.template.spec.containers[0].resources.requests.nvidia\.com\/gpu}')
if [ "$E1_OK" = "1" ] && [ "$GPU_REQ" = "1" ]; then
  pass E1 "demand-wake 502→floor→GPU pod serving (gpu_req=$GPU_REQ)"
else
  fail E1 "wake did not converge (last code=$CODE) gpu_req=$GPU_REQ"
fi

# ---------- E2: route through gateway to the real GPU pod -------------------
# 引擎 readiness ≠ informer 已收编（事件传播延迟，实测可 >30s）→ 探针必须带重试环
E2_OK=0
for _ in $(seq 1 24); do
  if completions | grep -q '"object": *"text_completion"'; then E2_OK=1; break; fi
  sleep 5
done
if [ "$E2_OK" = "1" ]; then
  pass E2 "gateway → informer → podIP:8000 → real engine 200"
else
  fail E2 "completion via gateway failed (informer never picked up engine?)"
fi

# ---------- E3/E4: loadgen Job + autoscaler scale-up ------------------------
kubectl -n "$NS" delete job nano-loadgen --ignore-not-found
kubectl apply -f 06-loadgen-job.yml
if kubectl -n "$NS" wait --for=condition=complete --timeout=600s job/nano-loadgen; then
  LOG=$(kubectl -n "$NS" logs job/nano-loadgen)
  echo "$LOG" | grep '^LOADGEN_JSON=' | tail -1
  if echo "$LOG" | grep -q '"ok": 300\|"ok":300'; then
    pass E3 "loadgen 300/300 ok"
  else
    fail E3 "loadgen ok-rate < 1: $(echo "$LOG" | grep LOADGEN_JSON | tail -1)"
  fi
else
  fail E3 "loadgen job did not complete"
fi
UP=$(kubectl -n "$NS" logs deploy/nano-autoscaler --tail=100 | grep -c scale_up || true)
if [ "$UP" -ge 1 ]; then
  pass E4 "autoscaler wrote scale_up during load ($UP events)"
else
  fail E4 "no scale_up in autoscaler log"
fi

# ---------- E5: to-zero + GPU cold-start from-zero --------------------------
if poll_replicas "replicas -> 0 (window 30s)" 420 0; then
  for _ in $(seq 1 24); do
    [ -z "$(kubectl -n "$NS" get pods -l app=nano-vllm-engine -o name 2>/dev/null)" ] && break
    sleep 5
  done
  sleep 5 # informer delete-event propagation（platform/010 §3.3 同款）
  CODE=$(curl -s -o /tmp/t6_fromzero.json -w '%{http_code}' -m 10 \
    -X POST "http://$(minikube -p "$PROFILE" ip):$NODE_PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"nano-model","prompt":"wake","max_tokens":8,"temperature":0}' || echo 000)
  if [ "$CODE" = "502" ] && grep -q gateway_unreachable /tmp/t6_fromzero.json; then
    if poll_replicas "replicas -> 1 (demand floor)" 120 1 &&
       kubectl -n "$NS" wait --for=condition=available --timeout=420s deploy/nano-vllm-engine &&
       completions | grep -q '"object": *"text_completion"'; then
      pass E5 "to-zero → 502 → floor → GPU pod serving (cold start within budget)"
    else
      fail E5 "from-zero did not converge"
    fi
  else
    fail E5 "expected 502 at zero replicas, got $CODE"
  fi
else
  fail E5 "did not scale to zero"
fi

# ---------- E6: metrics closed loop -----------------------------------------
Q=$(kubectl get --raw "/api/v1/namespaces/$NS/services/http:nano-prometheus:9090/proxy/api/v1/query?query=nano_queue_depth" 2>/dev/null || echo '{}')
DEC=$(kubectl -n "$NS" logs deploy/nano-autoscaler --tail=50 | grep -ci 'recommend\|scale\|hold' || true)
# series labels are engine/model (+ instance/job/pod from Prometheus); run13's
# original grep for '"metric_type"' matched nothing — no such label exists anywhere
if echo "$Q" | grep -q '"nano_queue_depth"' && [ "$DEC" -ge 1 ]; then
  pass E6 "nano_queue_depth series in Prometheus + autoscaler decisions logged"
else
  fail E6 "query=$(echo "$Q" | head -c 120) decisions=$DEC"
fi

printf 'VERIFY_JSON={%s}\n' "$(IFS=,; echo "${RESULTS[*]}")"
exit $FAILED
