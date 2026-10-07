#!/usr/bin/env bash
# t5 LV2 minikube verification — V10–V13 (doc/topics/t5_nano_aibrix.md §4).
#
# C5 verify contract: R1 — drives minikube end to end (cluster up → image
# load → manifests → probes); R4 — machine-readable conclusion via VERIFY_JSON
# and a non-zero exit on any failed stage.
#
# Stage order declaration (platform/010): V12a (scale-up under load) runs
# BEFORE V11 so the informer-convergence probe sees a multi-pod pool; V10 →
# V12a → V11 → V12b(to-zero) → V12c(from-zero) → V13.
set -euo pipefail

cd "$(dirname "$0")"
NODE_PORT=30080
RESULTS=()
FAILED=0
pass() { RESULTS+=("\"$1\":\"pass\""); echo "PASS $1 ${2:-}"; }
fail() { RESULTS+=("\"$1\":\"fail\""); echo "FAIL $1 ${2:-}"; FAILED=1; }

# ---------- stage 0: cluster + images + manifests -------------------------
minikube -p minikube status >/dev/null 2>&1 || minikube start
minikube image load nano-stack/mock-engine:t5 nano-stack/gateway:t5 nano-stack/autoscaler:t5
kubectl apply -f 01-rbac.yml -f 02-mock-engine.yml -f 03-prometheus.yml -f 04-gateway.yml -f 05-autoscaler.yml
kubectl wait --for=condition=available --timeout=300s \
  deploy/nano-mock-engine deploy/nano-prometheus deploy/nano-gateway deploy/nano-autoscaler

GW="http://$(minikube ip):$NODE_PORT"
req() { curl -s -m 5 -X POST "$GW/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"nano-model","prompt":"lv2","max_tokens":16}'; }
replicas() { kubectl get deploy nano-mock-engine -o jsonpath='{.spec.replicas}'; }
routed_addrs() { curl -s "$GW/metrics" | grep '^nano_gateway_routed_total' \
  | grep -o 'pod="[^"]*"' | sort -u; }
poll_replicas() { # poll_replicas <desc> <timeout_s> <want> — replicas() is
  # re-evaluated EVERY iteration (a test string with "$(replicas)" embedded
  # would be expanded once at call time and frozen — root-caused 2026-10-07).
  local desc=$1 timeout=$2 want=$3
  for _ in $(seq 1 $((timeout / 5))); do
    if [ "$(replicas)" = "$want" ]; then echo "  $desc: ok"; return 0; fi
    sleep 5
  done
  echo "  $desc: TIMEOUT after ${timeout}s (replicas=$(replicas))"; return 1
}

# ---------- V10: topology — three images, three independent Deployments ----
img() { kubectl get deploy "$1" -o jsonpath='{.spec.template.spec.containers[0].image}'; }
if [ "$(img nano-mock-engine)" = "nano-stack/mock-engine:t5" ] &&
   [ "$(img nano-gateway)"   = "nano-stack/gateway:t5" ] &&
   [ "$(img nano-autoscaler)" = "nano-stack/autoscaler:t5" ]; then
  pass V10 "mock-engine / gateway / autoscaler as independent deployments"
else
  fail V10 "unexpected images: $(img nano-mock-engine) $(img nano-gateway) $(img nano-autoscaler)"
fi

# ---------- V12a: load → autoscaler scales to clamp upper bound ------------
PIDS=()
start_load() {
  for _ in $(seq 1 40); do
    ( while :; do curl -sf -m 2 -X POST "$GW/v1/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"nano-model","prompt":"lv2","max_tokens":16}' >/dev/null 2>&1 || true; done ) &
    PIDS+=($!)
  done
}
stop_load() {
  [ ${#PIDS[@]} -gt 0 ] && kill "${PIDS[@]}" 2>/dev/null || true
  wait 2>/dev/null || true; PIDS=()
}
trap stop_load EXIT
start_load
if poll_replicas "replicas -> 10 (clamp upper bound)" 240 10 &&
   kubectl logs deploy/nano-autoscaler --tail=200 2>/dev/null | grep -q "scale_up"; then
  pass V12 "load-driven scale-up reached --max=10, written by the autoscaler"
else
  fail V12 "scale-up did not reach 10 (replicas=$(replicas))"
fi

# ---------- V11: kill a pod → informer converges; new pod visible ----------
BEFORE=$(routed_addrs)
BEFORE_PODS=$(kubectl get pods -l app=nano-mock-engine -o name | sort)
OLD=$(kubectl get pods -l app=nano-mock-engine -o jsonpath='{.items[0].metadata.name}')
kubectl delete pod "$OLD"
NEW_READY=false
for _ in $(seq 1 36); do
  # replacement = a pod name the pre-delete set did not have
  REPL=$(comm -13 <(echo "$BEFORE_PODS") <(kubectl get pods -l app=nano-mock-engine -o name | sort) | head -1 || true)
  if [ -n "$REPL" ] &&
     kubectl get "${REPL#pod/}" -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null | grep -q true; then
    NEW_READY=true; break
  fi
  sleep 5
done
v11_ok=false
for _ in $(seq 1 36); do
  req >/dev/null 2>&1 || true # traffic drives the routed counters
  NEW_ADDR=$(comm -13 <(echo "$BEFORE") <(routed_addrs) | head -1 || true)
  if [ -n "$NEW_ADDR" ]; then v11_ok=true; break; fi
  sleep 5
done
if $v11_ok; then
  pass V11 "pod $OLD deleted → replacement serving via informer ($NEW_ADDR)"
else
  fail V11 "replacement pod not picked up by the gateway informer"
fi

# ---------- V12b: quiet → stabilization window → scale to zero -------------
# Budget 420s (KPA): stable track 180s avg drain (client.go:28 production
# default) + demand window 2m (platform/008 ②) + 30s stabilization window +
# rate-clamped steps (--max-scale-down-rate 2, chunk 3). The 300s budget was
# sized for the hpa trunk — the KPA run lost the race by seconds
# (to-0 write landed as the poll expired).
stop_load
if poll_replicas "replicas -> 0 (stable drain + demand window + window 30s)" 420 0; then
  pass V12 "idle scale-to-zero (platform/008 ① window semantics)"
else
  fail V12 "did not scale to zero (replicas=$(replicas))"
fi

# ---------- V12c: request at zero → 502 + demand floor → back to one -------
# spec.replicas=0 is not enough: terminating pods keep serving until they are
# gone, and the informer keeps them routable until the delete event lands.
for _ in $(seq 1 24); do
  [ -z "$(kubectl get pods -l app=nano-mock-engine -o name 2>/dev/null)" ] && break
  sleep 5
done
sleep 5 # informer delete-event propagation
CODE=$(curl -s -o /tmp/lv2_fromzero.json -w '%{http_code}' -m 5 \
  -X POST "$GW/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"nano-model","prompt":"lv2","max_tokens":16}' || echo 000)
if [ "$CODE" = "502" ] && grep -q gateway_unreachable /tmp/lv2_fromzero.json; then
  if poll_replicas "replicas -> 1 (demand floor, platform/008 ②)" 120 1; then
    v12c=false
    for _ in $(seq 1 24); do
      if [ "$(req | grep -c '"object": "text_completion"' || true)" -ge 1 ]; then
        v12c=true; break
      fi
      sleep 5
    done
    if $v12c; then
      pass V12 "scale-from-zero: 502 gateway_unreachable → floor → pod serving"
    else
      fail V12 "pod up but not serving after scale-from-zero"
    fi
  else
    fail V12 "demand floor did not lift replicas to 1 (replicas=$(replicas))"
  fi
else
  fail V12 "expected 502 gateway_unreachable at zero replicas, got $CODE"
fi

# ---------- V13: image boundary — R6 self-checks + in-cluster images -------
if docker run --rm nano-stack/gateway:t5 -version | grep -q "nano-aibrix gateway" &&
   docker run --rm nano-stack/autoscaler:t5 -version | grep -q "nano-aibrix autoscaler" &&
   [ "$(minikube image ls --format '{{.Name}}' 2>/dev/null | grep -c 'nano-stack/')" -ge 3 ]; then
  pass V13 "R6 self-checks pass; three nano-stack images loaded into minikube"
else
  fail V13 "image self-check or in-cluster image presence failed"
fi

stop_load
trap - EXIT
printf 'VERIFY_JSON={%s}\n' "$(IFS=,; echo "${RESULTS[*]}")"
exit $FAILED
