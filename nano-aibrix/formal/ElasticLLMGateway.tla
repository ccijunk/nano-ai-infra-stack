---------------------------- MODULE ElasticLLMGateway ----------------------------
(*
  Formal control-plane specification for the 4-layer elastic LLM gateway and
  backpressure architecture in nano-ai-infra-stack:
    L1 Autoscaler (nano-aibrix/internal/autoscaler/reconcile.go)
    L2 Load-Aware Router + Stale Scrape + Optimistic In-Flight (internal/pool, strategy)
    L3 Central Gateway Flow-Control Queue + Bounded Retry (internal/gateway/gateway.go)
    L4 Engine Watermark Admission + 503 Circuit Breaker + Preemption (nano-vllm/server.py, scheduler.py)

  Design intent & signed Decision Cards: nano-aibrix/formal/intent.md
  TCB & source mapping:                 nano-aibrix/formal/tcb.md
*)
EXTENDS Integers, FiniteSets, TLC

CONSTANTS
  Pods,               \* Finite set of engine pods, e.g. {p1, p2}
  Reqs,               \* Finite set of client requests, e.g. {r1, r2, r3}
  KVCap,              \* Per-pod KV block capacity, e.g. 6
  Watermark,          \* L4 admission reserve: admit only if podKV + 1 <= KVCap - Watermark
  L1ScaleOutKV,       \* L1 pool-level KV threshold to trigger scale-out
  L2Dodge,            \* L2 per-pod effective load threshold to avoid dispatching
  MaxPodQueue,        \* L4 max admitted-but-not-yet-streaming buffer per pod
  MaxRetries,         \* L3 max retries per request on pre-stream 503
  RetryBudget,        \* L3 global retry budget across all requests
  MaxDecode,          \* Upper bound on decode steps per request (small-scope bound)
  BuggyResetOpt,      \* Mutant toggle: TRUE reproduces naive optInflight reset on SyncMetrics
  AutoscalerSeesGWQ   \* Mutant toggle: FALSE reproduces L1 blind spot when L3 hides vLLM load

ASSUME
  /\ Pods # {}
  /\ Reqs # {}
  /\ KVCap \in Nat /\ KVCap >= 2
  /\ Watermark \in 0..(KVCap - 1)
  /\ L1ScaleOutKV \in 1..KVCap
  /\ L2Dodge \in 1..KVCap
  /\ MaxPodQueue \in 1..Cardinality(Reqs)
  /\ MaxRetries \in 0..3
  /\ RetryBudget \in 0..10
  /\ MaxDecode \in 1..4
  /\ BuggyResetOpt \in BOOLEAN
  /\ AutoscalerSeesGWQ \in BOOLEAN

VARIABLES
  podState,           \* [Pods -> {"off", "booting", "ready", "draining"}]
  podKV,              \* [Pods -> 0..KVCap] true allocated KV blocks on pod
  obsKV,              \* [Pods -> 0..KVCap] stale gateway-scraped KV snapshot
  obsQ,               \* [Pods -> 0..Cardinality(Reqs)] stale gateway-scraped pod queue
  unseenAdmitted,     \* [Pods -> 0..Cardinality(Reqs)] admitted since last SyncMetrics (safe mode)
  optInflight,        \* [Pods -> 0..Cardinality(Reqs)] naive counter wiped on SyncMetrics (buggy mode)
  podCooldown,        \* [Pods -> BOOLEAN] brief local cooldown after receiving 503
  reqState,           \* [Reqs -> {"new", "gw", "inflight", "admitted", "streaming", "done", "rej"}]
  reqOwner,           \* [Reqs -> Pods \cup {"none"}]
  reqKV,              \* [Reqs -> 0..KVCap] KV blocks currently held by request on its owner pod
  reqDecoded,         \* [Reqs -> 0..MaxDecode] decode steps completed so far
  reqRetries,         \* [Reqs -> 0..MaxRetries] number of 503 retries used by request
  retryBudgetUsed,    \* 0..RetryBudget global retries consumed
  preempted           \* BOOLEAN: TRUE if any decode hit KVCap and triggered L4 preemption

vars == <<
  podState, podKV, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
  reqState, reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted
>>

-----------------------------------------------------------------------------
(* Derived Sets & Helpers *)

GWQueued == {r \in Reqs : reqState[r] = "gw"}

InflightOn(p) == {r \in Reqs : reqState[r] = "inflight" /\ reqOwner[r] = p}
InflightCount(p) == Cardinality(InflightOn(p))

AdmittedOn(p) == {r \in Reqs : reqState[r] = "admitted" /\ reqOwner[r] = p}
AdmittedCount(p) == Cardinality(AdmittedOn(p))

StreamingOn(p) == {r \in Reqs : reqState[r] = "streaming" /\ reqOwner[r] = p}
ActiveOn(p) == AdmittedOn(p) \cup StreamingOn(p)

ReadyPods == {p \in Pods : podState[p] = "ready"}

\* Gateway's estimated load on pod p:
\*   Safe mode:  stale obsKV + unseenAdmitted (cleared on scrape) + exact InflightCount (cleared on ack)
\*   Buggy mode: stale obsKV + naive optInflight (erroneously wiped to 0 on SyncMetrics)
GWEffectiveLoad(p) ==
  IF BuggyResetOpt
  THEN obsKV[p] + optInflight[p]
  ELSE obsKV[p] + unseenAdmitted[p] + InflightCount(p)

CanRouteTo(p) ==
  /\ podState[p] = "ready"
  /\ ~podCooldown[p]
  /\ GWEffectiveLoad(p) < L2Dodge
  /\ obsQ[p] < MaxPodQueue

AllReadySaturated ==
  \/ ReadyPods = {}
  \/ \A p \in ReadyPods : ~CanRouteTo(p)

MetricsStale(p) ==
  \/ obsKV[p] # podKV[p]
  \/ obsQ[p] # AdmittedCount(p)
  \/ unseenAdmitted[p] > 0
  \/ (BuggyResetOpt /\ optInflight[p] > 0)

-----------------------------------------------------------------------------
(* Initial State — symmetric across Pods and Reqs *)

Init ==
  /\ \E p0 \in Pods : podState = [p \in Pods |-> IF p = p0 THEN "ready" ELSE "off"]
  /\ podKV = [p \in Pods |-> 0]
  /\ obsKV = [p \in Pods |-> 0]
  /\ obsQ = [p \in Pods |-> 0]
  /\ unseenAdmitted = [p \in Pods |-> 0]
  /\ optInflight = [p \in Pods |-> 0]
  /\ podCooldown = [p \in Pods |-> FALSE]
  /\ reqState = [r \in Reqs |-> "new"]
  /\ reqOwner = [r \in Reqs |-> "none"]
  /\ reqKV = [r \in Reqs |-> 0]
  /\ reqDecoded = [r \in Reqs |-> 0]
  /\ reqRetries = [r \in Reqs |-> 0]
  /\ retryBudgetUsed = 0
  /\ preempted = FALSE

-----------------------------------------------------------------------------
(* L3: Client Request Arrival *)

\* A new request enters the L3 central gateway queue.
Arrive(r) ==
  /\ reqState[r] = "new"
  /\ reqState' = [reqState EXCEPT ![r] = "gw"]
  /\ UNCHANGED <<podState, podKV, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

-----------------------------------------------------------------------------
(* L2: Load-Aware Dispatch from Central Queue *)

\* Dispatch a queued request to a ready, non-cooled pod below L2Dodge.
RouteFromGW(r, p) ==
  /\ reqState[r] = "gw"
  /\ CanRouteTo(p)
  /\ reqState' = [reqState EXCEPT ![r] = "inflight"]
  /\ reqOwner' = [reqOwner EXCEPT ![r] = p]
  /\ optInflight' = IF BuggyResetOpt
                    THEN [optInflight EXCEPT ![p] = @ + 1]
                    ELSE optInflight
  /\ UNCHANGED <<podState, podKV, obsKV, obsQ, unseenAdmitted, podCooldown,
                 reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Cooldown on a pod after a 503 eventually expires.
ClearCooldown(p) ==
  /\ podCooldown[p]
  /\ podCooldown' = [podCooldown EXCEPT ![p] = FALSE]
  /\ UNCHANGED <<podState, podKV, obsKV, obsQ, unseenAdmitted, optInflight,
                 reqState, reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Asynchronous Prometheus/Informer scrape of pod p's metrics.
\* Safe mode clears unseenAdmitted (absorbed into obsKV) while preserving InflightCount.
\* Buggy mode wipes optInflight to 0 even when requests are still in flight.
SyncMetrics(p) ==
  /\ podState[p] = "ready"
  /\ MetricsStale(p)
  /\ obsKV' = [obsKV EXCEPT ![p] = podKV[p]]
  /\ obsQ' = [obsQ EXCEPT ![p] = AdmittedCount(p)]
  /\ unseenAdmitted' = [unseenAdmitted EXCEPT ![p] = 0]
  /\ optInflight' = IF BuggyResetOpt
                    THEN [optInflight EXCEPT ![p] = 0]
                    ELSE optInflight
  /\ UNCHANGED <<podState, podKV, podCooldown, reqState, reqOwner,
                 reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

-----------------------------------------------------------------------------
(* L4: Engine Pod Admission, 503 Circuit Breaker, Streaming, Decode & Preemption *)

\* Pod admits an in-flight request when within watermark reserve and local queue cap.
PodAdmit(r, p) ==
  /\ reqState[r] = "inflight"
  /\ reqOwner[r] = p
  /\ podState[p] = "ready"
  /\ podKV[p] + 1 <= KVCap - Watermark
  /\ AdmittedCount(p) < MaxPodQueue
  /\ reqState' = [reqState EXCEPT ![r] = "admitted"]
  /\ reqKV' = [reqKV EXCEPT ![r] = 1]
  /\ podKV' = [podKV EXCEPT ![p] = @ + 1]
  /\ unseenAdmitted' = IF ~BuggyResetOpt /\ unseenAdmitted[p] < Cardinality(Reqs)
                       THEN [unseenAdmitted EXCEPT ![p] = @ + 1]
                       ELSE unseenAdmitted
  /\ optInflight' = IF BuggyResetOpt /\ optInflight[p] > 0
                    THEN [optInflight EXCEPT ![p] = @ - 1]
                    ELSE optInflight
  /\ UNCHANGED <<podState, obsKV, obsQ, podCooldown, reqOwner,
                 reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Pod rejects an in-flight request with HTTP 503 before any token is streamed.
\* Gateway marks podCooldown and either re-queues into L3 (within retry limits) or rejects.
PodReject503(r, p) ==
  /\ reqState[r] = "inflight"
  /\ reqOwner[r] = p
  /\ \/ podKV[p] + 1 > KVCap - Watermark
     \/ AdmittedCount(p) >= MaxPodQueue
  /\ IF reqRetries[r] < MaxRetries /\ retryBudgetUsed < RetryBudget
     THEN /\ reqState' = [reqState EXCEPT ![r] = "gw"]
          /\ reqRetries' = [reqRetries EXCEPT ![r] = @ + 1]
          /\ retryBudgetUsed' = retryBudgetUsed + 1
     ELSE /\ reqState' = [reqState EXCEPT ![r] = "rej"]
          /\ UNCHANGED <<reqRetries, retryBudgetUsed>>
  /\ reqOwner' = [reqOwner EXCEPT ![r] = "none"]
  /\ podCooldown' = [podCooldown EXCEPT ![p] = TRUE]
  /\ optInflight' = IF BuggyResetOpt /\ optInflight[p] > 0
                    THEN [optInflight EXCEPT ![p] = @ - 1]
                    ELSE optInflight
  /\ UNCHANGED <<podState, podKV, obsKV, obsQ, unseenAdmitted, reqKV, reqDecoded, preempted>>

\* Emit first SSE token: once streaming begins, request can never return to gateway queue.
StartStream(r, p) ==
  /\ reqState[r] = "admitted"
  /\ reqOwner[r] = p
  /\ reqState' = [reqState EXCEPT ![r] = "streaming"]
  /\ UNCHANGED <<podState, podKV, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Decode step grows KV by 1 block when space is available.
DecodeStep(r, p) ==
  /\ reqState[r] = "streaming"
  /\ reqOwner[r] = p
  /\ reqKV[r] >= 1
  /\ reqDecoded[r] < MaxDecode
  /\ podKV[p] + 1 <= KVCap
  /\ podKV' = [podKV EXCEPT ![p] = @ + 1]
  /\ reqKV' = [reqKV EXCEPT ![r] = @ + 1]
  /\ reqDecoded' = [reqDecoded EXCEPT ![r] = @ + 1]
  /\ UNCHANGED <<podState, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqState, reqOwner, reqRetries, retryBudgetUsed, preempted>>

\* L4 Preemption: when a streaming request needs a decode block but podKV == KVCap,
\* evict KV of a streaming victim on pod p (recompute pending on same pod; never retried via GW).
\* Mirrors scheduler.py:68-72: preempt another streaming seq first; self-preempt only if alone.
Preempt(r, v, p) ==
  /\ reqState[r] = "streaming" /\ reqOwner[r] = p
  /\ reqKV[r] >= 1
  /\ reqDecoded[r] < MaxDecode
  /\ podKV[p] = KVCap
  /\ reqState[v] = "streaming" /\ reqOwner[v] = p
  /\ reqKV[v] >= 1
  /\ (r # v \/ StreamingOn(p) = {r})
  /\ podKV' = [podKV EXCEPT ![p] = @ - reqKV[v]]
  /\ reqKV' = [reqKV EXCEPT ![v] = 0]
  /\ preempted' = TRUE
  /\ UNCHANGED <<podState, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqState, reqOwner, reqDecoded, reqRetries, retryBudgetUsed>>

\* Recompute-allocate a previously preempted streaming request once 1 KV block is free.
ReAdmitPreempted(r, p) ==
  /\ reqState[r] = "streaming"
  /\ reqOwner[r] = p
  /\ reqKV[r] = 0
  /\ podKV[p] + 1 <= KVCap
  /\ podKV' = [podKV EXCEPT ![p] = @ + 1]
  /\ reqKV' = [reqKV EXCEPT ![r] = 1]
  /\ UNCHANGED <<podState, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqState, reqOwner, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Complete a streaming request and release its KV blocks.
FinishReq(r, p) ==
  /\ reqState[r] = "streaming"
  /\ reqOwner[r] = p
  /\ reqKV[r] >= 1
  /\ podKV' = [podKV EXCEPT ![p] = @ - reqKV[r]]
  /\ reqKV' = [reqKV EXCEPT ![r] = 0]
  /\ reqState' = [reqState EXCEPT ![r] = "done"]
  /\ reqOwner' = [reqOwner EXCEPT ![r] = "none"]
  /\ UNCHANGED <<podState, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqDecoded, reqRetries, retryBudgetUsed, preempted>>

-----------------------------------------------------------------------------
(* L1: Autoscaler Scale-Out, Cold-Start Ready, and ActiveStreamGuard Scale-In *)

ScaleOutSignal ==
  \/ (AutoscalerSeesGWQ /\ GWQueued # {})
  \/ (\E p \in ReadyPods : obsKV[p] >= L1ScaleOutKV)

\* L1 triggers cold start of an "off" pod when pool KV or (in safe mode) GWQueued demands capacity.
ScaleOut(p) ==
  /\ podState[p] = "off"
  /\ ScaleOutSignal
  /\ podState' = [podState EXCEPT ![p] = "booting"]
  /\ UNCHANGED <<podKV, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqState, reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Cold-started GPU pod passes readiness probe and joins the InferencePool.
PodReady(p) ==
  /\ podState[p] = "booting"
  /\ podState' = [podState EXCEPT ![p] = "ready"]
  /\ obsKV' = [obsKV EXCEPT ![p] = 0]
  /\ obsQ' = [obsQ EXCEPT ![p] = 0]
  /\ unseenAdmitted' = [unseenAdmitted EXCEPT ![p] = 0]
  /\ optInflight' = [optInflight EXCEPT ![p] = 0]
  /\ podCooldown' = [podCooldown EXCEPT ![p] = FALSE]
  /\ UNCHANGED <<podKV, reqState, reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* L1 Scale-In gated by ActiveStreamGuard (reconcile.go:60-71):
\* Never scale down a pod with active admitted/streaming/in-flight requests,
\* and (when AutoscalerSeesGWQ) never scale down while GWQueued is non-empty.
ScaleIn(p) ==
  /\ podState[p] = "ready"
  /\ ActiveOn(p) = {}
  /\ InflightOn(p) = {}
  /\ podKV[p] = 0
  /\ ~(AutoscalerSeesGWQ /\ GWQueued # {})
  /\ podState' = [podState EXCEPT ![p] = "draining"]
  /\ UNCHANGED <<podKV, obsKV, obsQ, unseenAdmitted, optInflight, podCooldown,
                 reqState, reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

\* Draining pod completes graceful shutdown to "off".
PodFinishDrain(p) ==
  /\ podState[p] = "draining"
  /\ ActiveOn(p) = {}
  /\ InflightOn(p) = {}
  /\ podKV[p] = 0
  /\ podState' = [podState EXCEPT ![p] = "off"]
  /\ obsKV' = [obsKV EXCEPT ![p] = 0]
  /\ obsQ' = [obsQ EXCEPT ![p] = 0]
  /\ unseenAdmitted' = [unseenAdmitted EXCEPT ![p] = 0]
  /\ optInflight' = [optInflight EXCEPT ![p] = 0]
  /\ podCooldown' = [podCooldown EXCEPT ![p] = FALSE]
  /\ UNCHANGED <<podKV, reqState, reqOwner, reqKV, reqDecoded, reqRetries, retryBudgetUsed, preempted>>

-----------------------------------------------------------------------------
(* Next-State Relation & Specifications *)

\* Intended idle terminal state: all requests finished/rejected and all pods scaled off.
AllTerminated ==
  /\ \A r \in Reqs : reqState[r] \in {"done", "rej"}
  /\ \A p \in Pods : podState[p] = "off"
  /\ UNCHANGED vars

Next ==
  \/ \E r \in Reqs : Arrive(r)
  \/ \E r \in Reqs, p \in Pods : RouteFromGW(r, p)
  \/ \E p \in Pods : ClearCooldown(p)
  \/ \E p \in Pods : SyncMetrics(p)
  \/ \E r \in Reqs, p \in Pods : PodAdmit(r, p)
  \/ \E r \in Reqs, p \in Pods : PodReject503(r, p)
  \/ \E r \in Reqs, p \in Pods : StartStream(r, p)
  \/ \E r \in Reqs, p \in Pods : DecodeStep(r, p)
  \/ \E r, v \in Reqs, p \in Pods : Preempt(r, v, p)
  \/ \E r \in Reqs, p \in Pods : ReAdmitPreempted(r, p)
  \/ \E r \in Reqs, p \in Pods : FinishReq(r, p)
  \/ \E p \in Pods : ScaleOut(p)
  \/ \E p \in Pods : PodReady(p)
  \/ \E p \in Pods : ScaleIn(p)
  \/ \E p \in Pods : PodFinishDrain(p)
  \/ AllTerminated

Spec == Init /\ [][Next]_vars

\* Per-progress-action fairness (SF_vars on FinishReq prevents latent preemption livelock).
Fairness ==
  /\ \A p \in Pods : WF_vars(ScaleOut(p))
  /\ \A p \in Pods : WF_vars(PodReady(p))
  /\ \A p \in Pods : WF_vars(PodFinishDrain(p))
  /\ \A p \in Pods : WF_vars(ClearCooldown(p))
  /\ \A p \in Pods : WF_vars(SyncMetrics(p))
  /\ \A r \in Reqs, p \in Pods : WF_vars(RouteFromGW(r, p))
  /\ \A r \in Reqs, p \in Pods : WF_vars(PodAdmit(r, p))
  /\ \A r \in Reqs, p \in Pods : WF_vars(PodReject503(r, p))
  /\ \A r \in Reqs, p \in Pods : WF_vars(StartStream(r, p))
  /\ \A r \in Reqs, p \in Pods : WF_vars(ReAdmitPreempted(r, p))
  /\ \A r \in Reqs, p \in Pods : SF_vars(FinishReq(r, p))

LivenessSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Safety Invariants — each clause carries a plain-language summary *)

\* Type safety for every state variable.
TypeOK ==
  /\ podState \in [Pods -> {"off", "booting", "ready", "draining"}]
  /\ podKV \in [Pods -> 0..KVCap]
  /\ obsKV \in [Pods -> 0..KVCap]
  /\ obsQ \in [Pods -> 0..Cardinality(Reqs)]
  /\ unseenAdmitted \in [Pods -> 0..Cardinality(Reqs)]
  /\ optInflight \in [Pods -> 0..Cardinality(Reqs)]
  /\ podCooldown \in [Pods -> BOOLEAN]
  /\ reqState \in [Reqs -> {"new", "gw", "inflight", "admitted", "streaming", "done", "rej"}]
  /\ reqOwner \in [Reqs -> Pods \cup {"none"}]
  /\ reqKV \in [Reqs -> 0..KVCap]
  /\ reqDecoded \in [Reqs -> 0..MaxDecode]
  /\ reqRetries \in [Reqs -> 0..MaxRetries]
  /\ retryBudgetUsed \in 0..RetryBudget
  /\ preempted \in BOOLEAN

\* True KV usage on every pod never exceeds physical KV capacity.
KVBounded ==
  \A p \in Pods : podKV[p] <= KVCap

\* Every request has a single consistent owner: none when new/gw/done/rej, a valid pod otherwise.
SingleOwner ==
  \A r \in Reqs :
    IF reqState[r] \in {"inflight", "admitted", "streaming"}
    THEN reqOwner[r] \in Pods
    ELSE reqOwner[r] = "none" /\ reqKV[r] = 0

\* Pod true KV equals the exact sum of KV blocks held by its active requests (no KV leak).
SumKV(S) ==
  LET RECURSIVE Fold(_)
      Fold(T) == IF T = {} THEN 0
                 ELSE LET x == CHOOSE y \in T : TRUE
                      IN reqKV[x] + Fold(T \ {x})
  IN Fold(S)

KVAccountingExact ==
  \A p \in Pods : podKV[p] = SumKV(ActiveOn(p))

\* Never dispatch in-flight requests to non-ready pods.
NoDispatchToUnready ==
  \A p \in Pods : podState[p] # "ready" => InflightOn(p) = {}

\* Never hold active/in-flight requests or KV on off/booting/draining pods (ActiveStreamGuard safety).
ActiveStreamGuardSafety ==
  \A p \in Pods :
    podState[p] # "ready" => (ActiveOn(p) = {} /\ InflightOn(p) = {} /\ podKV[p] = 0)

\* Global and per-request retry budgets are never exceeded.
RetryBudgetRespected ==
  /\ retryBudgetUsed <= RetryBudget
  /\ \A r \in Reqs : reqRetries[r] <= MaxRetries

\* Anti-Thundering-Herd bound: unscraped admissions + in-flight requests to any pod
\* never exceed L2Dodge (holds under safe optimistic accounting; violated by BuggyResetOpt).
NoThunderingHerdBeyondDodge ==
  \A p \in Pods : (unseenAdmitted[p] + InflightCount(p)) <= L2Dodge

\* Preemption probe predicate (checked in MC_Preemption_Bounded and MC_Preemption_Probe).
NoPreemption == ~preempted

-----------------------------------------------------------------------------
(* Action Property *)

\* Once a request starts streaming SSE tokens on a pod, it can never return to gateway queue
\* or be migrated to another pod (owner remains fixed until completion).
NoRetryAfterStream ==
  [][\A r \in Reqs :
       reqState[r] = "streaming" =>
         \/ (reqState'[r] = "streaming" /\ reqOwner'[r] = reqOwner[r])
         \/ (reqState'[r] = "done" /\ reqOwner'[r] = "none")]_vars

-----------------------------------------------------------------------------
(* Liveness Properties — checked under LivenessSpec with SYMMETRY disabled *)

\* Every request entering the L3 gateway queue eventually completes or is cleanly rejected.
EventualDrain ==
  \A r \in Reqs : (reqState[r] = "gw") ~> (reqState[r] \in {"done", "rej"})

\* When requests wait in L3 while all ready pods are saturated and an off pod exists,
\* eventually a pod boots, saturation clears, or the queue drains.
ScaleOutBreaksSaturation ==
  []( (GWQueued # {} /\ AllReadySaturated /\ (\E p \in Pods : podState[p] = "off"))
      => <>(\E p \in Pods : podState[p] = "booting" \/ ~AllReadySaturated \/ GWQueued = {}) )

-----------------------------------------------------------------------------
(* Symmetry helper for Safety-only .cfg files *)

Perms == Permutations(Pods) \cup Permutations(Reqs)

=============================================================================
