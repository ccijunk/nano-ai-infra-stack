# Independent Formal Spec Review · `ElasticLLMGateway.tla`

> **Reviewer**: Independent Read-Only Subagent (`f989f67b-0277-470e-ae6d-963744f1daa2`, Builder–Reviewer Separation per `.agents/skills/formal-model/SKILL.md`)
> **Initial Verdict**: `CHANGES REQUIRED` (3 BLOCKERs, 7 WARNINGs, 4 NOTEs)
> **Post-Fix Verdict**: **`APPROVED — ALL BLOCKERS & WARNINGS RESOLVED (2026-12-19)`**

---

## Findings & Resolution Table

| ID | Severity | Finding | Resolution Applied |
|---|---|---|---|
| `BLOCKER-01` | BLOCKER | `EXTENDS Integers, FiniteSets` missing `TLC` (`Permutations` undefined). | Added `TLC` to `EXTENDS` (`ElasticLLMGateway.tla:13`). |
| `BLOCKER-02` | BLOCKER | Terminal idle state deadlocks under TLC default `CHECK_DEADLOCK TRUE`, and hijacks `MC_Bug_AutoscalerBlindSpot` before liveness runs. | Added `AllTerminated` stuttering disjunct to `Next`; set `CHECK_DEADLOCK FALSE` in `MC_Bug_AutoscalerBlindSpot.cfg`; kept deadlock checking **enabled** in `verify_tla.py` so real unintended deadlocks are caught! |
| `BLOCKER-03` | BLOCKER | `Preempt(r, v, p)` allowed self-preemption (`r = v`) and weak fairness `WF_vars(FinishReq)` had latent preemption livelock. | Added `/\ (r # v \/ StreamingOn(p) = {r})` to `Preempt` and upgraded `FinishReq` fairness to `SF_vars(FinishReq(r, p))`. |
| `WARNING-01` | WARNING | `NoThunderingHerdBeyondDodge` vacuous in `MC_Safety.cfg` (`|Reqs|=3 < L2Dodge=4`) and `MC_Liveness.cfg` (`|Reqs|=2 <= L2Dodge=2`). | Set `L2Dodge = 2` in `MC_Safety.cfg` (`|Reqs|=3 > 2`, non-vacuous) and `L2Dodge = 1` in `MC_Liveness.cfg` (`|Reqs|=2 > 1`, non-vacuous). |
| `WARNING-02` | WARNING | `NoRetryAfterStream` checked `reqState'` but not `reqOwner'` immutability (`Q1`). | Strengthened `NoRetryAfterStream` to require `reqOwner'[r] = reqOwner[r]` while streaming and `reqOwner'[r] = "none"` on `done`. |
| `WARNING-03` | WARNING | `MC_Bug_AutoscalerBlindSpot.cfg` omitted `INVARIANTS TypeOK`. | Added `INVARIANTS TypeOK` to `MC_Bug_AutoscalerBlindSpot.cfg`. |
| `WARNING-04` | WARNING | `intent.md` named `NoDispatchToUnready` (absent in `.tla`) and drew `preempt()` returning to `admitted`. | Defined `NoDispatchToUnready` in `.tla` + added to `MC_Safety.cfg`; fixed `intent.md` flowchart (`Str --> Str`). |
| `WARNING-05` | WARNING | `server.py:submit()` does lazy KV allocation (in `scheduler.py:53`), and `ReAdmitPreempted` allocates 1 block instead of `1 + reqDecoded`. | Explicitly documented both abstractions and the `server.py` waiting-KV follow-up invariant in `tcb.md` (`TCB-04` & §2). |
| `WARNING-06` | WARNING | `ScaleIn(p)` atomically checks ground-truth `InflightOn(p) = {}`, making `podState[p] # "ready"` in `PodReject503` dead code and excluding TCP-in-flight TOCTOU. | Removed dead disjunct from `PodReject503` and explicitly documented workload-level vs per-pod drain abstraction in `tcb.md` (`TCB-03`). |
| `WARNING-07` | WARNING | `tcb.md` cited `informer.go:129-160` instead of `180-236, 270-337`. | Corrected `tcb.md` and `doc/topics/tla_elastic_gateway.md` line citations to `informer.go:180-236, 270-337`. |
| `NOTE-01..04` | NOTE | `intent.md` fairness wording (`WF_vars(Next)` vs per-action `Fairness`), `MC_Bug_AutoscalerBlindSpot` comment precision. | Updated `intent.md` to cite per-action `Fairness` + `SF_vars(FinishReq)` and clarified `MC_Bug_AutoscalerBlindSpot.cfg` comment. |
