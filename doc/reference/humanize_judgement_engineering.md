# Humanize — Judgement Engineering for Agentic Coding

- **Primary Source:** arXiv:2610.08900 (*"Humanize: Judgement Engineering for Agentic Coding"*, Liu et al., Oct 2026)
- **Code / Runtime:** https://github.com/humanfia/humanize (`hmz`)
- **Cited By:** [waterpine_formal_verification_coding_agents.md](waterpine_formal_verification_coding_agents.md) (inspired separating Spec/Model Generator from Independent Reviewer)
- **Archived:** 2026-12-19 (synthesized reference notes for `nano-ai-infra-stack` formal-verification workflow)

---

## 1. Core Thesis: Judgement Engineering

As code generation becomes cheap, the bottleneck shifts from *generating code* to **mechanically enforcing reliable judgement** across planning, building, reviewing, and completion — instead of letting a single LLM session declare its own work "done".

## 2. Three Structural Pillars

1. **Builder–Reviewer Separation**:
   - Models agentic workflows as a **Markov chain over repository states**, alternating between:
     - **Builder Agent**: drafts code, models, specifications, or proofs.
     - **Independent Reviewer Agent** (ideally a separate instance / model / fresh context): critiques candidate outputs against source code and requirements, challenging weak logic, missing properties, and unrealistic modeling assumptions.
2. **Deterministic Mechanical Gates (Hooks)**:
   - Never rely purely on LLM self-evaluation to decide stopping conditions or rule compliance.
   - Deterministic hooks programmatically enforce routing, resource budgets, scope boundaries, and gate checks across the pipeline (72 gates in the full Humanize paper).
3. **Statement-Preservation Checks (Formal Proof Gate)**:
   - Applied to Lean 4 / Olympiad / PutnamBench formal verification (HOA):
   - Runs **mechanically BEFORE the Reviewer Agent** sees the submission, alongside the prover kernel.
   - Guarantees the Builder did NOT stealthily weaken, alter, or trivialize the original theorem statement / spec definitions (e.g., sneaking in `sorryAx` or relaxing preconditions) just to make the proof compile.

## 3. Direct Takeaways for `nano-ai-infra-stack`

- **Independent Review Step**: After `formal-model` drafts a TLA+/Z3 spec, run an independent review pass (fresh subagent context) comparing the model line-by-line against real source code (`nano-aibrix` / `nano-vllm`) to catch model–code drift and hidden assumptions.
- **Mechanical Statement-Preservation Gate**: Our `check_formal_scope.py` script enforces the exact same invariant — frozen spec/property files must remain bit-for-bit unchanged (verified via git hash/diff) during implementation/repair, and no trivial backdoor assumptions are allowed.
