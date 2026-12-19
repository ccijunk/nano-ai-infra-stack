# GitHub Next — Chopin (Agentic Planning & Review Environment)

- **Primary Source:** https://githubnext.com/projects/chopin/ (`githubnext/chopin`, Prototype, Sep 2026)
- **Authors:** Krzysztof Cieślak, Maggie Appleton (GitHub Next)
- **Cited By:** [githubnext_pdd_kit.md](githubnext_pdd_kit.md) (PDD Kit runs inside Chopin as a planning partner)
- **Archived:** 2026-12-19 (synthesized reference notes for `nano-ai-infra-stack` formal-verification workflow)

---

## 1. Problem Addressed

When coding agents generate code rapidly, **planning and review** become the true human bottleneck. Traditional single-player markdown planning suffers from:
- Single-player isolation & lost discussion context across long chats;
- "Vibe-coded slop" from underspecified requirements;
- Unrecorded trade-offs where future edits silently overwrite earlier intent.

## 2. Core Patterns Relevant to Formal Workflows

1. **Immutable Decision Cards**:
   - Whenever an ambiguity cannot be resolved from the codebase alone, the Planner surfaces a structured **Decision Card** (explaining the relevant code context first).
   - Once answered/signed off, the decision is locked into an **immutable decision log** separate from mutable prose, preventing silent drift.
2. **Living Rough-Work / Intent Map**:
   - Maintains a compact top-of-plan summary (flow diagrams, spec landscape, intent map) so humans never have to scroll back through long transcripts to verify what was agreed.
3. **Structured Investigation & Handoff**:
   - Separates codebase research/investigation reports from execution, handing a signed-off plan contract downstream to coding/verification agents.
