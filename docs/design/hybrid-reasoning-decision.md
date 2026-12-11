# Design: hybrid reasoning + decision model (LLM plans and resolves, Jev decides)

Status: implemented on branch `claude/hybrid-reasoning-jev` as strategy `hybrid` (see section 10), not yet evaluated
against real Jev and LLM runs. Builds on [`jev-decision-model.md`](jev-decision-model.md) and the controller in
`src/tiga/decision/`. Diagram: page 3 of [`tiga-jev-architecture.drawio`](tiga-jev-architecture.drawio).

## 1. Problem

First runs with the pure `jev` strategy (2026-12-11) were not promising: Jev is a System One model and does not
reason. Placing a term in a taxonomy often needs knowledge and a few steps of thought that a single forward pass does
not provide, for example:

- **Word sense.** WordNet terms are ambiguous out of context ("bore", "beaver" and "cannon" are pieces of armour in
  the armour record). Jev sees only the bare string.
- **Global structure.** Which terms are the top-level categories is a decision about the whole batch, not about one
  term. Jev answers each question in isolation.
- **Thin options.** P2 offers up to 150 options described only by their path of names, and the Choice docs say Jev
  separates similar options best when each option says what it covers and what it does not.

The LLM agent has these capabilities but pays for them on every edit: dozens of calls per case, each re-reading the
whole tree and history.

## 2. Idea: amortise the reasoning

Use the reasoning model where reasoning is needed, **once per case and on the uncertain minority of decisions**, and
turn its output into *context* that makes the remaining decisions easy enough for Jev:

1. **Plan (LLM, 1 call per case).** Reason about the whole batch once and write structured context: a domain-sense
   gloss for every term, a skeleton of top-level categories with scope notes, and short placement guidelines (the
   policy).
2. **Decide (Jev, ~1 request per term).** Place terms with the plan in the state and in the option descriptions.
   Confident decisions are applied immediately.
3. **Resolve (LLM, a few batched calls).** Decisions below the confidence threshold are deferred, re-asked once the
   tree is more complete, and only then sent to the LLM in batches, each with Jev's top-k shortlist instead of the
   whole tree.
4. **Review (Jev screens, LLM judges).** Jev's verify pass scores every edge; only the suspicious edges go to the LLM
   in one call.

Every LLM decision is fed back as a **precedent** into later Jev states, so Jev imitates the LLM's reasoning on
similar terms (in-context distillation).

```
            ┌───────────── Plan (LLM, once) ─────────────┐
 v0, V0 ──► │ glosses g(v) · skeleton K + scope notes ·   │
            │ guidelines 𝒫                                │
            └──────────────────────┬─────────────────────┘
                                   ▼ seeds T0 = v0 + K, context C = (g, scopes, 𝒫)
            ┌─────────── Decide (Jev, per term) ──────────┐
            │ place(v | T_i, C, precedents) + adopt nouls │──── p ≥ τ ──► apply edit
            └──────────────────────┬─────────────────────┘
                                   │ p < τ : defer v
                                   ▼ after the queue: re-ask deferred terms (tree now fuller)
            ┌──────── Resolve (LLM, batched) ─────────────┐
            │ b terms per call, each with Jev's top-k      │──► apply + store precedent
            │ shortlist, glosses and guidelines            │     (rationale → Jev context)
            └──────────────────────┬─────────────────────┘
                                   ▼
            ┌──────── Review (Jev screens, LLM judges) ───┐
            │ verify nouls on all edges → flagged edges    │──► re-place / keep
            │ → one LLM call                               │
            └─────────────────────────────────────────────┘
```

## 3. Components

### 3.1 Plan (one structured LLM call)

Input: root and all terms. Output (structured, validated against the batch):

| Field | Content | Used for |
|---|---|---|
| `glosses` | One line per term in the domain's sense ("cannon: armour piece covering the upper or lower arm") | Jev state (`term_gloss`) and every option description |
| `skeleton` | 3–15 terms from the batch that should sit directly below the root, each with a scope note ("covers … ; does not cover …") | Seeds `T0`; first-stage placement options |
| `guidelines` | 5–10 rules for this domain ("all kinds of explosion go under explosion"; "body-part armour goes under armor plate") | Fixed `guidelines` field in every Jev state; this is the policy from section 4.7 of the Jev design |

Validation: skeleton members must be batch terms (no hallucinated names); missing glosses fall back to the bare term.
For batches above ~120 terms the gloss list can be split into two calls. This one call replaces the LLM's implicit
"understand the batch" work, which the current agent repeats on every turn.

### 3.2 Decide (Jev with enriched context)

Changes to the existing P2/P3 questions:

- `state` gains `term_gloss`, `guidelines` and up to 8 `precedents` (LLM decisions on terms that share the candidate
  parents, as "term → parent: rationale").
- Option descriptions become "path — gloss (scope note for skeleton nodes)" instead of the bare path.
- **Two-stage placement** (optional): first a `choice` over the skeleton branches (≤ 15 options with scope notes),
  then a flat `choice` inside the chosen branch. Fewer, better-described options per question; still one request per
  stage, and the adopt nouls ride along with the first one.

### 3.3 Defer, then resolve in batches

- A decision whose chosen probability is below `τ` is **deferred** instead of escalated at once. After the queue is
  done, deferred terms are asked to Jev again: the tree is now more complete and some become confident.
- Still-uncertain terms go to the LLM in batches of `b` (e.g. 10): per term the gloss and Jev's top-k (e.g. 5)
  candidates with their paths and probabilities. The LLM returns one parent per term plus a one-line rationale.
  Compared with today's agent turn, each call sees a shortlist rather than the whole tree, and covers many terms.
- Each LLM decision is applied and stored as a precedent for later Jev questions.

### 3.4 Review: Jev screens, LLM judges

The existing P4 verify pass scores every edge in one Jev request. Edges with `p(yes)` below a threshold, plus terms
placed with low margin, go to the LLM in **one** call that sees only those subtrees. This replaces the current LLM
reviewer, which reads the whole taxonomy every round.

## 4. Expected cost and time per case

For a case with `n` terms and an uncertain fraction `u` after deferral:

| | LLM agent (today) | `jev` (today) | Hybrid (proposed) |
|---|---|---|---|
| LLM calls | dozens (not yet measured), each with the full tree and history | 0 | 1 plan + ⌈u·n / b⌉ resolve + 1 review |
| Jev requests | 0 | ≈ n | ≈ n (+ deferred re-asks, + n for two-stage) |
| Example, n = 150, u = 0.15, b = 10 | dozens | ≈ 150 | **4** LLM calls + ~170–320 Jev requests |

LLM input tokens grow linearly in `n` (the plan and short resolve prompts) instead of with the number of agent turns
times the tree size. Wall time is dominated by the plan call and the few resolve calls; Jev adds ~0.17 s per request,
as measured on WordNet. These are estimates; the real `u` comes from the first experiment.

## 5. Why this should keep the quality

- The hard, global reasoning (senses, top-level structure, domain rules) is still done by the reasoning model, once,
  with the whole batch in view.
- Jev's remaining job is classification against well-described options, which is what it is built for.
- Every decision Jev is unsure about still gets the LLM's reasoning, with a better (shortlisted) question.
- The escalation threshold `τ` is a single dial between "all LLM" (`τ = 1`) and "all Jev" (`τ = 0`). Sweeping it
  gives a cost–quality curve, which is a clean result for the paper whatever the outcome.

## 6. Diagnose before building

Before implementing, the `decisions.jsonl` (or MLflow traces) from the first Jev run should be scored per primitive
against the gold taxonomy: how often P2 picked the gold parent, how often adoption fired wrongly, and whether errors
concentrate on ambiguous terms, top levels or deep levels. That decides which component to build first; a small
script over `decisions.jsonl` and the gold relations can do it.

## 7. Implementation sketch (on top of the current controller)

| Area | Change |
|---|---|
| `decision/planner.py` (new) | Plan call with structured output (`glosses`, `skeleton`, `guidelines`), validation against the batch |
| `decision/questions.py` | State fields `term_gloss`, `guidelines`, `precedents`; option descriptions with glosses and scope notes; branch-level question for two-stage placement |
| `decision/controller.py` | Seed `T0` with the skeleton; defer queue and re-ask; batched resolve with top-k shortlists; precedent store; review that sends flagged edges to the LLM |
| `decision/fallback.py` | Batched `resolve(terms, shortlists)` and `review(edges)` calls returning parent + rationale |
| `config.py` | New strategy `hybrid`; `[hybrid]` switches for each component (`glosses`, `skeleton`, `guidelines`, `precedents`, `two_stage`, `defer`, `resolve_batch_size`, `shortlist_k`, `llm_review`) so each can be ablated |
| Results / MLflow | Columns for LLM calls per phase, deferred, resolved by LLM; plan and resolve calls already appear as LangChain spans in the trace |

## 8. Experiment ladder

Each step adds one component, so the gain of each is measurable (same records, F1 + time + LLM calls):

1. `jev` (current baseline)
2. + glosses
3. + skeleton and guidelines (full plan)
4. + defer and batched LLM resolve
5. + precedents
6. + LLM review of flagged edges
7. `llm_agent` (upper reference)

Plus a `τ` sweep on step 6 for the cost–quality curve.

## 9. Open questions

1. Can you share `results.csv` and a few `decisions.jsonl` from the first run (or point me to the MLflow traces)? That
   tells us which of the failure modes in section 1 dominate.
2. Which LLM should do the plan and resolve calls: the current backbone (`gemma4:31b`) or a stronger reasoning model,
   given it is called only a few times per case? The implementation uses the case's `[[models]]` entry, so a stronger
   model is a config change.

## 10. Implementation notes

| Area | What exists |
|---|---|
| `decision/reasoner.py` | `Reasoner` protocol with `plan`, `resolve`, `review`. `LlmReasoner` uses structured output (pydantic schemas), validates every answer against the batch, the shortlist or the flagged edges, and counts calls and tokens per phase (`plan`, `resolve`, `review`). `OracleReasoner` answers from the gold relations, for smoke tests and upper bounds. |
| `decision/hybrid.py` | `HybridController`: plan, seed the skeleton under the root, put glosses, scope notes and guidelines into the Jev state; one Jev request per term (placement + speculative adoption, as in the Jev controller); terms with chosen probability below `resolve_threshold` are deferred and re-asked once the tree has grown; the rest go to batched LLM resolve calls with each term's Jev top-`shortlist_k` candidates plus the root; every resolved term becomes a precedent in the Jev state; finally Jev verifies all edges and only edges with p(yes) below `review_threshold` (at most `max_review_edges`) go to one LLM review call. With `llm_review = false` the Jev repair loop of the base controller runs instead. |
| `decision/questions.py` | `DecisionContext` (glosses, scope notes, guidelines, precedents) rendered into the Jev state and into option descriptions (`path — gloss \| scope`). |
| `config.py` | Strategy `hybrid`, `[hybrid_variants.<name>]` tables (`HybridConfig`) with one switch per component: `glosses`, `skeleton`, `guidelines`, `precedents`, `defer`, `llm_resolve`, `llm_review`, plus `reasoner = "llm" \| "oracle"` and the thresholds. `matrix.hybrid_variants` selects them. |
| Results / MLflow | `results.csv` gains `hybrid_variant`, `deferred` and `llm_calls`; MLflow logs LLM calls per phase. Plan, resolve and review calls appear as LangChain spans in the case trace next to the `jev.systemone` spans. |
| Config | `configs/hybrid.example.toml` runs the ablation ladder of section 8 (`glosses`, `plan`, `resolve`, `precedents`, `full`) next to plain `jev`. |
| Tests | `tests/test_hybrid.py`: with an oracle Jev and an oracle reasoner every variant reconstructs the gold taxonomy; fake LLMs check validation, deferral, batching, precedents and review moves. |

Smoke test without keys: set `decision_models = ["oracle"]` and `reasoner = "oracle"` in each variant; every case
should reach F1 1.0.
