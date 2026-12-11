# Design: replacing the reasoning LLM step with the Jev decision model

Status: implemented on branch `claude/project-thread-mevkgs` (controller, clients, config, tests); not yet run against Jev.
Diagram: [`tiga-jev-architecture.drawio`](tiga-jev-architecture.drawio) (page 1 is the current architecture, page 2 the
proposed one).

Decisions taken (Bennet, 2026-12-11): use **Jev from TypeSafe**; **no adapter training**; **no policy for now** (a later
LLM-driven policy layer may be added to stabilise Jev, see section 4.7).

## 1. Goal and hypothesis

Today every edit in TIGA comes from an LLM turn: the model reads the rendered state, reasons in text, and emits a tool
call (`add_category`, `remove_category`, `view_category_subtree`, `update_policy`) with free-text arguments and a
`rational`. One case takes dozens of such calls, each costing seconds and thousands of output tokens.

Hypothesis: the edits TIGA needs are *choices*, not text. "Under which existing node does this term go?", "Is this node
actually a kind of the new term?", "Does this edge still hold?" can each be answered by a decision model that returns a
probability distribution over a closed set of options. If every tool call is factored into such questions and
deterministic code applies the edit, runs should be much faster and cheaper at similar edge/ancestor/entity F1.

## 2. What Jev is (as of December 2026)

Jev is TypeSafe's "System One" model: unstructured state in, typed probabilistic decisions out
([announcement](https://typesafe.ai/blog/introducing-system-one-models-and-jev), [docs](https://docs.typesafe.ai)).

| Property | Value | Consequence for TIGA |
|---|---|---|
| Output | Per question a typed answer with calibrated `probabilities` and a `confidence`; **no free text** | No `rational`, no policy text, no invented names. Every argument comes from a menu we build. |
| Question types | `choice` (one of up to **255** options), `noul` (probability of yes, 0–1), `score` (ordinal levels), `box` (images) | Placement = `choice`; restructuring and verification = `noul`; generality ordering = `score`. |
| Batching | One request = one `state` + any number of questions, answered **independently and in parallel** | All questions about one term go in one request ("speculative fan-out"). Questions cannot depend on each other's answers within a request. |
| Context | 64k tokens per request (state + all questions), 32k per question | A 150-node taxonomy plus ~150 short questions fits comfortably. |
| Latency | 70–500 ms end to end per request (vendor figure) | About one request per term. |
| Price | $0.042 per million input tokens, output free | Cents per case. |
| Access | Hosted only: `POST https://api.typesafe.ai/v1/systemone`, `Authorization: Bearer $TYPESAFE_API_KEY`; early access via waitlist (console.typesafe.ai) | **No local hardware needed**; an API key is the only prerequisite. |
| Models | `jev-1.14.0` (current), `jev-1.13.0`; aliases `jev-latest`, `jev-preview` move between releases | Pin `jev-1.14.0` for the paper and log the `model` field of every response. |
| SDK | `typesafe-sdk` (PyPI, 0.7.6, Python ≥ 3.11): `Choice`/`Noul`/`Score` + `TypeSafeClient.system_one(...)` | Same Python floor as TIGA; can be an optional extra. |
| Errors | `429` and `529` are retryable with exponential backoff; body ≤ 32 MiB | Retry policy in the client. |
| Confidence | For `choice`: `(p_max − 1/n)/(1 − 1/n)`, a concentration measure, not P(correct). Docs advise thresholding the **probability of the chosen option** (examples 0.67 / 0.93) and, for `noul`, yes > 0.7 / no < 0.3 | Escalation and adoption thresholds are set on probabilities and tuned on a dev split. |
| Not available | No adapters or fine-tuning in scope, no option-order averaging, no explicit abstain flag, closed weights | Quality must come from question design and the controller; reproducibility relies on version pinning. |

Sources: [TypeSafe blog](https://typesafe.ai/blog/introducing-system-one-models-and-jev),
[Quick start](https://docs.typesafe.ai/introduction/quickstart.md), [Choice](https://docs.typesafe.ai/primitives/choice.md),
[Confidence](https://docs.typesafe.ai/confidence.md), [Models](https://docs.typesafe.ai/models.md),
[Request rules](https://docs.typesafe.ai/api/errors.md),
[Hierarchical classification cookbook](https://docs.typesafe.ai/cookbooks/hierarchical_classification.md),
[typesafe-sdk on PyPI](https://pypi.org/project/typesafe-sdk/).

## 3. Why the current loop cannot be swapped one-to-one

| Current LLM action | Arguments | Problem for a decision model |
|---|---|---|
| `add_category(parent_id, category_name, rational)` | parent id, name from the batch, free text | `rational` is text; the name must not be chosen freely |
| `remove_category(category_id, rational)` | node id, free text | Removal deletes the **whole subtree**; it is mostly the first half of a "restructure" (remove, then re-add) |
| `view_category_subtree(category_id, rational)` | node id | Exists only because the LLM's context is limited; the controller can render any view |
| `update_policy(content)` | free text | Text generation |
| Reviewer `g_φ` | free-text feedback + `remove_category` | Text generation |
| Trimmed tool memory `M_i` | rationales | No rationales exist any more |

So the agent loop is replaced by a **controller** (plain Python) that owns the state and decides *which questions to
ask*; Jev only answers closed questions. Every argument is either chosen from a menu the controller builds, or derived
deterministically.

## 4. Proposed architecture

```
          ┌──────────────────────────── Controller (deterministic Python) ─────────────────────────────┐
 v0, V0 → │ 1 Initialise   T0 = {v0}; queue = V0 (optionally sorted by one batched Jev score request)    │
          │ 2 Next term    v = queue.pop()                                                              │
          │ 3 Decide       ONE Jev request:  choice parent ∈ all nodes of T_i   (≤ 255 options)         │
          │                                  + noul "is n a kind of v?" for candidate nodes n           │
          │ 4 Apply        add_child(parent, v); move_node(s, v) for siblings s with p(yes) > τ_adopt   │
          │    (loop 2–4 until queue empty)                                                             │
          │ 5 Repair pass  ONE Jev request: noul "is c a kind of parent(c)?" for every edge             │
          │                p(yes) < τ_repair → detach c with subtree, re-place via step 3 (≤ k passes)   │
          └──────────────┬─────────────────────────────────────────────────┬──────────────────────────┘
                         │ state + questions (HTTPS)                        │ p(chosen) < τ_escalate
                         ▼                                                  ▼
               Jev (TypeSafe, hosted, pinned version)              optional LLM fallback (existing model)
```

### 4.1 State

`S_i = (T_i, V_i, D_i)`: taxonomy, remaining terms, and a decision log `D_i` (questions, options, probabilities,
confidence, chosen, latency, input tokens, model version, who decided). `D_i` replaces the tool-call memory `M_i` for
analysis but is **not fed back**: the current tree already encodes all past decisions, so each request is
self-contained.

The Jev `state` is a JSON object, fixed parts first: `{"domain": v0, "taxonomy": <indented tree with ids>, "term": v}`.

### 4.2 Decision primitives

| # | Primitive | Jev type | Options | Replaces |
|---|---|---|---|---|
| P1 | **Order** (optional): how general is term *x* within the domain? One request with a `score` question per term | `score` (5 levels) | very general … very specific | The LLM's implicit ordering |
| P2 | **Place**: which existing category is the most specific correct parent of *v*? | `choice` | every node of `T_i` (key = node id, description = name and path); flat, since benchmarks have ≤ 150 entities, well under 255 | `add_category.parent_id` |
| P3 | **Adopt**: is *n* a kind of *v*? | `noul`, one per candidate, same request as P2 | yes / no | `remove_category` + re-`add_category` (restructure) |
| P4 | **Verify**: is *c* a kind of its parent *p*? | `noul`, one per edge, one request per pass | yes / no | Reviewer `g_φ` and its `remove_category` |

`category_name` needs no decision: the controller takes the next term from the queue, so hallucinated or duplicate
names are impossible by construction (today `ToolMonitoringMiddleware` must reject them).

**P3 candidates.** Questions in one request cannot see each other's answers, so P3 cannot wait for the chosen parent.
The robust default is to ask P3 for **all current nodes** (≤ 150 short `noul` questions, a few thousand tokens) and act
only on the siblings under the chosen parent. A `two_step` mode (P2 first, then P3 for the actual siblings) halves the
tokens at the cost of a second round trip. Both are config options, so the trade-off can be measured.

**Placement variants** (config `placement`):
- `flat` (default): one `choice` over all nodes. One request per term, no compounding error across levels.
- `beam`: level-by-level `choice` over children with beam width K = 3 and geometric-mean path scores, as in TypeSafe's
  hierarchical classification cookbook. Needed only if a tree ever exceeds 255 nodes, and useful as an ablation.

### 4.3 New edit primitive: move instead of remove

`TaxonomyTree` gets `move_node(node_id, new_parent_id)` (reparent with the whole subtree, refusing cycles).
Restructuring becomes a move; nothing is ever lost. "Remove" survives only inside the repair pass as *detach and
re-place*: the node (with its subtree) is lifted out and P2 runs again.

### 4.4 Correctness with a perfect oracle

With a perfect decision oracle, placement (P2) plus sibling adoption (P3) reconstructs the gold tree **exactly for any
insertion order**: the invariant "T_i is the gold taxonomy restricted to the inserted terms" is preserved by every step.
A scratch simulation over 2,000 random gold trees (5–150 nodes, random insertion orders) reproduced every gold tree
exactly. This becomes a unit test with a fake oracle client (section 7). It also means every remaining error in a real
run is a Jev decision error, which the decision log attributes to P2, P3 or P4.

### 4.5 Confidence and the LLM fallback

Three run modes, as a new matrix axis `strategies`:

- `llm_agent`: today's agent, unchanged (baseline).
- `jev`: every decision by Jev; low-probability answers are taken anyway and logged.
- `jev_llm_fallback`: when the chosen option's probability is below `τ_escalate` (start at 0.67, tune on a dev split),
  the configured LLM answers **only that one question** with the same menu (structured output), logged as
  `decided_by = llm`. The escalation rate is the "how much do we still need the LLM" number for the paper.

Thresholds are tuned on a dev split that never overlaps the evaluation records, and are tied to the pinned Jev version.

### 4.6 Reviewer

The LLM reviewer is replaced by the repair pass (P4), one Jev request per pass. The existing reviewer could still run
once at the end as an ablation, but such a run is no longer "decision model only".

### 4.7 Policy: dropped now, LLM policy layer later

For now the Jev runs have no policy (`policy_mode = "none"`), matching the current reproduction setting (`no_policy`).

The later stage, an LLM-driven policy that gives Jev stability, fits this architecture without changing the
controller. Proposed shape, out of scope for the first implementation:

- An LLM writes a short policy from `v0` and `V0` before the first decision, and revises it only at checkpoints (every
  *k* terms, or when several low-probability decisions cluster in one subtree).
- The policy goes into the Jev `state` as a fixed `guidelines` field, so every question is answered under the same
  structural rules. That is where the stability comes from: consistent criteria across decisions, without an LLM in
  the per-term loop.
- After a policy revision, the repair pass (P4) runs once under the new guidelines, which is the decision-model version
  of today's "restructure after a policy update".

### 4.8 Expected cost and time

Per term: 1 request (speculative P3) or 2 (`two_step`). Per case: about `|V0|` requests, plus 1 per repair pass, plus at
most 1 for ordering. For a 150-term case that is about 150–300 requests; at 70–500 ms each, roughly 10 s to 2.5 min of
wall time, single-threaded. Input tokens grow with the tree; a rough upper estimate is 1–2 M tokens per 150-term case,
about $0.04–0.08. These are estimates from vendor figures. The current per-case time and tokens should be taken from an
existing `results.csv` for the comparison.

## 5. Old vs new, element by element

| Current (page 1 of the diagram) | Proposed (page 2) |
|---|---|
| ① Initialise, `before_agent` renders task message | ① Initialise `T0`, build term queue (optional P1 ordering) |
| ② Assemble context `C_i` (system prompt, last *n* messages, task message) | ② Next term; the Jev `state` is rendered from `T_i` only: no system prompt, no history |
| ③ Decide: `π_θ` LLM, `a_i = π_θ(C_i)` | ③ Decide: one Jev request, P2 `choice` + P3 `noul`s |
| ④ Act: `add`, `remove`, `policy`, `view` tools | ④ Apply: `add_child`, `move_node` (deterministic, always valid) |
| Environment `S_i = (T_i, V_i, P_i, M_i)` | `S_i = (T_i, V_i, D_i)` (`P_i` returns with the later policy layer) |
| ⑤ Review gate: reviewer `g_φ`, ≤ *k* rounds | ⑤ Repair pass: P4 over all edges, detach and re-place, ≤ *k* passes |
| — | Escalation: low-probability decision → LLM, logged |

## 6. Setting up Jev

1. Request early access at typesafe.ai and create an API key in the console. Put `TYPESAFE_API_KEY` in the ignored
   `.env` (TIGA already loads `.env` and reads keys only from the environment).
2. No extra dependency: the implementation calls the HTTPS endpoint with `httpx` (already installed through
   LangChain). `typesafe-sdk` (Python ≥ 3.11) could replace it behind the same `DecisionClient` interface.
3. Configure the decision model in TOML, pinned to a version:

   ```toml
   [[decision_models]]
   name = "jev-1.14"
   provider = "typesafe"
   model = "jev-1.14.0"
   base_url = "https://api.typesafe.ai"
   api_key_env = "TYPESAFE_API_KEY"
   timeout_seconds = 30.0
   max_retries = 5

   [decision]
   placement = "flat"          # or "beam"
   adopt_mode = "speculative"  # or "two_step"
   ordering = "given"          # or "generality", "shuffled"
   max_repair_passes = 2
   adopt_threshold = 0.7
   repair_threshold = 0.3
   escalate_threshold = 0.67

   [matrix]
   strategies = ["llm_agent", "jev", "jev_llm_fallback"]
   decision_models = ["jev-1.14"]
   prompt_variants = ["no_policy"]
   reviewer_enabled = [false]
   repetitions = 5
   ```

4. Smoke test: one record with the oracle client (must reproduce gold exactly), then one record against Jev, then a dev
   split to tune `adopt_threshold`, `repair_threshold` and `escalate_threshold`.
5. Question wording is the only quality lever (no adapter). Plan a short wording study on the dev split: parent
   descriptions (name only vs. name and path), `noul` phrasing ("kind of" vs. "subtopic of", matching the benchmarks'
   hypernymy semantics), and structured `instructions` that say what each option does not cover, as the Choice docs
   recommend for similar options.

## 7. What changes in the codebase

New modules (`src/tiga/decision/`):

- `client.py`: `DecisionClient` protocol (`ask(state, questions) -> answers`), `JevClient` (TypeSafe SDK or httpx,
  retries on 429/529, latency, input tokens, model version), `OracleClient` (answers from a gold relation list, for
  tests and smoke runs).
- `questions.py`: renders the Jev `state` and builds P1–P4 question payloads.
- `controller.py`: the induction loop (order, place, adopt, apply, repair), placement variants, escalation, decision
  log, stopping rules.
- `fallback.py`: single-question LLM escalation via structured output on the existing `ModelHandle`.

Changes to existing files:

| File | Change |
|---|---|
| `taxonomy.py` | Add `move_node`, `children`, `parent_of`, `path_to`, `find_by_name`; keep existing tools for the LLM baseline |
| `config.py` | New `DecisionModelConfig` (`[[decision_models]]`, provider `typesafe`), `DecisionConfig` (`[decision]`), matrix axes `strategy` and `decision_models`; validation that Jev strategies name a decision model and that `llm_agent` ignores them |
| `experiments.py` | `ExperimentCase` gains `strategy` and `decision_model`; `RESULT_COLUMNS` gain `strategy`, `decision_model`, `decision_model_version`, `decision_requests`, `decision_input_tokens`, `escalations`, `mean_chosen_probability`; case naming includes strategy |
| `runner.py` | `AgentCaseExecutor` dispatches on `strategy`: existing LangGraph path, or the decision controller; LLM tokens counted only for fallbacks |
| `workspace.py` | Write `decisions.jsonl` next to `taxonomy.md` / `policy.md` |
| `agent/middleware.py` | `TokenUsageAccumulator` (or a sibling `DecisionUsage`) counts Jev requests, tokens, escalations, latency |
| `cli.py` | Summary tables split by strategy, with time and escalation columns; optional `tiga decision-check` that sends one test request |
| `tracking.py` | Log decision metrics and attach `decisions.jsonl` |
| `providers.py` | No change; the fallback reuses `create_chat_model` |
| `configs/` | New `jev.example.toml` |
| `.env.example` | Add `TYPESAFE_API_KEY=` |
| `pyproject.toml` | No change (httpx is already a transitive dependency) |
| `tests/` | `test_taxonomy_tree.py` (move, cycles); new `test_decision_controller.py` (oracle reproduces gold for random orders; flat and beam placement; repair pass; escalation path with a fake client; 429 retry); `test_config.py` (new sections and axes) |
| `readme.md` | Section on running with Jev |

Unchanged: `data/`, `metrics.py`, and the whole LLM agent (it stays as the baseline). The adapter training-data
generator from the first draft is dropped.

## 8. Evaluation plan

Same records and metrics, new `strategies` axis. Report per dataset: edge/ancestor/entity F1, wall time per case, Jev
requests and input tokens per case, escalation rate, LLM tokens. Run `ordering = "shuffled"` with the repetition index
as seed to measure order sensitivity. Also record per-primitive accuracy against the oracle on the dev split, which
shows where Jev loses quality.

An extra ablation `llm_controller` (the same controller with the LLM answering each closed question) separates "faster
decider" from "different procedure". It is cheap, because the fallback already answers single questions.

## 9. Risks

- **Fine semantic distinctions** (WordNet hyponymy) without fine-tuning: Jev may be below a large LLM; the wording
  study and the fallback are the mitigations.
- **Flat choice over 100–150 similar options**: TypeSafe documents the 255 limit but no accuracy curve over option
  count; compare `flat` and `beam` on the dev split.
- **Reproducibility**: closed hosted model; pin `jev-1.14.0`, log the version, and note in the paper that aliases move.
- **Early access and rate limits**: per-minute limits are not documented; the client must back off on 429/529, and the
  full matrix may need throttling.
- **Determinism**: TypeSafe says similar inputs give similar answers, not identical ones; keep repetitions.

## 10. Implementation notes

- Config: `[[decision_models]]` with providers `typesafe` and `oracle` (gold answers, no API key), `[decision]`,
  and matrix axes `strategies` and `decision_models`. Decision strategies run once per decision model (and once per
  LLM for `jev_llm_fallback`) and skip the prompt-variant and reviewer axes.
- `results.csv` adds `strategy`, `decision_model`, `decision_model_version`, `decision_requests`,
  `decision_input_tokens`, `escalations`, `mean_chosen_probability`; `input_tokens` is Jev plus LLM input tokens.
- In the speculative mode, P3 questions are asked for every non-root node; the beam variant sends them with the
  first level request.
- MLflow: decision cases log parameters, metrics and the workspace like agent cases; with `log_traces = true` each
  case is one trace with a `jev.systemone` span per request (exact inputs and answers) and the LLM fallback nested.

## 11. Resolved questions

1. Jev access: Bennet has early access and an API key (2026-12-11).
2. Adopt mode: one request per term (`adopt_mode = "speculative"`) is the default (2026-12-11).
