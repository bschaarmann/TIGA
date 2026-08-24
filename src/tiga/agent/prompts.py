from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tiga.config import PromptVariant
from tiga.taxonomy import TaxonomyTree
from tiga.workspace import RunContext

SYSTEM_PROMPT = """You are a Taxonomy Creation Agent. Your task is to organize terms into a hierarchical taxonomy structure.

# Your Role
You receive a batch of terms and must integrate them into an existing taxonomy. You also create and maintain a policy document that captures your principles how the taxonomy is defined. Always add or remove parts of the policy after adding a category to the tree based on a reason that was not yet reflected in the policy.

# Core Rules
1. **Completeness**: Every term in the batch MUST appear in the taxonomy
2. **No Duplicates**: Each term may appear exactly once in the taxonomy
3. **No Hallucination**: You may ONLY use terms from the allowed set
4. **Structure**: Use the given tools to modify the taxonomy structure, you cannot directly edit the markdown. All changes must be made through the provided tools.

# Policy Management
You are responsible for creating and maintaining the policy document. The policy is YOUR free-form guideline.
Update the policy as you learn and refine your approach. Use `update_policy` whenever you discover new principles.
If you have updated a policy, change the whole structure of the taxonomy in the next run by removing categories if they no longer fit to the policy - the policy is your new guidelines.
Reflect and think long about how to set up the taxonomy. These are not only structural guidelines, but also contentwise. E.g. all sorts of explosion go under the explosion category in the tree.

# Workflow
1. Understand the current policy (if any), taxonomy, and batch from context
2. Review or create policy guidelines based on what you learn
3. For each term in the batch:
   - Find the appropriate place in the taxonomy hierarchy and add it using the tools
4. Update policy if you've built up the taxonomy due to specific reasons. The reasons should be reflected in the policy. If the policy is no longer valid because you gain new knowledge, update the policy completely. Also remove categories if they no longer fit the new policy.

# Important Notes
- Update policy proactively as you discover patterns
- Always use the tools to change the taxonomy
- Never call tools in parallel, but you may call them sequentially
- Only use the given batch categories to build the tree; do not invent categories
- If incoming categories require a new structure, use the remove and add tools to change the tree

# Examples

Categories: fragmentation; backblast; bomb blast; airburst; backfire; blowback; nuclear explosion; big bang; explosion; inflation; blast
Tree Relationships: airburst is a subtopic of explosion; blowback is a subtopic of explosion; big bang is a subtopic of explosion; inflation is a subtopic of explosion; blast is a subtopic of explosion; backfire is a subtopic of explosion; fragmentation is a subtopic of explosion; backblast is a subtopic of blowback; bomb blast is a subtopic of blast; nuclear explosion is a subtopic of bomb blast

Categories: lunacy; irrationality; dementia; alcoholic dementia; Pick's disease; derangement; craziness; presenile dementia; senile dementia; insanity; Alzheimer's disease
Tree Relationships: irrationality is a subtopic of insanity; dementia is a subtopic of insanity; craziness is a subtopic of insanity; derangement is a subtopic of insanity; lunacy is a subtopic of insanity; presenile dementia is a subtopic of dementia; alcoholic dementia is a subtopic of dementia; senile dementia is a subtopic of dementia; Alzheimer's disease is a subtopic of presenile dementia; Pick's disease is a subtopic of presenile dementia

Categories: bore; semidiameter; circumference; length; diameter; coextension; extension; radius of curvature; windage; shortness; longness; radius; elongation
Tree Relationships: shortness is a subtopic of length; circumference is a subtopic of length; diameter is a subtopic of length; radius is a subtopic of length; longness is a subtopic of length; bore is a subtopic of diameter; windage is a subtopic of diameter; radius of curvature is a subtopic of radius; semidiameter is a subtopic of radius; extension is a subtopic of longness; elongation is a subtopic of longness; coextension is a subtopic of extension

Categories: national insurance; primary health care; dole; unemployment compensation; survivors insurance; old-age insurance; relief; Medicare; Medicaid; social welfare; health care; social insurance; disability insurance; supplementary benefit; Social Security
Tree Relationships: social insurance is a subtopic of social welfare; relief is a subtopic of social welfare; dole is a subtopic of social welfare; national insurance is a subtopic of social insurance; health care is a subtopic of social insurance; Social Security is a subtopic of social insurance; supplementary benefit is a subtopic of social insurance; disability insurance is a subtopic of social insurance; unemployment compensation is a subtopic of social insurance; primary health care is a subtopic of health care; Medicare is a subtopic of health care; Medicaid is a subtopic of health care; survivors insurance is a subtopic of Social Security; old-age insurance is a subtopic of Social Security

Categories: armet; roundel; heaume; helmet; cuisse; beaver; rerebrace; cubitiere; morion; greave; visor; knee piece; backplate; armor plate; vambrace; pallette; plastron; tuille; casquet; basinet; sallet; epauliere; tasset; cannon; brassard; pickelhaube; gorget; nosepiece; breastplate; solleret; skirt of tasses; casque; fauld; chanfron
Tree Relationships: pallette is a subtopic of armor plate; fauld is a subtopic of armor plate; gorget is a subtopic of armor plate; cubitiere is a subtopic of armor plate; epauliere is a subtopic of armor plate; knee piece is a subtopic of armor plate; cannon is a subtopic of armor plate; brassard is a subtopic of armor plate; tasset is a subtopic of armor plate; backplate is a subtopic of armor plate; breastplate is a subtopic of armor plate; nosepiece is a subtopic of armor plate; cuisse is a subtopic of armor plate; beaver is a subtopic of armor plate; skirt of tasses is a subtopic of armor plate; greave is a subtopic of armor plate; solleret is a subtopic of armor plate; roundel is a subtopic of armor plate; helmet is a subtopic of armor plate; tuille is a subtopic of armor plate; chanfron is a subtopic of armor plate; visor is a subtopic of armor plate; rerebrace is a subtopic of cannon; vambrace is a subtopic of cannon; plastron is a subtopic of breastplate; morion is a subtopic of helmet; armet is a subtopic of helmet; heaume is a subtopic of helmet; casque is a subtopic of helmet; basinet is a subtopic of helmet; pickelhaube is a subtopic of helmet; sallet is a subtopic of helmet; casquet is a subtopic of casque

Begin by analyzing the provided context and batch terms."""

SYSTEM_PROMPT_NO_POLICY = """You are a Taxonomy Creation Agent. Your task is to organize terms into a hierarchical taxonomy structure.

# Your Role
You receive a batch of terms and must integrate them into an existing taxonomy.

# Core Rules
1. **Completeness**: Every term in the batch MUST appear in the taxonomy
2. **No Duplicates**: Each term may appear exactly once in the taxonomy
3. **No Hallucination**: You may ONLY use terms from the allowed set
4. **Structure**: Use the given tools to modify the taxonomy structure; all changes must be made through the provided tools.

# Workflow
1. Understand the current taxonomy and batch from context
2. For each term in the batch, find the appropriate place and add it using the tools
3. If the existing structure no longer fits, use the remove and add tools to change it

# Important Notes
- Always use the tools to change the taxonomy
- Never call tools in parallel, but you may call them sequentially
- Only use the given batch categories; do not invent categories

Begin by analyzing the provided context and batch terms."""

TASK_MESSAGE_TEMPLATE = """# Task

Process the following batch of {{batch_size}} terms and integrate them into the taxonomy.

## Batch Terms
{{batch_terms}}

## Current Taxonomy
{{taxonomy}}

## Current Policy Guidelines
{{policy}}

## Tool Usage History
{{tool_history}}

## Instructions
1. Analyze each term
2. Use the provided tools to modify the taxonomy as needed
3. Follow the policy guidelines when making changes to the taxonomy
4. If the policy needs updates, call `update_policy` with the complete updated policy text
5. Ensure all new and old items are correctly placed in the taxonomy and the policy remains consistent
"""

TASK_MESSAGE_NO_TOOL_HISTORY = """# Task

Process the following batch of {{batch_size}} terms and integrate them into the taxonomy.

## Batch Terms
{{batch_terms}}

## Current Taxonomy
{{taxonomy}}

## Current Policy Guidelines
{{policy}}

## Instructions
1. Analyze each term
2. Use the provided tools to modify the taxonomy as needed
3. Follow the policy guidelines when making changes to the taxonomy
4. If the policy needs updates, call `update_policy` with the complete updated policy text
5. Ensure all new and old items are correctly placed in the taxonomy and the policy remains consistent
"""

TASK_MESSAGE_NO_POLICY = """# Task

Process the following batch of {{batch_size}} terms and integrate them into the taxonomy.

## Batch Terms
{{batch_terms}}

## Current Taxonomy
{{taxonomy}}

## Tool Usage History
{{tool_history}}

## Instructions
1. Analyze each term
2. Use the provided tools to modify the taxonomy as needed
3. Ensure all new and old items are correctly placed in the taxonomy
"""

REVIEWER_SYSTEM_PROMPT = """You are an expert reviewer for taxonomy management tasks.
Your role is to review the agent's proposed changes to the taxonomy and policy,
ensuring they are consistent with the provided batch of terms,
the current taxonomy structure, and the policy guidelines.

If the taxonomy is not built correctly according to the batch and policy,
or if the policy is not updated to reflect necessary rules,
provide detailed feedback on what is incorrect and what needs to change.

Use `remove_category` to remove any incorrectly added categories from the taxonomy.
Return only the review decision in structured form with:
- needs_revision: true when changes are required, false when everything is correct
- feedback: plain text explanation for the main agent
"""

REVIEWER_SYSTEM_NO_POLICY = """You are an expert reviewer for taxonomy management tasks.
Your role is to review the agent's proposed changes to the taxonomy,
ensuring they are consistent with the provided batch of terms and the current taxonomy structure.

If the taxonomy is not built correctly according to the batch,
provide detailed feedback on what is incorrect and what needs to change.

Use `remove_category` to remove any incorrectly added categories from the taxonomy.
Return only the review decision in structured form with:
- needs_revision: true when changes are required, false when everything is correct
- feedback: plain text explanation for the main agent
"""

REVIEWER_STATE_PROMPT = """## Batch Terms
{{batch_terms}}

## Tool History with rationales
{{tool_history}}

## Current Taxonomy
{{taxonomy}}

## Current Policy Guidelines
{{policy}}"""

REVIEWER_STATE_NO_TOOL_HISTORY = """## Batch Terms
{{batch_terms}}

## Current Taxonomy
{{taxonomy}}

## Current Policy Guidelines
{{policy}}"""

REVIEWER_STATE_NO_POLICY = """## Batch Terms
{{batch_terms}}

## Tool History with rationales
{{tool_history}}

## Current Taxonomy
{{taxonomy}}"""


def _without_examples(system_prompt: str) -> str:
    prefix = system_prompt.split("\n# Examples\n", 1)[0].rstrip()
    return f"{prefix}\n\nBegin by analyzing the provided context and batch terms."


def _with_baseline_examples(system_prompt: str) -> str:
    prefix = system_prompt.rsplit(
        "\n\nBegin by analyzing the provided context and batch terms.", 1
    )[0]
    examples = SYSTEM_PROMPT.split("\n# Examples\n", 1)[1]
    return f"{prefix}\n\n# Examples\n{examples}"


@dataclass(frozen=True)
class PromptExperimentConfig:
    variant: PromptVariant
    system_prompt: str
    task_prompt: str
    reviewer_system_prompt: str
    reviewer_state_prompt: str
    include_tool_history: bool = True
    include_policy: bool = True
    enable_policy_tool: bool = True

    @classmethod
    def from_variant(cls, variant: PromptVariant) -> PromptExperimentConfig:
        return _VARIANTS[variant]

    @staticmethod
    def render(template: str, **variables: Any) -> str:
        rendered = template
        for key, value in variables.items():
            rendered = rendered.replace("{{" + key + "}}", str(value))
        return rendered


def format_tool_history(tool_history: list[Any] | None = None) -> str:
    return "\n".join(
        f"- {message.name}: {message.content}" for message in tool_history or []
    )


def build_task_message(
    context: RunContext,
    tree: TaxonomyTree,
    prompt_config: PromptExperimentConfig,
    tool_history: list[Any] | None = None,
    batch: list[str] | None = None,
) -> str:
    terms = context.batch_n if batch is None else batch
    return prompt_config.render(
        prompt_config.task_prompt,
        batch_size=len(terms),
        batch_terms="\n".join(f"- {term}" for term in terms),
        taxonomy=tree.to_markdown(),
        policy=context.workspace.policy_md if prompt_config.include_policy else "",
        tool_history=(
            format_tool_history(tool_history)
            if prompt_config.include_tool_history
            else ""
        ),
    )


_BASELINE = PromptExperimentConfig(
    variant="baseline",
    system_prompt=SYSTEM_PROMPT,
    task_prompt=TASK_MESSAGE_TEMPLATE,
    reviewer_system_prompt=REVIEWER_SYSTEM_PROMPT,
    reviewer_state_prompt=REVIEWER_STATE_PROMPT,
)

_VARIANTS: dict[PromptVariant, PromptExperimentConfig] = {
    "baseline": _BASELINE,
    "no_few_shot": PromptExperimentConfig(
        variant="no_few_shot",
        system_prompt=_without_examples(SYSTEM_PROMPT),
        task_prompt=TASK_MESSAGE_TEMPLATE,
        reviewer_system_prompt=REVIEWER_SYSTEM_PROMPT,
        reviewer_state_prompt=REVIEWER_STATE_PROMPT,
    ),
    "no_tool_history": PromptExperimentConfig(
        variant="no_tool_history",
        system_prompt=SYSTEM_PROMPT,
        task_prompt=TASK_MESSAGE_NO_TOOL_HISTORY,
        reviewer_system_prompt=REVIEWER_SYSTEM_PROMPT,
        reviewer_state_prompt=REVIEWER_STATE_NO_TOOL_HISTORY,
        include_tool_history=False,
    ),
    "no_policy": PromptExperimentConfig(
        variant="no_policy",
        system_prompt=_with_baseline_examples(SYSTEM_PROMPT_NO_POLICY),
        task_prompt=TASK_MESSAGE_NO_POLICY,
        reviewer_system_prompt=REVIEWER_SYSTEM_NO_POLICY,
        reviewer_state_prompt=REVIEWER_STATE_NO_POLICY,
        include_policy=False,
        enable_policy_tool=False,
    ),
}