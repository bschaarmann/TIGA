from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_hex
from typing import TYPE_CHECKING

from langchain.tools import ToolRuntime, tool

if TYPE_CHECKING:
    from tiga.taxonomy import TaxonomyTree


@dataclass(frozen=True)
class RunWorkspace:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def current_dir(self) -> Path:
        return self.root / "current"

    @property
    def policy_md(self) -> str:
        return _read_text(self.current_dir / "policy.md")

    @property
    def taxonomy_md(self) -> str:
        return _read_text(self.current_dir / "taxonomy.md")

    def reset(self) -> None:
        if self.current_dir.exists():
            shutil.rmtree(self.current_dir)
        self.current_dir.mkdir(parents=True)
        _write_text(self.current_dir / "policy.md", "")
        _write_text(self.current_dir / "taxonomy.md", "")

    def write_policy(self, content: str) -> None:
        _write_text(self.current_dir / "policy.md", content)

    def stage(self, taxonomy_md: str) -> None:
        _write_text(self.current_dir / "taxonomy.md", taxonomy_md)

    def write_decisions(self, decisions_jsonl: str) -> None:
        _write_text(self.current_dir / "decisions.jsonl", decisions_jsonl)


@dataclass(frozen=True)
class RunContext:
    run_id: str
    workspace: RunWorkspace
    batch_n: list[str]


@dataclass(frozen=True)
class PolicyUpdateResult:
    success: bool
    message: str
    policy_md: str
    rationale: str


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"run_{timestamp}_{token_hex(4)}"


def reset_workspace(workspace_root: Path | str) -> RunWorkspace:
    workspace = RunWorkspace(Path(workspace_root))
    workspace.reset()
    return workspace


def stage_artifacts(context: RunContext, tree: TaxonomyTree) -> None:
    context.workspace.stage(tree.to_markdown())


@tool
def update_policy(
    new_policy_content: str,
    rationale: str,
    runtime: ToolRuntime[RunContext],
) -> dict[str, object]:
    """Replace the taxonomy policy with a complete revised policy."""
    runtime.context.workspace.write_policy(new_policy_content)
    result = PolicyUpdateResult(
        success=True,
        message="Policy updated successfully.",
        policy_md=new_policy_content,
        rationale=rationale,
    )
    return asdict(result)