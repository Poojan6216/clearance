"""Resolving pinned model snapshots from the Hugging Face cache (Phase 3.4).

Every local model Clearance loads is named by a hub repository and, once pinned, a commit hash.
``resolve_snapshot`` returns the local directory for that exact snapshot, downloading it once if
it is not cached, and refuses a cached snapshot at a different commit. Keys are never involved:
the models used here are public, and a private repository would need ``HF_TOKEN`` in the
environment, read by ``huggingface_hub`` itself and never by Clearance (Hard Rule 10).
"""

from __future__ import annotations

from pathlib import Path

from clearance.errors import ClearanceError

LOCAL_EXTRA_HINT = (
    "install the local extra: `uv sync --extra local` (or `pip install 'clearance-gate[local]'`)"
)


class InferenceError(ClearanceError):
    """A model could not be loaded or run as configured."""


def resolve_snapshot(repo_id: str, revision: str | None) -> tuple[Path, str]:
    """(local path, commit hash) of the pinned snapshot, fetching it once if it is not cached."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise InferenceError(f"huggingface_hub is not installed; {LOCAL_EXTRA_HINT}") from exc
    try:
        path = Path(snapshot_download(repo_id, revision=revision))
    except Exception as exc:  # the hub raises many types; the message is what matters
        pin = f"@{revision}" if revision else ""
        raise InferenceError(
            f"could not fetch model {repo_id}{pin} from the Hugging Face hub: {exc}"
        ) from exc
    commit = path.name
    if revision is not None and not commit.startswith(revision):
        raise InferenceError(
            f"model {repo_id}: the cached snapshot is commit {commit}, not the pinned {revision}"
        )
    return path, commit
