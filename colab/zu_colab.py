"""Small helpers shared by the Colab notebooks."""
import os
import re
from pathlib import Path

CKPT_RE = re.compile(r"^checkpoint-(\d+)\.pt$")


def latest_checkpoint(exp_dir):
    """Return (step, path) of the newest checkpoint-<N>.pt in exp_dir, or None."""
    exp_dir = Path(exp_dir)
    if not exp_dir.is_dir():
        return None
    found = []
    for p in exp_dir.iterdir():
        m = CKPT_RE.match(p.name)
        if m and p.is_file() and p.stat().st_size > 0:
            found.append((int(m.group(1)), p))
    if not found:
        return None
    return max(found)


def hf_backup(local_path, repo_id, path_in_repo=None, repo_type="model"):
    """Upload one file to a private Hugging Face repo. Token comes from HF_TOKEN.

    Returns a short status string. Never prints the token.
    """
    token = os.environ.get("HF_TOKEN")
    if not token:
        return "SKIPPED: no HF_TOKEN in environment (load it from Colab secrets)"
    if not repo_id or "<" in repo_id:
        return "SKIPPED: HF_REPO is empty or still a placeholder"
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    path_in_repo = path_in_repo or Path(local_path).name
    api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo,
                    repo_id=repo_id, repo_type=repo_type)
    return f"uploaded {Path(local_path).name} -> {repo_id}/{path_in_repo}"
