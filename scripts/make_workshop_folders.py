#!/usr/bin/env python3
from __future__ import annotations

"""Generate the student workshop artifact from canonical source."""

import argparse
import shutil
from pathlib import Path

from make_starter import REPO_ROOT, generate_starter

STARTER_APP_PORT = "8010"
STARTER_REDIS_PORT = "6385"
STARTER_REDISINSIGHT_PORT = "5545"


def _strip_section(text: str, start_heading: str, end_heading: str) -> str:
    start = text.find(start_heading)
    end = text.find(end_heading)
    if start == -1 or end == -1 or end <= start:
        return text
    return text[:start] + text[end:]


def _rewrite_starter_ports(starter_dir: Path) -> None:
    """Set non-conflicting default ports for the student starter artifact.

    This avoids collisions when instructor + starter stacks are run side-by-side.
    """
    workshop_up = starter_dir / "workshop_up.sh"
    text = workshop_up.read_text(encoding="utf-8")
    text = text.replace('APP_PORT="${APP_PORT:-8000}"', f'APP_PORT="${{APP_PORT:-{STARTER_APP_PORT}}}"')
    text = text.replace('REDIS_PORT="${REDIS_PORT:-6380}"', f'REDIS_PORT="${{REDIS_PORT:-{STARTER_REDIS_PORT}}}"')
    text = text.replace(
        'REDISINSIGHT_PORT="${REDISINSIGHT_PORT:-5540}"',
        f'REDISINSIGHT_PORT="${{REDISINSIGHT_PORT:-{STARTER_REDISINSIGHT_PORT}}}"',
    )
    workshop_up.write_text(text, encoding="utf-8")

    # Keep starter docs aligned with starter defaults.
    for rel in (
        "README.md",
        "WORKSHOP.md",
        "hands-on-lab/part-1-introduction.md",
        "hands-on-lab/part-2-understanding-the-problem.md",
        "hands-on-lab/part-3-the-solution.md",
        "hands-on-lab/part-4-testing-the-demo.md",
    ):
        path = starter_dir / rel
        if not path.exists():
            continue
        doc = path.read_text(encoding="utf-8")
        doc = doc.replace("http://127.0.0.1:8000", f"http://127.0.0.1:{STARTER_APP_PORT}")
        doc = doc.replace("http://127.0.0.1:5540", f"http://127.0.0.1:{STARTER_REDISINSIGHT_PORT}")
        doc = doc.replace("http://<env-host>:8000/ui", f"http://<env-host>:{STARTER_APP_PORT}/ui")
        doc = doc.replace("APP_PORT=8010 ./workshop_up.sh", f"APP_PORT={STARTER_APP_PORT} ./workshop_up.sh")
        doc = doc.replace(
            "REDIS_PORT=6385 REDISINSIGHT_PORT=5545 ./workshop_up.sh",
            f"REDIS_PORT={STARTER_REDIS_PORT} REDISINSIGHT_PORT={STARTER_REDISINSIGHT_PORT} ./workshop_up.sh",
        )
        if rel == "WORKSHOP.md":
            doc = _strip_section(doc, "## Packaging for Workshop Variants", "## Validation Commands")
        if rel == "README.md":
            doc = doc.replace(
                "- Generate starter TODO version: `python scripts/make_starter.py --output-dir ../semantic-cache-starter`\n",
                "",
            )
            doc = doc.replace(
                "- Generate student workshop folder (`workshop/starter`): `python scripts/make_workshop_folders.py`\n",
                "",
            )
        path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate single student workshop artifact at workshop/starter."
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "workshop"),
        help="Root output directory. Generates <output-root>/starter only.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    starter_dir = output_root / "starter"

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    generate_starter(REPO_ROOT, starter_dir)
    _rewrite_starter_ports(starter_dir)
    (starter_dir / "WORKSHOP_VARIANT.txt").write_text("starter\n", encoding="utf-8")

    print(f"Generated starter workshop folder: {starter_dir}")


if __name__ == "__main__":
    main()
