"""Download the demo corpus: PostHog's public company handbook (MIT licensed).

It is a real company's internal handbook (people policies, engineering process,
incidents, post-mortems, sales) - ~400 Markdown/MDX files - which makes it a
realistic stand-in for "internal docs". We pin a commit so every run of the eval
sees exactly the same text, and the labelled questions stay valid.

    python scripts/fetch_corpus.py            # -> data/corpus/
"""

from __future__ import annotations

import argparse
import shutil
import subprocess  # nosec B404 - fixed git commands, no user input in a shell
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/PostHog/posthog.com"
COMMIT = "d57506127af928312990e97f2709ef8e4fbcad3f"
SUBDIR = "contents/handbook"


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)  # nosec B603 B607


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("data/corpus"))
    p.add_argument("--commit", default=COMMIT)
    p.add_argument("--force", action="store_true", help="replace an existing corpus")
    args = p.parse_args()

    if args.dest.exists() and any(args.dest.iterdir()):
        if not args.force:
            print(f"{args.dest} already exists (use --force to replace)")
            return 0
        shutil.rmtree(args.dest)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        git("init", "-q", cwd=work)
        git("remote", "add", "origin", REPO, cwd=work)
        git("sparse-checkout", "set", "--no-cone", f"/{SUBDIR}/", "/LICENSE", cwd=work)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", args.commit, cwd=work)
        git("checkout", "-q", "FETCH_HEAD", cwd=work)
        args.dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(work / SUBDIR, args.dest)
        shutil.copy(work / "LICENSE", args.dest / "LICENSE-posthog.txt")

    n = sum(1 for f in args.dest.rglob("*") if f.suffix in {".md", ".mdx"})
    print(f"Fetched {n} handbook files at {args.commit[:10]} into {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
