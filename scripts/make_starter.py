#!/usr/bin/env python3
from __future__ import annotations

"""Create starter variant by copying canonical repo and stubbing 3 TODOs."""

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_NAMES = {
    ".git",
    ".venv",
    ".pytest_cache",
    "__pycache__",
    "node_modules",
    "dist",
}


def _replace_method_block(source: str, method_signature: str, replacement: str) -> str:
    lines = source.splitlines(keepends=True)
    start = None
    for idx, line in enumerate(lines):
        if line.startswith(method_signature):
            start = idx
            break
    if start is None:
        raise RuntimeError(f"Could not find method signature: {method_signature!r}")

    end = start + 1
    while end < len(lines):
        line = lines[end]
        # Stop at next method OR a decorator that belongs to the next method.
        if line.startswith("    def ") or line.startswith("    @"):
            break
        end += 1

    new_lines = lines[:start] + [replacement] + lines[end:]
    return "".join(new_lines)


def _apply_starter_stubs(base_dir: Path) -> None:
    cache_path = base_dir / "backend/app/cache.py"
    service_path = base_dir / "backend/app/service.py"
    frontend_app_path = base_dir / "frontend/src/App.tsx"

    cache_source = cache_path.read_text(encoding="utf-8")
    cache_source = _replace_method_block(
        cache_source,
        "    def _init_redisvl(self) -> None:\n",
        (
            "    def _init_redisvl(self) -> None:\n"
            '        """TODO(student): initialize RedisVL SemanticCache and backend status.\n'
            '\n'
            "        Keep this simple for the workshop:\n"
            "        - initialize RedisVL cache client\n"
            "        - set backend mode/reason\n"
            "        - do not implement vectorizer internals here\n"
            '        """\n'
            "        # Starter-safe fallback so the app boots before TODOs are completed.\n"
            '        self._redis_cache = None\n'
            '        self._vectorizer = None\n'
            '        self._backend_mode = "memory"\n'
            '        self._backend_reason = "TODO(student): implement SemanticCacheAdapter._init_redisvl"\n'
            "        logger.error(self._backend_reason)\n\n"
        ),
    )
    cache_source = _replace_method_block(
        cache_source,
        "    def add_programmatic_entry(\n",
        (
            "    def add_programmatic_entry(\n"
            "        self,\n"
            "        *,\n"
            "        query: str,\n"
            "        response: str,\n"
            "        ttl_seconds: int | None = None,\n"
            "    ) -> bool:\n"
            '        """TODO(student): store a workshop-provided query/response in primary semantic cache."""\n'
            "        _ = (query, response, ttl_seconds)\n"
            '        logger.warning("TODO(student): implement SemanticCacheAdapter.add_programmatic_entry")\n'
            "        # Starter-safe behavior: keep app running in LLM-only mode until TODO is completed.\n"
            "        return False\n\n"
        ),
    )
    cache_source = cache_source.replace(
        (
            "        if not use_user_filter:\n"
            "            if self._redis_cache is None:\n"
            "                raise RuntimeError(\n"
            '                    "Semantic cache is not initialized. Ensure RedisVL cache init is implemented and successful."\n'
            "                )\n"
            "            try:\n"
        ),
        (
            "        if not use_user_filter:\n"
            "            if self._redis_cache is None:\n"
            "                raise RuntimeError(\n"
            '                    "Semantic cache is not initialized. Implement TODO(student): SemanticCacheAdapter._init_redisvl before chatting."\n'
            "                )\n"
            "            try:\n"
        ),
    )
    cache_path.write_text(cache_source, encoding="utf-8")

    service_source = service_path.read_text(encoding="utf-8")
    service_source = _replace_method_block(
        service_source,
        "    def _writeback_after_llm_miss(self, req: DemoRequest, llm_text: str) -> tuple[str, str]:\n",
        (
            "    def _writeback_after_llm_miss(self, req: DemoRequest, llm_text: str) -> tuple[str, str]:\n"
            "        _ = (req, llm_text)\n"
            '        """TODO(student): implement deterministic workshop miss writeback policy."""\n'
            '        logger.warning("TODO(student): implement DemoService._writeback_after_llm_miss")\n'
            '        return "not_written", "TODO(student): implement DemoService._writeback_after_llm_miss"\n\n'
        ),
    )
    service_path.write_text(service_source, encoding="utf-8")

    if frontend_app_path.exists():
        frontend_source = frontend_app_path.read_text(encoding="utf-8")
        frontend_source = frontend_source.replace(
            "const [cacheEnabled, setCacheEnabled] = useState(true)",
            "const [cacheEnabled, setCacheEnabled] = useState(false)",
        )
        frontend_app_path.write_text(frontend_source, encoding="utf-8")


def _make_ignore(source_dir: Path):
    source_resolved = source_dir.resolve()

    def _ignore(path: str, names: list[str]) -> set[str]:
        path_resolved = Path(path).resolve()
        at_root = path_resolved == source_resolved
        ignored: set[str] = set()
        for name in names:
            if name in EXCLUDED_NAMES:
                ignored.add(name)
            if at_root and name == "workshop":
                ignored.add(name)
        return ignored

    return _ignore


def _ignore(path: str, names: list[str]) -> set[str]:
    # Backward-compatible helper used by older callers in this module.
    return _make_ignore(REPO_ROOT)(path, names)


def copy_repo(source_dir: Path, out_dir: Path) -> None:
    ignore = _make_ignore(source_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(source_dir, out_dir, ignore=ignore)


def generate_starter(source_dir: Path, out_dir: Path) -> None:
    copy_repo(source_dir, out_dir)
    _apply_starter_stubs(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate starter workshop version with TODO stubs.")
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT.parent / "semantic-cache-starter"),
        help="Target directory for starter copy.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    generate_starter(REPO_ROOT, out_dir)
    print(f"Starter version generated at: {out_dir}")


if __name__ == "__main__":
    main()
