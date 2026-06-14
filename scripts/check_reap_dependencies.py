#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_REAP_PYPROJECT_URL = (
    "https://raw.githubusercontent.com/CerebrasResearch/reap/main/pyproject.toml"
)

EXPECTED_SPEC_DIFFERENCES = {
    "torch": "Python 3.13 uses torch==2.8.0 for vllm==0.10.2 compatibility",
    "transformers": "this release pins transformers==5.0.0",
    "vllm": "Python 3.13 uses vllm==0.10.2 because vllm==0.10.0 is <3.13",
}


def dependency_name(requirement: str) -> str:
    # Good enough for dependency coverage checks and independent of packaging.
    match = re.match(r"\s*([A-Za-z0-9_.-]+)", requirement)
    if not match:
        raise ValueError(f"Could not parse dependency name from {requirement!r}")
    return match.group(1).replace("_", "-").lower()


def read_toml_from_url(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as response:
        return tomllib.loads(response.read().decode())


def read_local_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def collect_local_requirements(project: dict) -> dict[str, list[str]]:
    requirements: dict[str, list[str]] = {}
    for requirement in project.get("dependencies", []):
        specs = requirements.setdefault(dependency_name(requirement), [])
        if requirement not in specs:
            specs.append(requirement)
    for extra_requirements in project.get("optional-dependencies", {}).values():
        for requirement in extra_requirements:
            specs = requirements.setdefault(dependency_name(requirement), [])
            if requirement not in specs:
                specs.append(requirement)
    return requirements


def collect_upstream_requirements(project: dict) -> dict[str, str]:
    return {
        dependency_name(requirement): requirement
        for requirement in project.get("dependencies", [])
    }


def compare_dependencies(local_pyproject: Path, upstream_url: str) -> int:
    local_data = read_local_toml(local_pyproject)
    upstream_data = read_toml_from_url(upstream_url)

    local_requirements = collect_local_requirements(local_data["project"])
    upstream_requirements = collect_upstream_requirements(upstream_data["project"])

    missing = sorted(set(upstream_requirements) - set(local_requirements))
    changed = []
    for name, upstream_requirement in sorted(upstream_requirements.items()):
        local_specs = local_requirements.get(name)
        if not local_specs:
            continue
        if upstream_requirement not in local_specs:
            changed.append((name, upstream_requirement, local_specs))

    if not missing and not changed:
        print("REAP dependency check: local dependencies match upstream names/specs.")
        return 0

    print("REAP dependency check:")
    if missing:
        print("  Missing upstream dependency names:")
        for name in missing:
            print(f"    - {upstream_requirements[name]}")

    expected = []
    unexpected = []
    for item in changed:
        if item[0] in EXPECTED_SPEC_DIFFERENCES:
            expected.append(item)
        else:
            unexpected.append(item)

    if expected:
        print("  Expected local spec differences:")
        for name, upstream_requirement, local_specs in expected:
            print(f"    - {name}: upstream {upstream_requirement!r}")
            print(f"      local: {', '.join(repr(spec) for spec in local_specs)}")
            print(f"      reason: {EXPECTED_SPEC_DIFFERENCES[name]}")

    if unexpected:
        print("  Other local spec differences:")
        for name, upstream_requirement, local_specs in unexpected:
            print(f"    - {name}: upstream {upstream_requirement!r}")
            print(f"      local: {', '.join(repr(spec) for spec in local_specs)}")

    return 1 if missing or unexpected else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local",
        type=Path,
        default=Path("pyproject.toml"),
        help="Local pyproject.toml path.",
    )
    parser.add_argument(
        "--upstream-url",
        default=DEFAULT_REAP_PYPROJECT_URL,
        help="Upstream REAP pyproject.toml URL.",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Print warnings without failing the caller.",
    )
    args = parser.parse_args()

    try:
        exit_code = compare_dependencies(args.local, args.upstream_url)
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        print(f"REAP dependency check skipped: {exc}", file=sys.stderr)
        exit_code = 0 if args.warn_only else 1

    if args.warn_only:
        raise SystemExit(0)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
