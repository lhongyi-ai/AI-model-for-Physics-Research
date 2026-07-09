from __future__ import annotations

import json
import re
from pathlib import Path


DEFAULT_TAXONOMY_PATH = Path("config/mechanism_taxonomy.json")


def load_taxonomy(path: str | Path | None = None) -> dict:
    taxonomy_path = Path(path) if path else DEFAULT_TAXONOMY_PATH
    return json.loads(taxonomy_path.read_text(encoding="utf-8"))


def count_term(text: str, term: str) -> int:
    term = term.lower().strip()
    if not term:
        return 0

    wildcard = term.endswith("*")
    if wildcard:
        term = term[:-1]

    escaped_parts = [re.escape(part) for part in re.split(r"[\s-]+", term) if part]
    if not escaped_parts:
        return 0
    phrase = r"[\s-]+".join(escaped_parts)

    if wildcard:
        pattern = rf"(?<![a-z0-9]){phrase}[a-z0-9_]*"
    else:
        pattern = rf"(?<![a-z0-9]){phrase}(?![a-z0-9])"
    return len(re.findall(pattern, text))


def detect_tags(text: str, taxonomy: dict) -> tuple[list[str], list[str], dict[str, int]]:
    lower = text.lower()
    tag_counts: dict[str, int] = {}
    clusters: set[str] = set()

    for cluster_name, cluster_spec in taxonomy.get("clusters", {}).items():
        for tag_name, terms in cluster_spec.get("tags", {}).items():
            count = 0
            for term in terms:
                count += count_term(lower, term)
            if count:
                full_tag = f"{cluster_name}:{tag_name}"
                tag_counts[full_tag] = count
                clusters.add(cluster_name)

    tags = sorted(tag_counts, key=lambda item: (-tag_counts[item], item))
    return sorted(clusters), tags, tag_counts


def tag_label(tag: str) -> str:
    return tag.split(":", 1)[-1].replace("_", " ")
