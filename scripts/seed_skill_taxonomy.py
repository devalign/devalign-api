"""Seed script: populate the skill_relations (knowledge graph) table.

This script is idempotent — it can be run multiple times without creating
duplicate edges.  Run it once after the skills catalog has been populated
(e.g., after running seed_demo_data.py or the normalize pipeline).

Usage:
    python scripts/seed_skill_taxonomy.py

The taxonomy defines two types of upward-inference edges:
- BELONGS_TO:  concrete implementation of a concept (PostgreSQL → SQL).
- REQUIRES:    technology presupposes another (Spring Boot → Java).

Only ALTERNATIVE_TO edges are defined here where they help the UI show
contextually relevant suggestions (React ↔ Vue), but they are NOT used by
the upward inference engine — they are informational only.
"""

import asyncio
import os
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from uuid import UUID

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.ml_engine.domain.entities import Skill, SkillRelationType, SkillStatus
from src.ml_engine.infrastructure.models import SkillRelationModel
from src.ml_engine.infrastructure.skill_repository import SQLSkillRepository
from src.shared.database import AsyncSessionLocal

_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
_EXCLUDED_ALIAS_KEYS = frozenset({"go"})

# ---------------------------------------------------------------------------
# Taxonomy definition
#
# Format: (child_name, parent_name, relation_type)
#
# "child" is the concrete/specific skill found in a CV.
# "parent" is the abstract/generic concept that the child implies.
#
# Child → parent direction is important for BELONGS_TO and REQUIRES:
# if we see the child in a CV, we infer the parent.
# ---------------------------------------------------------------------------
TAXONOMY: list[tuple[str, str, SkillRelationType]] = [
    # ── SQL Databases ───────────────────────────────────────────────────────
    ("PostgreSQL", "SQL", SkillRelationType.BELONGS_TO),
    ("MySQL", "SQL", SkillRelationType.BELONGS_TO),
    ("SQL Server", "SQL", SkillRelationType.BELONGS_TO),
    ("Oracle DB", "SQL", SkillRelationType.BELONGS_TO),
    ("MariaDB", "SQL", SkillRelationType.BELONGS_TO),
    ("SQLite", "SQL", SkillRelationType.BELONGS_TO),
    ("CockroachDB", "SQL", SkillRelationType.BELONGS_TO),
    ("Aurora", "SQL", SkillRelationType.BELONGS_TO),
    ("Snowflake", "SQL", SkillRelationType.BELONGS_TO),
    ("Redshift", "SQL", SkillRelationType.BELONGS_TO),
    ("BigQuery", "SQL", SkillRelationType.BELONGS_TO),
    # ── Java ecosystem ──────────────────────────────────────────────────────
    ("Spring Boot", "Java", SkillRelationType.REQUIRES),
    ("Spring Framework", "Java", SkillRelationType.REQUIRES),
    ("Spring Data JPA", "Java", SkillRelationType.REQUIRES),
    ("Spring Security", "Java", SkillRelationType.REQUIRES),
    ("Hibernate", "Java", SkillRelationType.REQUIRES),
    ("Quarkus", "Java", SkillRelationType.REQUIRES),
    ("Micronaut", "Java", SkillRelationType.REQUIRES),
    ("Maven", "Java", SkillRelationType.REQUIRES),
    ("Gradle", "Java", SkillRelationType.REQUIRES),
    # ── Kotlin ecosystem ────────────────────────────────────────────────────
    ("Kotlin", "Java", SkillRelationType.BELONGS_TO),  # Runs on JVM — implies JVM knowledge
    # ── Python ecosystem ────────────────────────────────────────────────────
    ("Django", "Python", SkillRelationType.REQUIRES),
    ("FastAPI", "Python", SkillRelationType.REQUIRES),
    ("Flask", "Python", SkillRelationType.REQUIRES),
    ("SQLAlchemy", "Python", SkillRelationType.REQUIRES),
    ("Pandas", "Python", SkillRelationType.REQUIRES),
    ("NumPy", "Python", SkillRelationType.REQUIRES),
    ("Pytest", "Python", SkillRelationType.REQUIRES),
    ("Celery", "Python", SkillRelationType.REQUIRES),
    ("Pydantic", "Python", SkillRelationType.REQUIRES),
    ("Alembic", "Python", SkillRelationType.REQUIRES),
    ("scikit-learn", "Python", SkillRelationType.REQUIRES),
    ("TensorFlow", "Python", SkillRelationType.REQUIRES),
    ("PyTorch", "Python", SkillRelationType.REQUIRES),
    # ── JavaScript / TypeScript ecosystem ───────────────────────────────────
    ("React", "JavaScript", SkillRelationType.REQUIRES),
    ("Vue.js", "JavaScript", SkillRelationType.REQUIRES),
    ("Next.js", "JavaScript", SkillRelationType.REQUIRES),
    ("Nuxt.js", "JavaScript", SkillRelationType.REQUIRES),
    ("Svelte", "JavaScript", SkillRelationType.REQUIRES),
    ("Express.js", "JavaScript", SkillRelationType.REQUIRES),
    ("Node.js", "JavaScript", SkillRelationType.REQUIRES),
    ("NestJS", "JavaScript", SkillRelationType.REQUIRES),
    ("Jest", "JavaScript", SkillRelationType.REQUIRES),
    ("Vite", "JavaScript", SkillRelationType.REQUIRES),
    ("Webpack", "JavaScript", SkillRelationType.REQUIRES),
    # TypeScript implies JavaScript (TS is a superset)
    ("TypeScript", "JavaScript", SkillRelationType.BELONGS_TO),
    # TS-specific frameworks
    ("Angular", "TypeScript", SkillRelationType.REQUIRES),
    ("Angular", "JavaScript", SkillRelationType.REQUIRES),
    ("Next.js", "TypeScript", SkillRelationType.REQUIRES),
    ("NestJS", "TypeScript", SkillRelationType.REQUIRES),
    # ── PHP ecosystem ───────────────────────────────────────────────────────
    ("Laravel", "PHP", SkillRelationType.REQUIRES),
    ("Symfony", "PHP", SkillRelationType.REQUIRES),
    ("WordPress", "PHP", SkillRelationType.REQUIRES),
    # ── Ruby ecosystem ──────────────────────────────────────────────────────
    ("Ruby on Rails", "Ruby", SkillRelationType.REQUIRES),
    # ── Go ecosystem ────────────────────────────────────────────────────────
    ("Gin", "Go", SkillRelationType.REQUIRES),
    ("Echo", "Go", SkillRelationType.REQUIRES),
    ("Fiber", "Go", SkillRelationType.REQUIRES),
    # ── .NET / C# ecosystem ─────────────────────────────────────────────────
    ("ASP.NET Core", "C#", SkillRelationType.REQUIRES),
    ("Entity Framework", "C#", SkillRelationType.REQUIRES),
    ("Blazor", "C#", SkillRelationType.REQUIRES),
    ("MAUI", "C#", SkillRelationType.REQUIRES),
    # ── Cloud / Infrastructure ──────────────────────────────────────────────
    ("EKS", "Kubernetes", SkillRelationType.BELONGS_TO),
    ("GKE", "Kubernetes", SkillRelationType.BELONGS_TO),
    ("AKS", "Kubernetes", SkillRelationType.BELONGS_TO),
    ("Helm", "Kubernetes", SkillRelationType.REQUIRES),
    ("Istio", "Kubernetes", SkillRelationType.REQUIRES),
    ("Docker Swarm", "Docker", SkillRelationType.REQUIRES),
    # ── Horizontal alternatives (informational, NOT used for inference) ─────
    ("React", "Vue.js", SkillRelationType.ALTERNATIVE_TO),
    ("Vue.js", "React", SkillRelationType.ALTERNATIVE_TO),
    ("React", "Angular", SkillRelationType.ALTERNATIVE_TO),
    ("Angular", "React", SkillRelationType.ALTERNATIVE_TO),
    ("PostgreSQL", "MySQL", SkillRelationType.ALTERNATIVE_TO),
    ("MySQL", "PostgreSQL", SkillRelationType.ALTERNATIVE_TO),
    ("Django", "FastAPI", SkillRelationType.ALTERNATIVE_TO),
    ("FastAPI", "Django", SkillRelationType.ALTERNATIVE_TO),
]


def _pick_preferred_skill_id(candidates: Sequence[Skill]) -> UUID | None:
    """Select the preferred skill ID, prioritizing canonical status deterministically."""
    valid = [s for s in candidates if s.id is not None]
    if not valid:
        return None
    valid.sort(
        key=lambda s: (
            0 if s.status == SkillStatus.CANONICAL else 1,
            s.name.lower(),
            str(s.id),
        )
    )
    return valid[0].id


def build_skill_name_index(all_skills: Sequence[Skill]) -> dict[str, UUID]:
    """Build a case-insensitive lookup index for taxonomy resolution.

    Resolution priority:
    1. Exact lowercase skill name (canonical preferred).
    2. Parenthetical-stripped skill name, e.g. 'Python (Programming Language)' -> 'python'.
    3. Skill aliases (canonical preferred), excluding ambiguous bare 'go'.
    """
    exact_buckets: dict[str, list[Skill]] = defaultdict(list)
    stripped_buckets: dict[str, list[Skill]] = defaultdict(list)
    alias_buckets: dict[str, list[Skill]] = defaultdict(list)

    for skill in all_skills:
        if not skill.id:
            continue
        exact_key = skill.name.strip().lower()
        exact_buckets[exact_key].append(skill)

        stripped_key = _PAREN_SUFFIX_RE.sub("", skill.name).strip().lower()
        if stripped_key and stripped_key != exact_key:
            stripped_buckets[stripped_key].append(skill)

        for alias in skill.aliases:
            alias_key = alias.strip().lower()
            if not alias_key or alias_key in _EXCLUDED_ALIAS_KEYS:
                continue
            alias_buckets[alias_key].append(skill)

    name_to_id: dict[str, UUID] = {}
    for key, candidates in exact_buckets.items():
        chosen = _pick_preferred_skill_id(candidates)
        if chosen is not None:
            name_to_id[key] = chosen

    for key, candidates in stripped_buckets.items():
        if key not in name_to_id:
            chosen = _pick_preferred_skill_id(candidates)
            if chosen is not None:
                name_to_id[key] = chosen

    for key, candidates in alias_buckets.items():
        if key not in name_to_id:
            chosen = _pick_preferred_skill_id(candidates)
            if chosen is not None:
                name_to_id[key] = chosen

    return name_to_id


def resolve_taxonomy_edges(
    all_skills: Sequence[Skill],
    taxonomy: Sequence[tuple[str, str, SkillRelationType]] = TAXONOMY,
) -> tuple[list[tuple[UUID, UUID, SkillRelationType]], list[str]]:
    """Resolve taxonomy definitions to deduplicated (source_id, target_id, type) triples."""
    name_to_id = build_skill_name_index(all_skills)
    resolved: list[tuple[UUID, UUID, SkillRelationType]] = []
    seen: set[tuple[UUID, UUID, SkillRelationType]] = set()
    skipped: list[str] = []

    for child_name, parent_name, rel_type in taxonomy:
        child_id = name_to_id.get(child_name.strip().lower())
        parent_id = name_to_id.get(parent_name.strip().lower())

        if not child_id or not parent_id:
            missing = []
            if not child_id:
                missing.append(f"child='{child_name}'")
            if not parent_id:
                missing.append(f"parent='{parent_name}'")
            skipped.append(f"  SKIP ({rel_type.value}): {', '.join(missing)} not in catalog")
            continue

        if child_id == parent_id:
            skipped.append(
                f"  SKIP ({rel_type.value}): self-loop '{child_name}' -> '{parent_name}'"
            )
            continue

        triple = (child_id, parent_id, rel_type)
        if triple not in seen:
            seen.add(triple)
            resolved.append(triple)

    return resolved, skipped


async def remove_known_mislinked_edges(
    session: AsyncSession,
    all_skills: Sequence[Skill],
) -> int:
    """Remove mislinked Entity Framework -> C edge when C# (Programming Language) exists."""
    by_exact = {s.name.strip().lower(): s.id for s in all_skills if s.id}
    ef_id = by_exact.get("entity framework")
    c_id = by_exact.get("c (programming language)")
    csharp_id = by_exact.get("c# (programming language)")

    if not (ef_id and c_id and csharp_id):
        return 0

    stmt = delete(SkillRelationModel).where(
        SkillRelationModel.source_skill_id == ef_id,
        SkillRelationModel.target_skill_id == c_id,
        SkillRelationModel.relation_type == SkillRelationType.REQUIRES.value,
    )
    result = await session.execute(stmt)
    return int(getattr(result, "rowcount", 0) or 0)


async def seed_taxonomy() -> None:
    """Resolve skill names to IDs, prune mislinked edges, and insert taxonomy edges."""
    print("Starting skill taxonomy seed...")

    async with AsyncSessionLocal() as session:
        repo = SQLSkillRepository(session)

        all_skills = await repo.get_all_skills()
        if not all_skills:
            print(
                "[WARNING] No skills found in the database. "
                "Run seed_demo_data.py or the normalisation pipeline first."
            )
            return

        print(f"  Loaded {len(all_skills)} skills from catalog.")

        removed = await remove_known_mislinked_edges(session, all_skills)
        if removed:
            print(
                f"  Removed {removed} mislinked edge(s) "
                "(Entity Framework -> C (Programming Language))."
            )

        resolved, skipped = resolve_taxonomy_edges(all_skills, TAXONOMY)

        if skipped:
            print(f"\n  [WARNING] Skipped {len(skipped)} edges (skills not in catalog):")
            for msg in skipped:
                print(msg)

        if not resolved:
            print("\n  No edges could be resolved. Aborting.")
            return

        print(f"\n  Inserting {len(resolved)} edges (skipping existing ones)...")
        await repo.add_relations(resolved)
        await session.commit()
        print(f"Taxonomy seed complete. {len(resolved)} edges processed.")


if __name__ == "__main__":
    asyncio.run(seed_taxonomy())
