"""Unit tests for scripts/seed_skill_taxonomy.py."""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from scripts.seed_skill_taxonomy import (
    remove_known_mislinked_edges,
    resolve_taxonomy_edges,
)

from src.ml_engine.domain.entities import Skill, SkillNature, SkillRelationType, SkillStatus


def _skill(
    name: str,
    *,
    status: SkillStatus = SkillStatus.CANONICAL,
    aliases: list[str] | None = None,
) -> Skill:
    return Skill(
        id=uuid4(),
        name=name,
        status=status,
        nature=SkillNature.TECH,
        normalized_name=name.lower().replace(" ", ""),
        aliases=aliases or [],
    )


def test_resolve_prefers_parenthetical_canonical_over_bad_alias() -> None:
    ef = _skill("Entity Framework")
    c_lang = _skill("C (Programming Language)", aliases=["c#"])
    csharp = _skill("C# (Programming Language)")

    resolved, skipped = resolve_taxonomy_edges(
        [ef, c_lang, csharp],
        taxonomy=[("Entity Framework", "C#", SkillRelationType.REQUIRES)],
    )

    assert skipped == []
    assert resolved == [(ef.id, csharp.id, SkillRelationType.REQUIRES)]


def test_resolve_prefers_canonical_over_pending_review() -> None:
    django_pending = _skill("Django (Web Framework)", status=SkillStatus.PENDING_REVIEW)
    django_canonical = _skill("Django (Web Framework)", status=SkillStatus.CANONICAL)
    python_skill = _skill("Python (Programming Language)")

    resolved, skipped = resolve_taxonomy_edges(
        [django_pending, django_canonical, python_skill],
        taxonomy=[("Django", "Python", SkillRelationType.REQUIRES)],
    )

    assert skipped == []
    assert resolved == [(django_canonical.id, python_skill.id, SkillRelationType.REQUIRES)]


def test_resolve_uses_aliases_but_skips_bare_go_and_self_loops() -> None:
    react = _skill("React.js", aliases=["React"])
    js = _skill("JavaScript (Programming Language)")
    golang_noise = _skill("Golang Tool", aliases=["go"])
    gin = _skill("Gin")
    dup_parent = _skill("DupSkill", aliases=["DupAlias"])

    resolved, skipped = resolve_taxonomy_edges(
        [react, js, golang_noise, gin, dup_parent],
        taxonomy=[
            ("React", "JavaScript", SkillRelationType.REQUIRES),
            ("Gin", "Go", SkillRelationType.REQUIRES),
            ("DupSkill", "DupAlias", SkillRelationType.BELONGS_TO),
        ],
    )

    assert resolved == [(react.id, js.id, SkillRelationType.REQUIRES)]
    assert len(skipped) == 2
    assert any("Go" in msg for msg in skipped)
    assert any("self-loop" in msg for msg in skipped)


@pytest.mark.asyncio
async def test_remove_known_mislinked_edges_deletes_ef_to_c_only_when_csharp_present() -> None:
    ef = _skill("Entity Framework")
    c_lang = _skill("C (Programming Language)")
    csharp = _skill("C# (Programming Language)")

    mock_result = MagicMock()
    mock_result.rowcount = 1
    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=mock_result)

    removed = await remove_known_mislinked_edges(mock_session, [ef, c_lang, csharp])
    assert removed == 1
    mock_session.execute.assert_awaited_once()

    mock_session_no_cs = AsyncMock()
    removed_no_cs = await remove_known_mislinked_edges(mock_session_no_cs, [ef, c_lang])
    assert removed_no_cs == 0
    mock_session_no_cs.execute.assert_not_awaited()
