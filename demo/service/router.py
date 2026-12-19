"""
Configurable routing node for the live demo.

A visitor's agent blueprint (name, role, route definitions, instructions) is
rendered into a system prompt and parsed back into a route label. The same
node factory works for every preset and custom blueprint.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator


class RouteDef(BaseModel):
    id: str = Field(..., pattern=r"^[a-z][a-z0-9_]{0,23}$")
    description: str = Field(default="", max_length=120)

    @field_validator("description")
    @classmethod
    def _strip_description(cls, value: str) -> str:
        return value.strip()


class AgentBlueprint(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    role: str = Field(default="", max_length=160)
    routes: list[RouteDef] = Field(..., min_length=2, max_length=6)
    instructions: str = Field(..., min_length=10, max_length=2000)

    @field_validator("name", "role", "instructions")
    @classmethod
    def _strip_text(cls, value: str, info) -> str:
        cleaned = value.strip()
        if info.field_name == "name" and not cleaned:
            raise ValueError("name cannot be blank")
        if info.field_name == "instructions" and len(cleaned) < 10:
            raise ValueError("instructions must be at least 10 characters")
        return cleaned

    @field_validator("routes")
    @classmethod
    def _unique_route_ids(cls, routes: list[RouteDef]) -> list[RouteDef]:
        seen: set[str] = set()
        for route in routes:
            if route.id in seen:
                raise ValueError(f"duplicate route id: {route.id}")
            seen.add(route.id)
        return routes


def build_system_prompt(blueprint: AgentBlueprint) -> str:
    """Render the blueprint into a system prompt with an explicit route rule."""
    lines: list[str] = []
    role = blueprint.role.strip()
    if role:
        lines.append(f"You are {role}.")
        lines.append("")
    lines.append(blueprint.instructions.strip())
    lines.append("")
    lines.append("Choose exactly ONE route:")
    for route in blueprint.routes:
        desc = route.description.strip()
        if desc:
            lines.append(f"- {route.id}: {desc}")
        else:
            lines.append(f"- {route.id}")
    route_ids = ", ".join(route.id for route in blueprint.routes)
    lines.append("")
    lines.append(
        "Reply with ONLY the route id, in lowercase, and nothing else. "
        f"Valid routes: {route_ids}."
    )
    return "\n".join(lines)


def parse_route(text: str, route_ids: Sequence[str]) -> str:
    """Extract a route label from the model reply; unknown when none matches."""
    if not text:
        return "unknown"
    allowed = set(route_ids)
    for token in re.findall(r"[a-z][a-z0-9_]*", str(text).lower()):
        if token in allowed:
            return token
    return "unknown"


def make_router_node(
    llm: Any,
    blueprint: AgentBlueprint,
    *,
    input_key: str = "message",
    route_key: str = "route",
):
    """Build the node_fn the analyser re-runs on each variant."""
    system_prompt = build_system_prompt(blueprint)
    route_ids = [route.id for route in blueprint.routes]

    async def node_fn(state: dict[str, Any]) -> dict[str, Any]:
        message = str(state.get(input_key, ""))
        response = await llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=message)]
        )
        route = parse_route(getattr(response, "content", "") or "", route_ids)
        return {**state, route_key: route}

    return node_fn
