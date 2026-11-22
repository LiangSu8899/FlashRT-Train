"""The conversation an environment family holds with the model (PEAR's json-block protocol): the system prompt, a
turn's text, and the action an answer's last fenced json block gives. The same in a simulated episode and on a robot.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any, Optional

JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)  # a fenced json block and its object


class NoAction(ValueError):
    """An answer without a usable action; its message is the reason."""


def system_prompt(template: str, environment: str, instruction: str) -> str:
    section = f"## ENVIRONMENT\n\n{environment}\n\n" if environment else ""
    return template.replace("{environment}", section).replace("{instruction}", instruction)


def turn_text(state: Optional[dict[str, dict[str, float]]], reminder: str) -> str:
    return json.dumps(state) + "\n\n" + reminder


def action_of(text: str, think_end: Optional[str], schema: dict[str, list[str]]) -> dict[str, Any]:
    """The action of an answer: what follows its last ``think_end``, its last json block, checked against the family's
    schema (every quantity of every part a finite number)."""
    answer = text.rpartition(think_end)[2] if think_end else text
    blocks = JSON_BLOCK.findall(answer)
    if not blocks:
        raise NoAction("no ```json block found")
    try:
        action = json.loads(blocks[-1])
    except json.JSONDecodeError as exc:
        raise NoAction(f"the ```json block is not valid JSON ({exc.msg} at line {exc.lineno})") from None
    if not isinstance(action, dict) or set(action) != set(schema):
        raise NoAction(f"the json block must map exactly the parts {', '.join(schema)} to their quantities")
    for part, quantities in action.items():
        if not isinstance(quantities, dict) or set(quantities) != set(schema[part]):
            raise NoAction(f"{part!r} must give exactly its quantities {', '.join(schema[part])}")
        for name, value in quantities.items():
            if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:  # NaN and inf fail the bound
                raise NoAction(f"{part}.{name} must be a finite number")
    return action
