"""the exact shape of the answer for the scene request only

it has no spaces because that is faster and with it the model missed fewer
dangers in the trial photos. this shape must never be a server option because
it made the same model read pages badly
"""

from .reply import MAX_DANGERS, MAX_HAZARDS, MAX_THINGS, STATUSES

MAX_NAME_CHARS = 24
ITEM = r'"[\"" name "\"," number "," number "]"'
NUMBER = '"1000" | "0" | [1-9] [0-9]{0,2}'


def _one_of(words: tuple[str, ...] | list[str]) -> str:
    return " | ".join(f'"{word}"' for word in words)


def _up_to(count: int) -> str:
    """the list can be empty and never has more than count items"""
    return f'"[]" | "[" item ("," item){{0,{count - 1}}} "]"'


def scene_grammar(places: list[str]) -> str:
    rules = {
        "root": (
            r'"{\"status\":\"" status "\",\"place\":\"" place '
            r'"\",\"hazards\":" hazards ",\"things\":" things "}"'
        ),
        "status": _one_of(STATUSES),
        "place": _one_of(places),
        "hazards": _up_to(MAX_HAZARDS),
        "things": _up_to(MAX_THINGS),
        "item": ITEM,
        "name": f"[A-Za-z -]{{0,{MAX_NAME_CHARS}}}",
        "number": NUMBER,
    }

    return _join(rules)


def danger_grammar(dangers: list[str]) -> str:
    return _join(
        {
            "root": _up_to(MAX_DANGERS),
            "item": ITEM,
            "name": _one_of(dangers),
            "number": NUMBER,
        }
    )


def _join(rules: dict[str, str]) -> str:
    return "\n".join(f"{name} ::= {rule}" for name, rule in rules.items())
