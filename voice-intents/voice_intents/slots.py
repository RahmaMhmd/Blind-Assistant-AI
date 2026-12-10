from .files import read_json, settings


def load_slots(normalizer):
    spec = read_json(settings()["paths"]["slots"])
    return {
        "clitics": [normalizer(clitic).text for clitic in spec["clitics"]],
        "slots": {
            name: {value: [normalizer(alias).text for alias in aliases] for value, aliases in values.items()}
            for name, values in spec["slots"].items()
        },
    }


def alias_in_token(token, alias, clitics):
    return token == alias or any(token == clitic + alias for clitic in clitics)


def extract(text, names, spec):
    tokens = text.split()
    found = {}
    for name in names:
        for value, aliases in spec["slots"][name].items():
            if any(alias_in_token(token, alias, spec["clitics"]) for token in tokens for alias in aliases):
                found[name] = value
                break
    return found
