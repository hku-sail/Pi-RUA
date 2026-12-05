from ..evidence import compact


def render(facts):
    return "\n".join(compact({key: row}) for key, row in facts.items())
