"""Keep the donor action fixed except for the two port indices."""
from itertools import islice

import bricknet
from bricknet.graph import _part_info
from bricknet.tree import id2i, parse_node


def binding_signature(command):
    fields = command.split()
    if fields[0] in {"stud", "axle"}:
        return (fields[0], fields[1], fields[3], *fields[5:])
    return (*fields[:3], *fields[5:])


def receiving_port(command, host_id):
    fields = command.split()
    if fields[0] in {"stud", "axle"}:
        key = fields[1], None, id2i(fields[2])
    else:
        key = str(id2i(fields[1])), fields[2], id2i(fields[3])
    return _part_info(host_id).flat_of[key]


def bind_action(action, state, candidates=None):
    if candidates is None:
        return action, 0
    declaration, edge = action.splitlines()
    host_label, saved = edge.split(" ", 1)
    host = id2i(host_label)
    host_id = state.graph.part_ids[host]
    target = parse_node(declaration, bricknet.load_catalog()).part_id
    used = {int(e[side + "_conn"]) for e in state.graph.edges
            for side in ("a", "b") if int(e[side]) == host}
    signature = binding_signature(saved)
    examined = 0
    for command in islice(candidates(host_id, target, True), 1024):
        examined += 1
        if binding_signature(command) == signature and receiving_port(command, host_id) not in used:
            return f"{declaration}\n{host_label} {command}\n", examined
    return None, examined
