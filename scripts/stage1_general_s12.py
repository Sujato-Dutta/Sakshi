"""S12 neural actor interface backed by the existing semantic Witness."""
import numpy as np
import torch

from sakshi.general import SLOTS
from stage1_general_packets import record


def evidence_packets(packets, facts, atoms, as_of):
    records = [(*record("fact", item, [value / 6, (as_of - clock) / 50]), True)
               for item, (clock, value) in sorted(facts.items()) if clock <= as_of]
    records.extend((*record("operator", source, [target / 6], operator), True)
                   for operator, ap in sorted(atoms.items()) for source, target in sorted(ap.items()))
    return [packets.event([records[i:i + 128]], "s12_evidence") for i in range(0, len(records), 128)]


def propose(model, adapter, packets, facts, atoms, time, rows, contract):
    features = [contract.features(rows, np.full(len(rows), value)) for value in range(7)]
    return predict_packet(model, adapter, packets, facts, atoms, time, rows, features)


def predict_packet(model, adapter, packets, facts, atoms, time, rows, features):
    state = None
    for packet in evidence_packets(packets, facts, atoms, time):
        state = model(packet, "s12", state, adapter=adapter, unpadded=True).state
    if state is not None:
        state = state.expand(len(rows), -1, -1)
    lanes = []
    for i, instruction in enumerate(rows):
        row = [(*record("instruction", 0, np.asarray(instruction) / 12), True)]
        row.extend((*record("token", candidate, column[i], candidate), False)
                   for candidate, column in enumerate(features))
        lanes.append(row)
    request = packets.event(lanes, "s12_request")
    decoded = model(request, "s12", state, adapter=adapter, unpadded=True)
    candidates = list(range(SLOTS + 1, SLOTS + 8))
    logits, _ = model.score(decoded, [SLOTS], candidates)
    assent = adapter.assent(decoded.contextual[:, candidates])[:, :, 0]
    return logits[:, 0], assent


@torch.no_grad()
def adjudicate(model, adapter, packets, witness, knowledge, time, rows, contract):
    from s6_counterfactual import execution_bits, prepare_panel

    facts, atoms, conflicts = knowledge.evidence(time)
    scores, assent = propose(model, adapter, packets, facts, atoms, time, rows, contract)
    chosen = scores.argmax(-1)
    bids = assent.gather(1, chosen[:, None])[:, 0] >= 0
    proposals = (2 * chosen + bids).cpu().numpy()
    panel = prepare_panel(witness, contract, rows, facts, atoms, time)
    executable = execution_bits(panel, proposals)
    conflicted_facts = {key[1] for key in conflicts if key[0] == "fact"}
    conflicted_ops = {key[1] for key in conflicts if key[0] == "op"}
    conflicts_in_row = np.asarray([row[3] in conflicted_facts or any(op in conflicted_ops for op in row[4:])
                                   for row in rows], dtype=bool)
    return proposals, executable & ~conflicts_in_row, panel
