"""Bounded typed graphs for S8 learning and editing procedures."""

from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Operation:
    inputs: tuple[str, ...]
    output: str
    low: float = 0
    high: float = 1


OPS = {}
def register(names, inputs, output, low=0, high=1):
    for name in names.split():
        OPS[name] = Operation(tuple(inputs.split()), output, low, high)


register("neutral uncertainty disagreement information", "episode", "evidence")
register("recency surprise interference deficiency", "evidence", "batch")
register("interleave", "batch batch", "batch")
register("augment", "batch", "batch")
register("sgd momentum adaptive", "batch", "gradient", .05, .85)
register("global_scale coordinates protect", "gradient", "gradient", 0, 1)
register("replace accumulate gated", "gradient", "state")
register("neural history uniform", "editor", "logits")
register("favor_structure favor_parameters novelty", "logits", "logits")
register("blend", "logits logits", "logits")
register("greedy mutation explore", "logits", "priority")
register("delta sign credit_rank", "priority", "edits")
MAX_NODES = 9


@dataclass(frozen=True)
class Node:
    op: str
    parents: tuple[int, ...]
    value: float = .5


@dataclass(frozen=True)
class Graph:
    kind: str
    nodes: tuple[Node, ...]
    iterations: int = 2
    reasoning: str = "plain"

    def validate(self):
        signatures = {"learner": ("episode", "state"), "editor": ("editor", "edits")}
        if self.kind not in signatures or not 1 <= len(self.nodes) <= MAX_NODES:
            raise ValueError("Graph kind or size")
        if (type(self.iterations) is not int or not 1 <= self.iterations <= 3
                or self.reasoning not in ("plain", "refine", "branch", "verify")
                or self.kind == "editor" and (self.iterations != 1 or self.reasoning != "plain")):
            raise ValueError("Execution budget")
        source, target = signatures[self.kind]
        types = {-1: source}
        for index, node in enumerate(self.nodes):
            spec = OPS.get(node.op)
            if spec is None or len(node.parents) != len(spec.inputs):
                raise ValueError("Operation or arity")
            if any(type(parent) is not int or parent not in types for parent in node.parents):
                raise ValueError("Non-topological edge")
            if tuple(types[parent] for parent in node.parents) != spec.inputs:
                raise ValueError("Edge type")
            if not math.isfinite(node.value) or not spec.low <= node.value <= spec.high:
                raise ValueError("Parameter outside bounds")
            types[index] = spec.output
        if types[len(self.nodes)-1] != target:
            raise ValueError("Output type")
        return self

    def run(self, source, operation):
        self.validate()
        values = {-1: source}
        for index, node in enumerate(self.nodes):
            values[index] = operation(node.op, node.value, *(values[i] for i in node.parents))
        return values[len(self.nodes)-1]

    def snapshot(self):
        return asdict(self)

    @classmethod
    def restore(cls, card):
        return cls(card["kind"], tuple(Node(n["op"], tuple(n["parents"]), n["value"])
                    for n in card["nodes"]), card["iterations"], card["reasoning"]).validate()


def chain(kind, names, iterations=2):
    return Graph(kind, tuple(Node(name, (i-1,), .35 if name == "sgd" else .5)
                             for i, name in enumerate(names.split())), iterations).validate()


LEARNER = chain("learner", "neutral recency sgd global_scale gated")
EDITOR = chain("editor", "neural greedy delta", 1)
FIXED = chain("editor", "uniform mutation delta", 1)


def valid_edits(graph, parameter_only=False):
    nodes = graph.nodes
    for index, node in enumerate(nodes):
        spec = OPS[node.op]
        low, high = spec.low, spec.high
        for value in sorted({max(low, round(node.value-.15, 8)), min(high, round(node.value+.15, 8))}):
            if value != node.value:
                yield ("parameter", index, value), (*nodes[:index], Node(node.op, node.parents, value), *nodes[index+1:])
        if parameter_only:
            continue
        for name, other in OPS.items():
            if name != node.op and other.inputs == spec.inputs and other.output == spec.output:
                value = float(np.clip(node.value, other.low, other.high))
                yield ("replace", index, name), (*nodes[:index], Node(name, node.parents, value), *nodes[index+1:])
        for slot, parent in enumerate(node.parents):
            for candidate in range(index):
                if candidate != parent and OPS[nodes[candidate].op].output == spec.inputs[slot]:
                    inputs = (*node.parents[:slot], candidate, *node.parents[slot+1:])
                    yield ("rewire", index, slot, candidate), (*nodes[:index], Node(node.op, inputs, node.value), *nodes[index+1:])
        if index < len(nodes)-1 and len(node.parents) == 1 and spec.inputs == (spec.output,):
            parent, = node.parents
            def without(i):
                return i - int(i > index)
            tail = tuple(Node(n.op, tuple(without(parent if j == index else j) for j in n.parents), n.value)
                         for n in nodes[index+1:])
            yield ("delete", index), (*nodes[:index], *tail)
        if index == len(nodes)-1 or len(nodes) == MAX_NODES:
            continue
        for name, definition in OPS.items():
            if definition.output == spec.output and definition.inputs and all(
                    item == spec.output for item in definition.inputs):
                new = index+1
                insert = Node(name, (index,)*len(definition.inputs))
                tail = tuple(Node(n.op, tuple(new if j == index else j+int(j > index) for j in n.parents), n.value)
                             for n in nodes[new:])
                yield ("insert", new, name), (*nodes[:new], insert, *tail)


def menu(graph, parameter_only=False):
    for action, nodes in valid_edits(graph, parameter_only):
        yield action, Graph(graph.kind, nodes, graph.iterations, graph.reasoning).validate()
    if graph.kind == "learner" and not parameter_only:
        for iterations in (1, 2, 3):
            if iterations != graph.iterations:
                yield ("allocate", iterations), Graph(graph.kind, graph.nodes, iterations, graph.reasoning)
        for reasoning in ("plain", "refine", "branch", "verify"):
            if reasoning != graph.reasoning:
                yield ("reason", reasoning), Graph(graph.kind, graph.nodes, graph.iterations, reasoning)


EDIT_TYPES = ("parameter", "replace", "rewire", "delete", "insert", "allocate", "reason")
EDIT_FEATURES = len(EDIT_TYPES)+5


@dataclass
class Editor:
    graph: Graph
    hidden: np.ndarray
    head: np.ndarray
    age: int = 0

    @classmethod
    def initial(cls, seed, graph=EDITOR):
        rng = np.random.default_rng(np.random.SeedSequence([806, seed]))
        return cls(graph, rng.normal(0, .36, (EDIT_FEATURES, 8)), np.zeros(8))

    def snapshot(self):
        return {"graph": self.graph.snapshot(), "hidden": self.hidden.tolist(), "head": self.head.tolist(), "age": self.age}

    def copy(self, graph=None):
        return Editor(graph or self.graph, self.hidden.copy(), self.head.copy(), self.age)

    def features(self, entries, graph, context):
        kinds = np.eye(len(EDIT_TYPES))[[EDIT_TYPES.index(row[0][0]) for row in entries]]
        return np.column_stack((kinds, np.tile([1., *context, graph.kind == "editor",
                                                len(graph.nodes)/MAX_NODES], (len(entries), 1))))

    def choose(self, graph, context, rng, parameter_only=False, rank=0):
        entries = tuple(menu(graph, parameter_only))
        x = self.features(entries, graph, context)
        h = np.tanh(x @ self.hidden)
        jitter = rng.random(len(entries))-.5

        def op(name, value, *args):
            if name == "neural":
                return h @ self.head
            if name == "history":
                return .5*(h @ self.head) + value*(x[:, 1]+x[:, 4])
            if name == "uniform":
                return np.zeros(len(entries))
            if name == "favor_structure":
                return args[0]+value*.12*(1-x[:, 0])
            if name == "favor_parameters":
                return args[0]+value*.12*x[:, 0]
            if name == "novelty":
                return args[0]+value*.12*(x[:, 2]+x[:, 3]+x[:, 4])
            if name == "blend":
                return (1-value)*args[0]+value*args[1]
            if name in ("greedy", "mutation", "explore"):
                weight = {"greedy": .08, "mutation": .8, "explore": .3}[name]
                return args[0]+(.02+value*weight)*jitter
            if name == "delta":
                return args[0]
            if name == "sign":
                return args[0]+.18*value*np.sign(h @ self.head)
            if name == "credit_rank":
                return args[0]+.25*value*np.tanh(3*h @ self.head)
            raise ValueError(name)

        pos = np.argsort(-self.graph.run(x, op), kind="stable")[rank % len(x)]
        return entries[pos], x[pos], len(x)

    def learn(self, rows):
        for x, reward in rows:
            h = np.tanh(x @ self.hidden)
            error = float(np.clip(reward-h @ self.head, -1, 1))
            credit = self.graph.nodes[-1]
            if credit.op == "sign":
                error = float(np.sign(error))*.15
            elif credit.op == "credit_rank":
                error = float(np.tanh(3*error))
            updated = self.head + (.1+.3*credit.value)*error*h/(1+h@h)
            self.hidden += .04*error*np.outer(x, (1-h*h)*self.head)
            self.head = updated
        self.age += 1
