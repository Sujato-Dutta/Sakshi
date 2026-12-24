"""Executable bounded procedures and a typed constructor in the same language."""
from collections import Counter
from dataclasses import dataclass,field
import json
import math


MAX_DEPTH=20
MAX_NODES=64
MAX_WORK=128
ALPHABET=7
NIL=("arg","x")


@dataclass(frozen=True)
class Type:
    args: tuple
    output: str


OPS={
    "row":Type(("token",),"token"),
    "even":Type(("token",),"bool"),
    "if":Type(("bool","token","token"),"token"),
    "compose":Type(("token","token"),"token"),
    "loop":Type(("token","token"),"token"),
    "call":Type(("token",),"token"),
    "add":Type(("score","score"),"score"),
    "mul":Type(("score","score"),"score"),
    "less":Type(("score","score"),"bool"),
    "choose":Type(("bool","score","score"),"score"),
    "choose_program":Type(("bool","program","program"),"program"),
    "abstract":Type(("program",),"program"),
}


def children(program):
    tag,*args=program
    if tag in ("arg","score"):
        return ()
    if tag in ("row","call","loop"):
        return tuple(args[1:])
    return tuple(args)


def size(program):
    return 1+sum(map(size,children(program)))


def typecheck(program,rows,definitions,variables=None,depth=0):
    variables={"x":"token","agreement":"score","reuse":"score","size":"score","seen":"score",
               "candidate":"program","original":"program"} if variables is None else variables
    if depth>MAX_DEPTH or not isinstance(program,tuple) or not program:
        raise ValueError("Invalid or too deep program")
    tag,*args=program
    if tag=="arg":
        if len(args)!=1 or args[0] not in variables:
            raise ValueError("Unbound variable")
        return variables[args[0]]
    if tag=="score":
        if len(args)!=1 or type(args[0]) not in (int,float) or not math.isfinite(args[0]) or abs(args[0])>16:
            raise ValueError("Invalid score constant")
        return "score"
    if tag not in OPS or len(children(program))!=len(OPS[tag].args):
        raise ValueError("Invalid constructor or arity")
    if tag=="row" and args[0] not in rows:
        raise ValueError("Unknown named relation")
    if tag=="call" and args[0] not in definitions:
        raise ValueError("Unknown or forward procedure call")
    if tag=="loop" and (type(args[0]) is not int or not 0<=args[0]<=4):
        raise ValueError("Loop bound")
    got=tuple(typecheck(x,rows,definitions,variables,depth+1) for x in children(program))
    if got!=OPS[tag].args:
        raise ValueError(f"Typed operands for {tag}: {got}")
    return OPS[tag].output


def fuel_bound(program,definitions):
    tag,*args=program
    if tag=="call":
        return 1+fuel_bound(args[1],definitions)+definitions[args[0]].fuel
    if tag=="loop":
        n,initial,body=args
        return 1+fuel_bound(initial,definitions)+n*fuel_bound(body,definitions)
    return 1+sum(fuel_bound(p,definitions) for p in children(program))


@dataclass(frozen=True)
class Routine:
    expression: tuple
    fuel: int
    learned_at: int
    support: tuple
    table: tuple | None = None
    dependencies: tuple = ()


def dependencies(program,definitions):
    tag,*args=program
    if tag=="row":
        return {args[0]}
    if tag=="call":
        return set(definitions[args[0]].dependencies)|dependencies(args[1],definitions)
    return set().union(*(dependencies(c,definitions) for c in children(program)))


@dataclass
class Library:
    rows: dict=field(default_factory=dict)
    calls: dict=field(default_factory=dict)
    traces: dict=field(default_factory=dict)
    costs: Counter=field(default_factory=Counter)

    def run(self,program,x=0,scores=None,bucket="executed_nodes",max_fuel=MAX_WORK):
        fuel=max_fuel

        def evaluate(p,local,context):
            nonlocal fuel
            fuel-=1
            self.costs[bucket]+=1
            if fuel<0:
                raise RuntimeError("Procedure fuel exhausted")
            name,*arg=p
            if name=="arg":
                return local if arg[0]=="x" else context[arg[0]]
            if name=="score":
                return arg[0]
            if name=="row":
                v=evaluate(arg[1],local,context)
                return self.rows[arg[0]].get(v)
            if name=="call":
                v=evaluate(arg[1],local,context)
                routine=self.calls[arg[0]]
                if v is None:
                    return None
                if routine.table is not None:
                    self.costs[bucket]+=1
                    return routine.table[v]
                return evaluate(routine.expression,v,context)
            if name=="even":
                v=evaluate(arg[0],local,context)
                return None if v is None else v%2==0
            if name in ("if","choose","choose_program"):
                condition=evaluate(arg[0],local,context)
                return None if condition is None else evaluate(arg[1 if condition else 2],local,context)
            if name=="abstract":
                return simplify(evaluate(arg[0],local,context))
            if name in ("compose","loop"):
                n,initial,body=(1,*arg) if name=="compose" else arg
                v=evaluate(initial,local,context)
                for _ in range(n):
                    if v is None:
                        return None
                    v=evaluate(body,v,context)
                return v
            a,b=(evaluate(c,local,context) for c in arg)
            if name=="add":
                return a+b
            if name=="mul":
                return a*b
            return a<b

        return evaluate(program,x,{} if scores is None else scores)

    def valid(self,program,expected):
        self.costs["verification_nodes"]+=size(program)
        if size(program)>MAX_NODES or typecheck(program,self.rows,self.calls)!=expected:
            raise ValueError("Invalid procedure")
        fuel=fuel_bound(program,self.calls)
        if fuel>MAX_WORK:
            raise ValueError("Unbounded work")
        return fuel

    def install(self,key,expression,learned_at,support,allow_compile=True):
        if key in self.calls:
            return
        if len(self.calls)>=64:
            self.costs["capacity_rejections"]+=1
            return
        try:
            fuel=self.valid(expression,"token")
        except ValueError:
            self.costs["rejected_procedures"]+=1
            return
        deps=tuple(sorted(dependencies(expression,self.calls)))
        complete=all(len(self.rows[d])==ALPHABET for d in deps)
        table=None
        if complete and allow_compile:
            table=tuple(self.run(expression,x,bucket="compile_nodes") for x in range(ALPHABET))
            if any(y is None for y in table):
                table=None
        self.calls[key]=Routine(expression,fuel,learned_at,tuple(support),table,deps)

    def observe(self,name,x,y):
        row=self.rows.setdefault(name,{})
        prior=row.get(x)
        if prior!=y:
            row[x]=y
            for key,routine in list(self.calls.items()):
                if name in routine.dependencies and routine.table is not None:
                    self.calls[key]=Routine(routine.expression,routine.fuel,routine.learned_at,
                                            routine.support,None,routine.dependencies)
                    self.costs["invalidated_caches"]+=1

    def storage(self):
        return len(json.dumps(self.serialize(),separators=(",",":")).encode())

    def serialize(self):
        return {"rows":self.rows,"traces":[{"key":k,"values":v} for k,v in self.traces.items()],
                "calls":[{"key":k,"definition":vars(v)} for k,v in self.calls.items()]}

    @classmethod
    def restore(cls,record):
        def freeze(v):
            return tuple(map(freeze,v)) if isinstance(v,list) else v
        library=cls(rows={name:{int(x):y for x,y in table.items()} for name,table in record["rows"].items()})
        library.traces={freeze(item["key"]):{int(x):y for x,y in item["values"].items()}
                        for item in record["traces"]}
        for item in record["calls"]:
            key=freeze(item["key"])
            row=item["definition"]
            library.install(key,freeze(row["expression"]),row["learned_at"],freeze(row["support"]),
                            allow_compile=row["table"] is not None)
            if key not in library.calls or library.calls[key].fuel!=row["fuel"]:
                raise ValueError("Archived definition failed validation")
        return library


ROWS=("a","b","c","d","e","f","g","h")


def row(op):
    return ("row",op,NIL)


def concat(parts):
    expression=parts[0]
    for part in parts[1:]:
        expression=("compose",expression,part)
    return expression


def recipe(descriptor):
    form,route=descriptor
    if form=="conditional":
        return ("if",("even",NIL),concat([row(m) for m in route[:-1]]),row(route[-1]))
    if form=="loop":
        return ("loop",len(route),NIL,row(route[0]))
    return concat([row(m) for m in route])


def simplify(program):
    tag,*args=program
    if tag=="compose" and args[0]==args[1] and args[1][0]=="row":
        return ("loop",2,NIL,args[1])
    return program


def construct(library,program,original,weights,advanced):
    candidate=("arg","candidate")
    if advanced:
        edit=("choose_program",("less",("score",0.),objective(weights)),("abstract",candidate),
              ("arg","original"))
    else:
        edit=("abstract",candidate)
    library.valid(edit,"program")
    return library.run(edit,scores={"candidate":program,"original":original,"agreement":1.,
                       "reuse":0.,"size":size(program),"seen":1.},bucket="constructor_nodes")


def patterns(library,descriptor,allowed_keys=None):
    kind,route=descriptor
    naive=recipe(descriptor)
    yield naive,0
    if kind!="chain":
        if descriptor in library.calls and (allowed_keys is None or descriptor in allowed_keys):
            yield ("call",descriptor,NIL),len(route)
        return
    # Longest covered runs are reused, with the leftmost order held fixed.
    policy_keys=library.calls if allowed_keys is None else allowed_keys
    for width in (len(route),min(3,len(route)),2):
        parts=[]; saved=0; i=0
        while i<len(route):
            matched=next((end for end in range(min(i+width,len(route)),i+1,-1)
                          if ("chain",tuple(route[i:end])) in policy_keys),None)
            if matched is None:
                parts.append(row(route[i])); i+=1
            else:
                parts.append(("call",("chain",tuple(route[i:matched])),NIL))
                saved+=matched-i
                i=matched
        if saved:
            yield concat(parts),saved


def objective(weights):
    terms=[]
    for coeff,key in zip(weights,("agreement","reuse","size","seen"),strict=True):
        terms.append(("mul",("score",coeff),("arg",key)))
    return ("add",("add",terms[0],terms[1]),("add",terms[2],terms[3]))


def constructor_menu(weights):
    yield weights
    for j in range(len(weights)):
        for step in (-.5,.5):
            t=list(weights);t[j]=max(-8.,min(8.,t[j]+step))
            yield tuple(t)


def choose(library,candidates,proof,weights,bucket):
    best=None
    for expression,coverage in candidates:
        nodes=size(expression)
        values=[library.run(expression,x,bucket=bucket) for x,_ in proof]
        errors=sum(v is not None and v!=y for v,(_,y) in zip(values,proof,strict=True))
        if errors:
            continue
        matches=sum(v==y for v,(_,y) in zip(values,proof,strict=True))
        score=library.run(objective(weights),scores={"agreement":matches,"reuse":coverage,"size":nodes,
                    "seen":int(coverage>0)},bucket=bucket)
        item=(score,-nodes,expression)
        if best is None or item[:2]>best[:2]:
            best=item
    return None if best is None else best[-1]


def protocol():
    p=Library(rows={"a":{x:(x+1)%7 for x in range(7)}})
    b=("loop",2,NIL,row("a"))
    p.install(("chain",("a","a")),b,0,((0,2),))
    assert p.run(("call",("chain",("a","a")),NIL),5)==0
    try:
        p.valid(("loop",5,NIL,row("a")),"token")
    except ValueError:
        pass
    else:
        raise AssertionError("Loop bound was bypassed")
    p.observe("a",5,0)
    assert p.calls[("chain",("a","a"))].table is None
    assert p.run(("call",("chain",("a","a")),NIL),5)==1
    return {"typed_calls":1,"cache_invalidation":1,"fuel_rejection":1}
