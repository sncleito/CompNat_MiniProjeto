"""Usage: python -m rap.cli run --instance data/instances/x.npz --method ga --seed 1 --budget 5"""

import argparse
import json
from pathlib import Path

from rap import evaluate, operators
from rap.generators import make
from rap.instance import Instance
from rap.methods import METHODS, append, execute


def load(path):
    inst = Instance.load(path)
    inst.meta.setdefault("name", Path(path).stem)
    return inst


def generate(args):
    inst = make(args.kind, args.n, args.K, args.gamma, args.alpha, args.overlap, args.seed)
    inst.meta["name"] = Path(args.out).stem
    inst.save(args.out)
    print(f"{args.out}: n={inst.n} K={inst.K} disjoint={inst.disjoint} vulnerable={int(inst.vulnerable.sum())}")


def run(args):
    inst = load(args.instance)
    evaluate.warmup()
    operators.warmup()
    record, history = execute(inst, args.method, args.seed, args.budget, json.loads(args.params))
    if args.out:
        append(args.out, record)
    if args.history:
        Path(args.history).write_text(json.dumps(history))
    print(record["certified"])


def certify(args):
    inst = load(args.instance)
    value, S = evaluate.certify(inst, json.loads(args.solution))
    print(json.dumps({"value": value, "worst_set": S.tolist()}))


def main():
    parser = argparse.ArgumentParser(prog="rap")
    commands = parser.add_subparsers(required=True)

    g = commands.add_parser("generate")
    g.add_argument("--kind", choices=["synthetic", "geometric"], required=True)
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--K", type=int, required=True)
    g.add_argument("--gamma", type=int, required=True)
    g.add_argument("--alpha", type=int, default=3)
    g.add_argument("--overlap", action="store_true")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", required=True)
    g.set_defaults(handler=generate)

    r = commands.add_parser("run")
    r.add_argument("--instance", required=True)
    r.add_argument("--method", choices=METHODS, required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--budget", type=float, required=True)
    r.add_argument("--params", default="{}")
    r.add_argument("--out")
    r.add_argument("--history")
    r.set_defaults(handler=run)

    c = commands.add_parser("certify")
    c.add_argument("--instance", required=True)
    c.add_argument("--solution", required=True)
    c.set_defaults(handler=certify)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
