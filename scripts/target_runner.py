"""irace target runner: python scripts/target_runner.py <config_id> <instance_id> <seed> <instance> [--param value ...]"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rap import evaluate, operators
from rap.cli import load
from rap.methods import execute

METHOD = Path(__file__).with_name("target_method.txt").read_text().strip()
BUDGET_DIVISOR = 10.0


def parse(tokens):
    params = {}
    for key, value in zip(tokens[::2], tokens[1::2]):
        number = float(value)
        params[key.lstrip("-")] = int(number) if number.is_integer() else number
    return params


def main():
    _, _, seed, instance, *tokens = sys.argv[1:]
    evaluate.warmup()
    operators.warmup()
    inst = load(instance)
    record, _ = execute(inst, METHOD, int(seed), inst.n / BUDGET_DIVISOR, parse(tokens))
    print(json.dumps(record["certified"]))


if __name__ == "__main__":
    main()
