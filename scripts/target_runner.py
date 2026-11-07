"""irace target runner, method chosen by RAP_TARGET_METHOD: target_runner.py <config_id> <instance_id> <seed> <instance> [--param value ...]"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rap import evaluate, operators
from rap.cli import load
from rap.methods import execute


def parse(tokens):
    params = {}
    for key, value in zip(tokens[::2], tokens[1::2]):
        number = float(value)
        params[key.lstrip("-")] = int(number) if number.is_integer() else number
    return params


def main():
    method = os.environ.get("RAP_TARGET_METHOD")
    if not method:
        sys.exit("RAP_TARGET_METHOD is not set")
    divisor = float(os.environ.get("RAP_BUDGET_DIVISOR", "10"))
    _, _, seed, instance, *tokens = sys.argv[1:]
    evaluate.warmup()
    operators.warmup()
    inst = load(instance)
    record, _ = execute(inst, method, int(seed), inst.n / divisor, parse(" ".join(tokens).split()))
    print(json.dumps(record["certified"]))


if __name__ == "__main__":
    main()
