"""Usage: python -m scripts.irace_best --method ga --log results/irace/ga/irace.out --into results/irace/best_params.json"""

import argparse
import json
from pathlib import Path

HEADER = "Best configurations as commandlines"


def best_commandline(text):
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if HEADER in line]
    if not starts:
        raise ValueError("no final configurations found in the irace output")
    for line in lines[starts[-1] + 1:]:
        if line.strip():
            return line.split()[1:]
    raise ValueError("empty configuration block in the irace output")


def convert(value):
    number = float(value)
    return int(number) if number.is_integer() else number


def parse(tokens):
    return {key.lstrip("-"): convert(value) for key, value in zip(tokens[::2], tokens[1::2])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--into", required=True)
    args = parser.parse_args()
    target = Path(args.into)
    merged = json.loads(target.read_text()) if target.exists() else {}
    merged[args.method] = parse(best_commandline(Path(args.log).read_text()))
    target.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"{args.method}: {merged[args.method]}")


if __name__ == "__main__":
    main()
