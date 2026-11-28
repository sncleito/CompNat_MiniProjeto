"""Usage: python -m scripts.drop_method --set overlap --method coevo  (keeps a backup next to the results file)"""

import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    path = Path("results/raw") / f"{args.set}.jsonl"
    backup = path.with_name(f"{args.set}.before_{args.method}_retest.jsonl")
    shutil.copyfile(path, backup)
    lines = path.read_text().splitlines()
    kept = [line for line in lines if json.loads(line)["method"] != args.method]
    path.write_text("".join(f"{line}\n" for line in kept))
    print(f"removed {len(lines) - len(kept)} {args.method} records from {path}, backup in {backup}")


if __name__ == "__main__":
    main()
