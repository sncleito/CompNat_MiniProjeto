"""Usage: taskset -c 2 python -m scripts.highs_threads --threads 0  (0 = HiGHS default, compare with --threads 1)"""

import argparse
import time
import warnings

import scipy.optimize._milp as scipy_milp

from rap.cli import load
from rap.evaluate import worst
from rap.robust_milp import solve_disjoint_rsome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="data/instances/main_geo_n400_K5_G1_a1_dis_i0.npz")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--budget", type=float, default=40.0)
    args = parser.parse_args()
    inst = load(args.instance)
    original = scipy_milp._highs_wrapper

    def wrapper(c, indptr, indices, data, lhs, rhs, lb, ub, integrality, options):
        options = {**options, "threads": args.threads}
        return original(c, indptr, indices, data, lhs, rhs, lb, ub, integrality, options)

    scipy_milp._highs_wrapper = wrapper
    warnings.filterwarnings("ignore", message="Unrecognized options detected")
    start = time.perf_counter()
    out = solve_disjoint_rsome(inst, args.budget)
    value = worst(inst, out.sigma) if out.sigma is not None else None
    print(f"{inst.meta['name']} threads {args.threads}: {time.perf_counter() - start:.1f} s, "
          f"status {out.status} (0 = optimal), certified {value}, bound {out.bound}")


if __name__ == "__main__":
    main()
