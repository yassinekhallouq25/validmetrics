"""How much memory do the checks need for a wide sparse table?

    python examples/memory.py                  20,000 rows, and 100 and 250 columns
    python examples/memory.py 5000 50 500      5,000 rows, and 50 and 500 columns

Checks work with a dense copy, so the size of that decides, and not how many numbers are zero.
"""

import sys
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

import validmetrics as vm

MB = 1e6


def table(rows: int, columns: int, seed: int) -> pd.DataFrame:
    """1% of the numbers are not zero, such as after one-hot encoding or counting words."""
    normal = np.random.default_rng(seed).standard_normal
    cells = sparse.random(rows, columns, 0.01, "csc", random_state=seed, data_rvs=normal)
    return pd.DataFrame.sparse.from_spmatrix(cells).add_prefix("w")


def measured(work, *given) -> tuple:
    """(the most memory that it held at once, in MB, how many seconds it took)"""
    tracemalloc.start()
    start = time.perf_counter()
    work(*given)
    seconds, (_, most) = time.perf_counter() - start, tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return most / MB, seconds


def run(suite, *tables):
    return suite.run(*map(vm.Dataset, tables))


def main(rows: int = 20_000, *columns: int):
    warnings.simplefilter("ignore")
    print("columns  as sparse  as dense  Dataset  integrity_suite  drift_suite")
    for n in columns or (100, 250):
        old, new = table(rows, n, 0), table(rows, n, 1)
        cells = [new.memory_usage(index=False).sum() / MB, rows * n * 8 / MB]
        cells.append(measured(vm.Dataset, new)[0])
        times = []
        for suite, tables in ((vm.integrity_suite(), [new]), (vm.drift_suite(), [new, old])):
            most, seconds = measured(run, suite, *tables)
            cells.append(most)
            times.append(seconds)
        widths = zip(cells, (6, 5, 4, 12, 8))
        said = "  ".join(f"{v:{w}.0f} MB" for v, w in widths)
        print(f"{n:7,}  {said}   ({times[0]:.0f} and {times[1]:.0f} seconds)", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
