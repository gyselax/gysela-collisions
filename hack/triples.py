#!/usr/bin/env python3
"""Enumerate (x, y, z) triples on power grids and group them by the product x*y*z.

x in 1..X_MAX, y in 1..Y_MAX, z in 1..Z_MAX, each value a power of BASE
(BASE=4 gives 1, 4, 16, 64, ... i.e. 2^(2n)). Triples are grouped by product
and the group matching the reference product (2*128*128) is flagged.
"""

import argparse
from collections import defaultdict


def powers(base, maximum):
    values, v = [], 1
    while v <= maximum:
        values.append(v)
        v *= base
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base",
        type=int,
        nargs="+",
        default=[4],
        metavar="B",
        help="step factor, one for all values or three for x y z (4 => 2^(2n), 2 => 2^n)",
    )
    p.add_argument(
        "--max", type=int, nargs=3, default=[256, 256, 256], metavar=("X", "Y", "Z")
    )
    p.add_argument(
        "--ref", type=int, nargs=3, default=[2, 128, 128], metavar=("X", "Y", "Z")
    )
    p.add_argument(
        "--only-ref",
        action="store_true",
        help="print only the group matching the reference product",
    )
    for axis in "xyz":
        p.add_argument(
            f"--{axis}-values",
            type=int,
            nargs="+",
            metavar="V",
            help=f"explicit list of {axis} values (overrides --base/--max for {axis})",
        )
    p.add_argument(
        "--y-ge-x",
        action="store_true",
        help="keep only triples where the second value >= the first",
    )
    p.add_argument(
        "--sort",
        choices=["xyz-desc", "xyz", "example"],
        default="xyz-desc",
        help="order within a group: xyz-desc = first, then second, then third value descending; "
        "xyz = the same ascending; "
        "example = second value descending, then third ascending",
    )
    p.add_argument(
        "--format",
        choices=["text", "cpp"],
        default="text",
        help="cpp: C++ initializer rows grouped by '// Nspace = <product>', largest first",
    )
    p.add_argument(
        "--indent", type=int, default=16, help="indentation for --format cpp"
    )
    a = p.parse_args()

    if len(a.base) not in (1, 3):
        p.error("--base takes one value or three")
    bases = a.base * 3 if len(a.base) == 1 else a.base
    xs, ys, zs = (
        sorted(set(explicit)) if explicit else powers(b, m)
        for b, m, explicit in zip(bases, a.max, (a.x_values, a.y_values, a.z_values))
    )
    target = a.ref[0] * a.ref[1] * a.ref[2]

    groups = defaultdict(list)
    for x in xs:
        for y in ys:
            if a.y_ge_x and y < x:
                continue
            for z in zs:
                groups[x * y * z].append((x, y, z))

    if a.format == "cpp":
        pad = " " * a.indent
        for prod in sorted(groups, reverse=True):
            if a.only_ref and prod != target:
                continue
            print(f"{pad}// Nspace = {prod}")
            keys = {
                "xyz-desc": lambda t: (-t[0], -t[1], -t[2]),
                "xyz": lambda t: t,
                "example": lambda t: (-t[1], t[2]),
            }
            for x, y, z in sorted(groups[prod], key=keys[a.sort]):
                print(f"{pad}{{{x}, {y}, {z}}},")
        return

    total = sum(len(g) for g in groups.values())
    print(f"# base={bases}  x={xs}  y={ys}  z={zs}")
    print(
        f"# {total} triples, {len(groups)} distinct products, reference {a.ref} -> product {target}"
    )
    if target not in groups:
        print(f"# NOTE: no triple has product {target} on this grid")

    for prod in sorted(groups):
        if a.only_ref and prod != target:
            continue
        mark = "  <== reference product" if prod == target else ""
        print(f"\nproduct={prod} ({len(groups[prod])} triples){mark}")
        for t in groups[prod]:
            print(f"  {t[0]}, {t[1]}, {t[2]}")


if __name__ == "__main__":
    main()
