"""Degree statistics for a directed network.

Reads a whitespace-separated edge list (one "source target" pair per line,
'#' introduces a comment) and reports the in-, out- and combined degree of
every node.

Usage:
    python combined_degree.py graph.txt
"""

from __future__ import annotations

import sys
from collections import defaultdict


def read_edge_list(path):
    """Return the out- and in-neighbourhoods of every node in ``path``."""
    out_neighbours = defaultdict(set)
    in_neighbours = defaultdict(set)

    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            source, target = line.split()[:2]
            out_neighbours[source].add(target)
            in_neighbours[target].add(source)
            # Make sure every node appears in both maps, even with degree 0.
            out_neighbours.setdefault(target, set())
            in_neighbours.setdefault(source, set())

    return out_neighbours, in_neighbours


def combined_degree(node, out_neighbours, in_neighbours):
    """Combined degree of ``node``.

    The combined neighbourhood is the *union* of the out- and the
    in-neighbourhood, so a node reachable in both directions is counted
    exactly once.  A self-loop is not treated as a neighbour here; drop the
    ``discard`` line if the opposite convention is required.
    """
    neighbourhood = out_neighbours[node] | in_neighbours[node]
    neighbourhood.discard(node)
    return len(neighbourhood)


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 1

    out_neighbours, in_neighbours = read_edge_list(argv[1])

    print(f"{'node':>8}{'d_in':>7}{'d_out':>7}{'d_comb':>8}")
    for node in sorted(out_neighbours):
        print(
            f"{node:>8}"
            f"{len(in_neighbours[node]):>7}"
            f"{len(out_neighbours[node]):>7}"
            f"{combined_degree(node, out_neighbours, in_neighbours):>8}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
