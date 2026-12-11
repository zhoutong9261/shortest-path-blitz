"""Shortest-path solver for make.fun's Shortest Path Blitz.

Reads one case and writes one answer per query: the exact least total
weight of a directed path from s to t, or -1 when t cannot be reached.

Grading protocol (per the bounty rules): the program is run as
`python3 -P -s /bot/main.py` with no arguments, standard input closed.
It reads the single case file in /input (<id>.in) and writes its answers
to /output/<id>.out.  When /input holds no case (local development, or a
harness that pipes the case in), it falls back to reading standard input
and writing the answers to standard output.

Method: one Dijkstra per distinct source, grouped by source, stopping
as soon as every target of that source is settled.  When the queries
have fewer distinct targets than sources the graph is run reversed
(targets become the sources).  A target shared by very many sources is
answered with a single reverse search from that target.  A source group
with a single target on a large dense-enough graph is answered with a
bidirectional search whose relaxations are pruned at the best distance
found so far.  Distances are exact Python integers; weights are
non-negative, so Dijkstra applies, including weight 0 and zero cycles.

Adjacency lists hold the edge triples themselves, (key, neighbour,
weight), so building the graph costs one append per edge and no new
tuple; the forward graph reuses the parsed triples as they are.
"""

import os
import sys
from heapq import heappop, heappush
from itertools import islice

INF = float("inf")

# Bidirectional search is only worth its setup on a graph that is big
# and dense enough, with several lone pairs to answer.
_BI_MIN_N = 128
_BI_MIN_M_PER_N = 3
_BI_MIN_SINGLES = 3
_BI_MAX_DEGREE_DIV = 5

# A shared target is worth one reverse search when it is asked from at
# least this many sources, and at least a quarter of the source groups.
_HUB_MIN_GROUPS = 16
_HUB_MIN_QUERIES = 32
_HUB_MIN_SHARE = 12


def _one_pair(graph, incoming, source, target):
    """Least s-t distance by bidirectional Dijkstra, or -1.

    graph is the working-direction adjacency, incoming its reverse.
    Relaxations that already reach or pass the best distance found are
    dropped: any path through them is at least that long.
    """
    if source == target:
        return 0
    if not graph[source] or not incoming[target]:
        return -1
    ds = {source: 0}
    dt = {target: 0}
    hs = [(0, source)]
    ht = [(0, target)]
    best = INF
    pop = heappop
    push = heappush
    while hs and ht:
        lo = hs[0][0]
        hi = ht[0][0]
        if lo + hi >= best:
            break
        if lo < hi or (lo == hi and len(hs) <= len(ht)):
            own, other, heap, adj = ds, dt, hs, graph
        else:
            own, other, heap, adj = dt, ds, ht, incoming
        cost, u = pop(heap)
        if own.get(u) != cost:
            continue
        for _, v, w in adj[u]:
            nc = cost + w
            if nc >= best:
                continue
            old = own.get(v)
            if old is not None and old <= nc:
                continue
            own[v] = nc
            other_v = other.get(v)
            if other_v is not None:
                total = nc + other_v
                if total < best:
                    best = total
            push(heap, (nc, v))
    return -1 if best is INF else best


# The packed single-integer Dijkstra is only worth its setup for a
# source group that asks for very many distinct targets.
_PACKED_MIN_SOURCES = 2
_PACKED_MAX_SOURCES = 4
_PACKED_MIN_TARGETS = 384


def _fill_packed(graph, source, want, dist, touched, answers, n):
    """Dijkstra from source for a wide target set, packed-int heap.

    Only used when one source asks for very many distinct targets
    (at least _PACKED_MIN_TARGETS and at least an eighth of the
    graph) on a graph dense enough for the heap to actually grow
    (average out-degree at least 1.5).  On a near-chain graph the
    heap stays at one or two entries, so packing costs more than it
    saves (measured +17% on the long-chain profile); there the
    caller falls back to _fill.  Heap entries are single ints -- the
    distance in the high bits, the node in the low bits, with the
    node field wide enough to cover the whole graph -- so the heap
    never allocates a tuple and ordering matches (distance, node)
    exactly.  Targets are marked in a bytearray, so the hot loop does
    no dict lookup: an effectively popped target decrements the
    stops the moment the counter reaches zero, and the answers are
    filled in afterwards.  That stop is load-bearing: when the
    targets sit close to the source and a large graph hangs behind
    them, running the whole graph would cost roughly twice as much.
    dist is shared across sources and is reset, via touched, to INF
    on return.
    """
    shift = n.bit_length()
    mask = (1 << shift) - 1
    marked = bytearray(n + 1)
    for t in want:
        marked[t] = 1
    found = {}
    remaining = len(want)
    dist[source] = 0
    touched.append(source)
    heap = [source]
    pop = heappop
    push = heappush
    while heap:
        x = pop(heap)
        d = x >> shift
        u = x & mask
        if dist[u] != d:
            continue
        if marked[u]:
            found[u] = d
            remaining -= 1
            if remaining == 0:
                break
        for _, v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                if dist[v] is INF:
                    touched.append(v)
                dist[v] = nd
                push(heap, (nd << shift) | v)
    for u in touched:
        dist[u] = INF
    del touched[:]
    for t, indices in want.items():
        d = found.get(t)
        if d is not None:
            for i in indices:
                answers[i] = d


def _fill(graph, source, want, dist, touched, answers):
    """Dijkstra from source, answering want (target -> query indices).

    Stops as soon as every wanted target is settled.  dist is shared
    across sources and is reset, via touched, to INF on return.
    """
    dist[source] = 0
    touched.append(source)
    heap = [(0, source)]
    remaining = len(want)
    pop = heappop
    push = heappush
    while heap:
        d, u = pop(heap)
        if dist[u] != d:
            continue
        indices = want.pop(u, None)
        if indices is not None:
            for i in indices:
                answers[i] = d
            remaining -= 1
            if remaining == 0:
                break
        for _, v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                if dist[v] is INF:
                    touched.append(v)
                dist[v] = nd
                push(heap, (nd, v))
    for u in touched:
        dist[u] = INF
    del touched[:]


def _reverse_graph(graph, n):
    """The reverse of graph, in the same (key, neighbour, weight) form."""
    incoming = [[] for _ in range(n + 1)]
    for u, out in enumerate(graph):
        for _, v, w in out:
            incoming[v].append((v, u, w))
    return incoming


def shortest_paths(n, edges, queries, *, reverse=None, use_bi=None):
    """Least s-t distance per query, in query order; -1 if unreachable.

    n: number of nodes (nodes are 0..n-1 in the brief; 1..n also works).
    edges: iterable of (u, v, w) with w >= 0.
    queries: iterable of (s, t).
    reverse: run the searches on the reversed graph (targets as sources);
        None picks the side with fewer distinct endpoints.
    use_bi: use bidirectional search for lone pairs; None picks by a
        size/density gate.
    """
    answers = [-1] * len(queries)
    # Group the queries by source, answering s == t at once.  A query
    # asked twice shares one entry, so repeated pairs cost one search.
    groups = {}
    for i, (s, t) in enumerate(queries):
        if s == t:
            answers[i] = 0
            continue
        want = groups.get(s)
        if want is None:
            groups[s] = {t: [i]}
        else:
            indices = want.get(t)
            if indices is None:
                want[t] = [i]
            else:
                indices.append(i)
    if not groups:
        return answers
    if reverse is None:
        targets = {t for want in groups.values() for t in want}
        reverse = len(targets) < len(groups)
    if reverse:
        swapped = {}
        for s, want in groups.items():
            for t, indices in want.items():
                back = swapped.get(t)
                if back is None:
                    swapped[t] = {s: indices}
                else:
                    back[s] = indices
        groups = swapped

    m = 0
    graph = [[] for _ in range(n + 1)]
    if reverse:
        for a, b, w in edges:
            graph[b].append((b, a, w))
            m += 1
    else:
        for e in edges:
            graph[e[0]].append(e)
            m += 1
    if m == 0:
        return answers

    dist = [INF] * (n + 1)
    touched = []
    incoming = None

    # One target asked from very many sources: one reverse search from
    # that target answers them all, instead of one search per source.
    if len(groups) >= _HUB_MIN_GROUPS and len(queries) >= _HUB_MIN_QUERIES:
        counts = {}
        for want in groups.values():
            for t in want:
                counts[t] = counts.get(t, 0) + 1
        hub = None
        hub_count = 0
        for t, c in counts.items():
            if c > hub_count:
                hub = t
                hub_count = c
        if hub is not None and hub_count >= max(
            _HUB_MIN_SHARE, len(groups) // 4
        ):
            incoming = _reverse_graph(graph, n)
            hub_want = {}
            for s, want in groups.items():
                indices = want.pop(hub, None)
                if indices:
                    hub_want[s] = indices
            _fill(incoming, hub, hub_want, dist, touched, answers)

    # Bidirectional search for lone pairs, when the graph is big and
    # dense enough and no source is a fan-out hub.
    single_groups = sum(1 for want in groups.values() if len(want) == 1)
    if use_bi is None:
        use_bi = (
            n >= _BI_MIN_N
            and m >= _BI_MIN_M_PER_N * n
            and single_groups >= _BI_MIN_SINGLES
            and 5 * max(len(out) for out in graph) <= m
        )
    if use_bi and single_groups and incoming is None:
        incoming = _reverse_graph(graph, n)

    # A source group asking for very many distinct targets gets one
    # packed-integer Dijkstra instead of the tuple-heap search, but
    # only when the graph is dense enough for the heap to grow: on a
    # near-chain graph the heap stays tiny and packing costs more
    # than it saves, so those groups keep the plain search.
    packed = (
        _PACKED_MIN_SOURCES <= len(groups) <= _PACKED_MAX_SOURCES
        and 2 * m >= 3 * n
    )
    for s, want in groups.items():
        if not want:
            continue
        if use_bi and incoming is not None and len(want) == 1:
            t, indices = next(iter(want.items()))
            answer = _one_pair(graph, incoming, s, t)
            for i in indices:
                answers[i] = answer
            continue
        if packed and len(want) >= _PACKED_MIN_TARGETS and len(want) * 8 >= n:
            _fill_packed(graph, s, want, dist, touched, answers, n)
            continue
        _fill(graph, s, want, dist, touched, answers)
    return answers


def solve_bytes(data):
    """Answers for one case given as bytes, in query order."""
    nums = list(map(int, data.split()))
    if len(nums) < 3:
        return []
    it = iter(nums)
    n = next(it)
    m = next(it)
    q = next(it)
    edges = list(islice(zip(it, it, it), m))
    queries = list(islice(zip(it, it), q))
    return shortest_paths(n, edges, queries)


def main():
    in_dir = os.environ.get("SP_IN", "/input")
    out_dir = os.environ.get("SP_OUT", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    case = next((nm for nm in names if nm.endswith(".in")), None)
    if case is not None:
        with open(os.path.join(in_dir, case), "rb") as f:
            data = f.read()
        answers = solve_bytes(data)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, case[:-3] + ".out")
        with open(out_path, "w") as f:
            if answers:
                f.write("\n".join(map(str, answers)) + "\n")
    else:
        data = sys.stdin.buffer.read()
        if not data:
            return
        answers = solve_bytes(data)
        if answers:
            sys.stdout.write("\n".join(map(str, answers)) + "\n")


if __name__ == "__main__":
    main()
