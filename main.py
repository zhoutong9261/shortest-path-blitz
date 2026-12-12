"""Exact shortest paths for the Make.fun file-based program harness."""

import gc
import os
from heapq import heappop, heappush
from itertools import islice


INF = 1 << 60  # Even a 24,999-edge simple path costs less than this.


def dijkstra(graph, source, dist, touched):
    dist[source] = 0
    touched.append(source)
    heap = [(0, source)]
    while heap:
        cost, u = heappop(heap)
        if cost != dist[u]:
            continue
        for v, weight in graph[u]:
            new = cost + weight
            if new < dist[v]:
                if dist[v] == INF:
                    touched.append(v)
                dist[v] = new
                heappush(heap, (new, v))


def sparse_queries(graph, pairs):
    groups = {}
    for i, (s, t) in enumerate(pairs):
        groups.setdefault(s, []).append((i, t))

    dist = [INF] * len(graph)
    out = ['-1'] * len(pairs)
    for s, queries in groups.items():
        touched = []
        dijkstra(graph, s, dist, touched)
        for i, t in queries:
            if dist[t] != INF:
                out[i] = str(dist[t])
        for v in touched:
            dist[v] = INF
    return out


def propagate(graph, source, shift, budget):
    # The heap orders distant labels. Near the minimum we can work through
    # a window of 128 buckets, revisiting vertices only when labels improve.
    n = len(graph)
    dist = [INF] * n
    dist[source] = 0
    heap = [(0, source)]
    buckets = [[] for _ in range(128)]
    while heap:
        base, first = heappop(heap)
        if base != dist[first]:
            continue
        edges = graph[first]
        if len(edges) >= 64:
            # A hub's outgoing weights can differ sharply from the rest.
            bits = max(shift, max(w for v, w in edges[:32]).bit_length() - 6)
        elif len(heap) < 32 or heap[0][0] >= base + (128 << shift):
            # For a narrow frontier, avoid opening a nearly empty window.
            for v, w in edges:
                new = base + w
                if new < dist[v]:
                    dist[v] = new
                    if graph[v]:
                        heappush(heap, (new, v))
            continue
        else:
            bits = shift

        start = base
        end = base + (128 << bits)
        buckets[0].append(first)
        while heap and heap[0][0] < end:
            cost, u = heappop(heap)
            if cost == dist[u]:
                buckets[(cost - base) >> bits].append(u)
        budget -= 128
        step = 1 << bits
        for bucket in buckets:
            # Nonnegative weights never send work to an earlier bucket.
            # Appends to this list are visited before advancing to the next.
            for u in bucket:
                cost = dist[u]
                if cost < start:
                    continue
                edges = graph[u]
                budget -= 1 + len(edges)
                if budget < 0:
                    # Bound rescans, including adversarial parallel edges.
                    dist = [INF] * n
                    dijkstra(graph, source, dist, [])
                    return dist
                for v, w in edges:
                    new = cost + w
                    if new < dist[v]:
                        dist[v] = new
                        if graph[v]:
                            if new < end:
                                buckets[(new - base) >> bits].append(v)
                            else:
                                heappush(heap, (new, v))
            bucket.clear()
            start += step
    return dist


def answers(tokens):
    numbers = map(int, tokens)
    n, m, q = next(numbers), next(numbers), next(numbers)
    if not m:
        return ['0' if u == v else '-1' for u, v in zip(numbers, numbers)]

    graph = [[] for _ in range(n)]
    for u, v, w in islice(zip(numbers, numbers, numbers), m):
        graph[u].append((v, w))

    # Canonical decimal tokens let us group the sources without parsing
    # one integer per query. Only targets need individual conversion.
    source_ids = tokens[3 + 3*m::2]
    sources = set(source_ids)
    if len(sources) > 8:
        return sparse_queries(graph, list(zip(numbers, numbers)))

    sample = sorted(w for row in graph[:256] for v, w in row[:4])
    shift = max(0, sample[len(sample)//2].bit_length() - 2) if sample else 0
    # Use a narrower window for mixed scales. A few outliers alone
    # should not force an otherwise uniform graph back to the heap.
    if sample and sample[9*len(sample)//10] >> shift > 128:
        shift = max(0, shift - 8)
    table = {s: propagate(graph, int(s), shift, 3 * (n + m)) for s in sources}
    targets = map(int, tokens[4 + 3*m::2])
    return [str(d) if (d := table[s][t]) != INF else '-1'
            for s, t in zip(source_ids, targets)]


def solve(data):
    # On highly repetitive input, parse and format each distinct pair once.
    if len(data) > 4096:
        tail = data[-2048:].splitlines()
        if len(set(tail)) * 2 < len(tail):
            q = int(data[:64].split(b'\n', 1)[0].split()[2])
            if q > 512:
                rows = data.rstrip(b'\n').rsplit(b'\n', q)
                queries = rows[1:]
                unique = dict.fromkeys(queries)
                tokens = rows[0].split() + b'\n'.join(unique).split()
                lookup = dict(zip(unique, answers(tokens)))
                return '\n'.join(map(lookup.__getitem__, queries)).encode()
    return '\n'.join(answers(data.split())).encode()


def main():
    name, = os.listdir('/input')
    with open('/input/' + name, 'rb') as f:
        result = solve(f.read())
    with open('/output/' + name[:-3] + '.out', 'wb') as f:
        f.write(result + b'\n')


if __name__ == '__main__':
    gc.disable()
    main()
