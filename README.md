[![make.fun](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6.svg)](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6)
[![Rank](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/zhoutong9261/shortest-path-blitz/rank.svg)](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6)
[![Reward](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/zhoutong9261/shortest-path-blitz/reward.svg)](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6)

# Shortest Path Blitz

A single-source shortest path solver for [make.fun's "Shortest Path Blitz: Fastest Solver Wins" bounty](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6).

`main.py` (Python 3.13, standard library only) reads one case from `/input/<id>.in` and writes one exact answer per query to `/output/<id>.out`: the least total weight of a directed path from `s` to `t`, or `-1` when `t` cannot be reached.

Method: one Dijkstra per distinct source, grouped by source, stopping as soon as every target of that source is settled. When the queries have fewer distinct targets than sources the graph is run reversed. A target shared by very many sources is answered with a single reverse search from that target. A source group with a single target on a large dense-enough graph is answered with a bidirectional search whose relaxations are pruned at the best distance found so far. Distances are exact Python integers; weights are non-negative, so Dijkstra applies, including weight 0 and zero cycles.
