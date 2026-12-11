"""
Basic evaluation statistics from per-match records.

Record: {"iteration", "player", "opponent", "role" (player's role: 0 chaser, 1 runner),
         "len", "caught", "ret", "init_dist"}

success : chaser -> caught, runner -> survived to timeout
time    : match length in decisions. Chaser = time to catch, runner = survival time;
          timeouts count at the full length (capped). Median = cap if over half time out.
payoff  : checkpoint-vs-checkpoint table of success rates, over both roles
"""
import numpy as np
import re


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def iteration_of(name):
    m = re.search(r"_it(\d+)$", name)
    return int(m.group(1)) if m else None


def _order(name):
    it = iteration_of(name)
    return (0, name, 0) if it is None else (1, name.rsplit("_it", 1)[0], it)


def players_of(recs):
    return sorted({r["player"] for r in recs} | {r["opponent"] for r in recs}, key=_order)


def summarize(recs):
    """One row per (player, opponent, role)."""
    groups = {}
    for r in recs:
        groups.setdefault((r["player"], r["opponent"], r["role"]), []).append(r)

    rows = []
    for (p, o, role), g in sorted(groups.items(), key=lambda kv: (_order(kv[0][0]), _order(kv[0][1]), kv[0][2])):
        n = len(g)
        k = sum(x["caught"] if role == 0 else not x["caught"] for x in g)
        rate, lo, hi = wilson(k, n)
        L = np.array([x["len"] for x in g], dtype=float)
        rows.append({"player": p, "opponent": o, "role": "chaser" if role == 0 else "runner",
                     "n": n, "success": round(rate, 3), "lo": round(lo, 3), "hi": round(hi, 3),
                     "mean_len": round(float(L.mean()), 1), "median_len": round(float(np.median(L)), 1)})
    return rows


def payoff(recs):
    """m[i, j] = mean score of player i vs player j (chaser scores a catch, runner scores a
    survival), over both roles. NaN where there is no data."""
    names = players_of(recs)
    n = len(names)
    idx = {p: i for i, p in enumerate(names)}
    s, k = np.zeros((n, n)), np.zeros((n, n))
    for r in recs:
        p, o = idx[r["player"]], idx[r["opponent"]]
        if p == o:
            continue
        win = float(r["caught"]) if r["role"] == 0 else 1.0 - float(r["caught"])
        s[p, o] += win; k[p, o] += 1
        s[o, p] += 1.0 - win; k[o, p] += 1
    return np.divide(s, k, out=np.full((n, n), np.nan), where=k > 0), names


def payoff_roles(recs):
    """
    Per-role payoff. For player i vs opponent j:
      chaser[i, j] = i's catch rate in matches where i was the chaser
      runner[i, j] = i's survival rate in matches where i was the runner
    A checkpoint against itself (i == j) uses every match, one agent in each role.
    n_* = match counts, len_* = mean match length, same shapes. NaN = no data.
    """
    names = players_of(recs)
    n = len(names)
    idx = {p: i for i, p in enumerate(names)}
    k = {key: np.zeros((n, n)) for key in ("cw", "cn", "cl", "rw", "rn", "rl")}
    for r in recs:
        p, o = idx[r["player"]], idx[r["opponent"]]
        caught, L = float(r["caught"]), float(r["len"])
        if p == o:
            pairs = [("c", p, p), ("r", p, p)]
        elif r["role"] == 0:
            pairs = [("c", p, o), ("r", o, p)]     # player chased, opponent ran
        else:
            pairs = [("r", p, o), ("c", o, p)]     # player ran, opponent chased
        for side, i, j in pairs:
            k[side + "w"][i, j] += caught if side == "c" else 1.0 - caught
            k[side + "n"][i, j] += 1
            k[side + "l"][i, j] += L

    def div(a, b):
        return np.divide(a, b, out=np.full((n, n), np.nan), where=b > 0)

    return {"players": names,
            "chaser": div(k["cw"], k["cn"]), "runner": div(k["rw"], k["rn"]),
            "n_chaser": k["cn"], "n_runner": k["rn"],
            "len_chaser": div(k["cl"], k["cn"]), "len_runner": div(k["rl"], k["rn"])}