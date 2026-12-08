#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rail moves inside a recorded drive (the arm rides ON the rail, 2026-12-05).

While a drive is recorded (h / j / w), every x1..x4 is stored as an event on the sample index:
    {"i_s": sample where the rail was commanded, "i_d": sample where it arrived,
     "from": "SW2", "to": "SW1", "t_s", "t_d", "ok": true}
and the path file carries "rail0" = the rail sensor when the recording started.

Replay keeps the arm and the rail in the taught relation:
    arm (smoothed) up to i_s → rail starts → arm i_s..i_d at the RECORDED timing (as taught, while the
    rail runs) → wait for the rail to arrive → arm (smoothed) on to the next event / the end.
Before the first arm move the rail is brought to where it stood at that point of the drive (blocking,
the arm still). Reversed drives reverse the events (rail goes back to "from"); a drive started in the
middle (trim) drops what already happened.

s between sensors (2026-12-07): the event ends at a spot ("to": "SW1 d12.30:SW2", see rail_remote)
and carries "via": ["d", 12.3] = the timed move from "from" that reaches it; replay sends that timed
move at the same sample, so the rail stops where it was stopped while teaching. Every event also keeps
"ran_s" (command → stop/arrival); a reversed event that returns to a spot uses it in the opposite
direction ("via": ["u", ran_s]).
"""
from __future__ import annotations

import numpy as np


def events(rec):
    return [dict(e) for e in (rec.get("rail_events") or [])]


def rail_end(rec):
    """Rail sensor at the end of the drive (None = unknown / no rail)."""
    ev = events(rec)
    return ev[-1]["to"] if ev else rec.get("rail0")


def finalize(ev, n):
    """Recording → file: clamp indices to the n samples kept, fill a missing arrival with the last sample."""
    out = []
    for e in ev:
        e = dict(e)
        if e.get("i_s") is None or e["i_s"] >= n:
            continue                                   # commanded after the kept part (e.g. in the cut tail)
        e["i_s"] = int(min(max(e["i_s"], 0), n - 1))
        e["i_d"] = int(min(n - 1, e["i_d"])) if e.get("i_d") is not None else n - 1
        e["i_d"] = max(e["i_d"], e["i_s"])
        out.append(e)
    return out


def reverse(rec_events, n, rail0):
    """Events of the same drive played backwards (n samples). → (events, rail0 of the reversed drive)."""
    import rail_remote as rr  # noqa: WPS433
    ev = sorted(rec_events, key=lambda e: e["i_s"])
    end = ev[-1]["to"] if ev else rail0
    out = []
    for e in reversed(ev):
        r = dict(e, i_s=n - 1 - e["i_d"], i_d=n - 1 - e["i_s"], **{"from": e["to"], "to": e["from"]})
        r.pop("via", None)
        if rr.is_spot(e["from"]):                     # back to a spot: the same travel time, other direction
            d = str(e.get("cmd") or "")[:1]
            if d in ("u", "d") and e.get("ran_s"):
                r["via"] = ["u" if d == "d" else "d", float(e["ran_s"])]
            else:
                r["ok"] = False                        # cannot be found again
        out.append(r)
    return out, end


def shift(rec_events, offset):
    return [dict(e, i_s=e["i_s"] + offset, i_d=e["i_d"] + offset) for e in rec_events]


def trim(rec_events, rail0, k):
    """Drive started at sample k. Events finished before k (or running at k) have happened: the rail must
    already be at their 'to'. → (remaining events shifted by -k, rail at the new start)."""
    start = rail0
    out = []
    for e in sorted(rec_events, key=lambda e: e["i_s"]):
        if e["i_s"] < k:
            start = e["to"]
        else:
            out.append(dict(e, i_s=e["i_s"] - k, i_d=e["i_d"] - k))
    return out, start


def check(rec, rail):
    """→ None if the drive can be replayed with this rail, else the reason."""
    ev = events(rec)
    if not ev:
        return None
    if any(not e.get("ok", True) for e in ev):
        return "a rail move during this recording failed or was stopped — teach the drive again"
    if rail is None:
        return "this drive moves the rail (x pressed while recording) — start with --rail-listen / --rail-port"
    ok, why = rail.health()
    return None if ok else f"rail down: {why}"


def replay(rec, rail, follow_smooth, follow_raw, hold, log=print):
    """Play the drive with its rail events. follow_smooth(t, q) / follow_raw(t, q) → ok (arm moves),
    hold(seconds) keeps streaming while waiting. → (ok, message)."""
    why = check(rec, rail)
    if why:
        return False, why
    t, q = np.asarray(rec["t"], float), np.asarray(rec["q"], float)
    n = len(q)
    start = rec.get("rail0")
    if rail is not None and start is not None and rail.pos != start:
        log(f"[rail] the drive starts with the rail at {start} (now {rail.pos or 'unknown'}) — moving it first, arm still")
        ok, msg = rail.goto(start, idle=hold)
        if not ok:
            return False, f"rail to {start}: {msg}"
    i = 0
    for e in sorted(events(rec), key=lambda e: e["i_s"]):
        if e["i_s"] > i and not follow_smooth(t[i:e["i_s"] + 1], q[i:e["i_s"] + 1]):
            return False, "arm replay stopped"
        via = e.get("via") if rail.pos == e.get("from") else None
        job, msg = rail.start(e["to"], via=via)
        if job is None and msg.startswith("needs goto"):         # e.g. the joint of two drives: arm waits
            log(f"[rail] {msg} — moving it there first, arm still")
            ok, msg = rail.goto(e["to"], idle=hold)
            if not ok:
                return False, f"rail to {e['to']}: {msg}"
        elif job is None and not msg.startswith("rail already at"):
            return False, f"rail to {e['to']}: {msg}"
        log(f"[rail] {msg} — arm follows the taught motion meanwhile ({t[e['i_d']] - t[e['i_s']]:.1f} s as taught)")
        if e["i_d"] > e["i_s"] and not follow_raw(t[e["i_s"]:e["i_d"] + 1], q[e["i_s"]:e["i_d"] + 1]):
            if job is not None:
                rail.stop()
            return False, "arm replay stopped (rail stopped too)"
        if job is not None:
            if not job["done"].is_set():
                log(f"[rail] arm waits for the rail ({rail.status_line()})")
            ok, msg = rail.wait(job, idle=hold)
            if not ok:
                return False, f"rail to {e['to']}: {msg}"
        i = e["i_d"]
    if n - 1 > i and not follow_smooth(t[i:], q[i:]):
        return False, "arm replay stopped"
    return True, "ok"
