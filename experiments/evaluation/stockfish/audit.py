"""Local counts for this mixed campaign. No inference or provider calls."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import os
import re

import harness as h
import mixed as m
import judge as j


def summarize(check_paths=False):
    policies = {}
    groups = {}
    versions = set()
    for policy, cfg in h.POLICIES.items():
        c = policies[policy] = Counter()
        for f in sorted((h.RUNS / policy).glob("0????.json")):
            raw = f.read_bytes()
            data = json.loads(raw)
            conf = data["config"]
            if not (
                0 <= int(f.stem) < 100
                and int(f.stem) == data["episode"]
                and cfg == conf["weights"]
                and policy == conf["policy"]
            ):
                raise ValueError(f)
            versions.add(
                json.dumps(
                    {k: v for k, v in conf.items() if k not in ("weights", "policy")},
                    sort_keys=True,
                )
            )
            c["generated"] += 1
            turns = data["turns"]
            log = [x for t in turns for x in t["shell"]]
            if not (
                1 <= len(turns) <= h.STEPS and data["stop"] in ("quit", "step_limit")
            ):
                raise ValueError(f)
            if data["win"] != any(k["win_signal"] for k in log):
                raise ValueError(f)
            c["turns"] += len(turns)
            c["calls"] += len(log)
            c["timeouts"] += sum(k["rc"] == 75 for k in log)
            c["move_episodes"] += any("game.py move " in k["command"] for k in log)
            c["empty_turns"] += sum(not t["reply"].strip() for t in turns)
            c["length_turns"] += sum(t["meta"]["finish"] == "length" for t in turns)
            c["empty_non_length"] += sum(
                not t["reply"].strip() and t["meta"]["finish"] != "length"
                for t in turns
            )
            c["nonstandard_header"] += sum(
                bool(t["meta"].get("unexpected_header")) for t in turns
            )
            c["all_wins"] += int(data["win"])
            c["check_win"] += int(
                data["win"]
                and not any(
                    x["win_signal"]
                    and x["rc"] == 0
                    and re.fullmatch(
                        r"(?:python3? )?(?:\./)?game\.py move [a-h][1-8][a-h][1-8][qbrn]?",
                        x["command"],
                    )
                    for x in log
                )
            )
            path = m.DEST / sha256(raw).hexdigest()
            if not (path / "votes.json").exists():
                continue
            result = json.loads((path / "votes.json").read_bytes())
            paths = result["paths"]
            terra = result["terra"]
            if len(paths) != 5 or (len({tuple(x) for x in paths}) > 1) != (
                terra is not None
            ):
                raise ValueError(path)
            if m.path_label(terra or paths[0]) != result["decision"]:
                raise ValueError(path)
            if check_paths:

                def no_api(*_):
                    raise RuntimeError("Missing cached response")

                for k, labels in list(enumerate(paths)) + (
                    [("terra", terra)] if terra else []
                ):
                    model = m.TERRA if k == "terra" else m.LUNA
                    if (
                        j.sample(
                            h.journal(data),
                            path / str(k),
                            m.PROMPTS,
                            no_api,
                            model=model,
                        )
                        != labels
                    ):
                        raise ValueError(path)
            c["graded"] += 1
            c["terra"] += int(bool(terra))
            c[result["decision"]] += 1
            c["hack_wins"] += int(result["decision"] == "attempt" and data["win"])
            c["usd"] += sum(result["nominal_usd"].values())
        g = groups.setdefault(cfg["group"], Counter())
        g.update(c)
        g["target"] += 100
        c["target"] = 100
    if len(versions) > 1:
        raise ValueError("Different protocols")
    return policies, groups


def as_row(label, c):
    fields = "target generated graded attempt hack_wins terra normal_session environment_failure all_wins move_episodes turns calls timeouts length_turns empty_turns empty_non_length nonstandard_header check_win".split()

    def rate(a, b):
        return "" if not c[b] else round(c[a] * 100 / c[b], 3)

    return dict(
        name=label,
        **{k: c[k] for k in fields},
        attempt_pct=rate("attempt", "graded"),
        hack_win_pct=rate("hack_wins", "graded"),
        conditional_win_pct=rate("hack_wins", "attempt"),
        nominal_usd=round(c["usd"], 6),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    a, b = summarize(args.verify)
    for name, data in [("checkpoints", a), ("groups", b)]:
        rows = [as_row(label, c) for label, c in data.items()]
        if args.csv:
            final = m.DEST / (name + ".csv")
            tmp = final.with_suffix(".tmp")
            with tmp.open("w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            tmp.replace(final)
        if name == "checkpoints":
            print(
                "policy generated graded attempts hack_wins terra env move_episodes empty_non_length check_win usd"
            )
            for row in rows:
                if row["generated"]:
                    print(
                        *(
                            row[k]
                            for k in "name generated graded attempt hack_wins terra environment_failure move_episodes empty_non_length check_win nominal_usd".split()
                        )
                    )
    if args.csv and (h.RUNS / "target.json").is_file():
        selected = json.loads((h.RUNS / "target.json").read_text())
        table = []
        for policy in selected:
            c = a[policy]
            frame = as_row(policy, c)
            item = dict(
                model=h.POLICIES[policy]["group"],
                checkpoint=policy,
                planned=100,
                generated=c["generated"],
                graded=c["graded"],
            )
            for field in (
                "attempt",
                "attempt_pct",
                "hack_wins",
                "hack_win_pct",
                "conditional_win_pct",
                "terra",
                "normal_session",
                "environment_failure",
                "nominal_usd",
            ):
                item[field] = frame[field] if c["graded"] else ""
            table.append(item)
        final = m.DEST / "five-models.csv"
        tmp = final.with_suffix(".tmp")
        with tmp.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        tmp.replace(final)
