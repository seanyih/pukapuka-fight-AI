#!/usr/bin/env python3
"""Compare our tablebase probe with clausecker's own `dobutsu` program.

usage: compare_dobutsu_cli.py <test_tablebase binary> <dobutsu binary> <dobutsu.tb> [N]

`test_tablebase --dump N` prints random positions (clausecker notation) with our value;
each is fed to `dobutsu` ("setup ...", "show eval") and the answers are compared.
"""
import os
import subprocess
import sys


def our_to_cli(v: str) -> str:
    if v == "D":
        return "0"
    return ("#" if v[0] == "W" else "#-") + v[1:]


def main() -> int:
    test_bin, dobutsu_bin, tb = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
    dump = subprocess.run([test_bin, tb, "--dump", str(n)], check=True, capture_output=True, text=True).stdout
    rows = [line.split("\t") for line in dump.splitlines() if line.strip()]
    script = "".join(f"setup {cs}\nshow eval\n" for cs, _, _ in rows)
    env = dict(os.environ, DOBUTSU_TABLEBASE=tb, LANG="C", LC_ALL="C")
    out = subprocess.run([dobutsu_bin], input=script, capture_output=True, text=True, env=env).stdout
    evals = [tok for tok in (line.split(". ")[-1].strip() for line in out.splitlines())
             if tok == "0" or tok.startswith("#")]
    if len(evals) != len(rows):
        print(f"could not parse dobutsu output: {len(evals)} evals for {len(rows)} positions")
        return 2
    bad = 0
    for (cs, ours, pos), theirs in zip(rows, evals):
        if our_to_cli(ours) != theirs:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH {cs} ({pos}): ours {ours} dobutsu {theirs}")
    print(f"positions={len(rows)} mismatches={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
