"""Apply a paired validation rule using non-overlapping blocks of window starts."""
import csv
import itertools
import json

import numpy as np

from production import DATA


def main():
    with (DATA / "B.csv").open() as f:
        rows = list(csv.DictReader(f))
    results = []
    for key, group in itertools.groupby(rows, key=lambda row: tuple(row[k] for k in ("n", "L", "chi", "target_seed"))):
        valid = [r for r in group if r["status"] == "ok"]
        losses = {int(r["bond_cap"]): np.array(json.loads(r["validation_windows"])) for r in valid}
        if not losses:
            continue
        best = min(losses, key=lambda b: (losses[b].mean(), b))
        eligible = []
        for bond, val in sorted(losses.items()):
            diff = val-losses[best]
            # Window starts in each block span L+1 consecutive sites. Use all complete blocks.
            width = int(key[1])+1
            complete = diff[:len(diff)//width*width].reshape(-1, width).mean(axis=1)
            se = complete.std(ddof=1)/np.sqrt(len(complete))
            if diff.mean() <= 2*se:
                eligible.append(bond)
        selected = min(eligible)
        chosen, = (r for r in valid if int(r["bond_cap"]) == selected)
        row = dict(zip(("n", "L", "chi", "seed"), key))
        row.update(best_kl=best, eligible=" ".join(map(str, eligible)), selected=selected,
                   selected_fidelity=chosen["fidelity"], selected_heldout_kl=chosen["heldout_kl"])
        results.append(row)
    with (DATA / "B-selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
