import argparse
import os

import pandas as pd
import torch


def get_args():
    parser = argparse.ArgumentParser(
        description="Convert unitig presence/absence to node features"
    )
    parser.add_argument(
        "--unitig_query_results", type=str, help="Results from unitig-caller query"
    )
    parser.add_argument(
        "--unitig_list", type=str, help="File path to the reference unitig list"
    )
    parser.add_argument("--isolate_ids", type=str, help="Isolate IDs")
    parser.add_argument("--outdir", type=str, help="Output directory")
    args = parser.parse_args()
    return args


def main():
    args = get_args()

    if not os.path.isfile(args.unitig_query_results) or os.path.getsize(args.unitig_query_results) == 0:
        raise ValueError(
            f"unitig-caller results are missing or empty: {args.unitig_query_results}"
        )

    os.makedirs(args.outdir, exist_ok=True)
    isolate_ids = [isolate_id.strip() for isolate_id in args.isolate_ids.split(",")]

    ref_unitigs = pd.read_csv(args.unitig_list, header=0)
    unitigs = ref_unitigs["unitig"].astype(str).str.lower().tolist()
    requested_ids = set(isolate_ids)
    calls_by_isolate = {isolate_id: set() for isolate_id in isolate_ids}

    # Read the calls file once. Reopening and scanning it for every isolate is
    # needlessly expensive for large cohorts.
    with open(args.unitig_query_results, "r") as calls_file:
        for line in calls_file:
            unitig, separator, isolate_calls = line.partition("|")
            if not separator:
                continue
            unitig = unitig.strip().lower()
            for call in isolate_calls.split():
                isolate_id = call.rsplit(":", 1)[0]
                if isolate_id in requested_ids:
                    calls_by_isolate[isolate_id].add(unitig)

    any_presence = any(calls_by_isolate.values())
    if not any_presence:
        raise ValueError(
            "No selected unitigs were found in any isolate; refusing to keep all-zero features."
        )

    for isolate_id, present_unitigs in calls_by_isolate.items():
        presence = [float(unitig in present_unitigs) for unitig in unitigs]
        torch.save(
            torch.Tensor(presence),
            os.path.join(args.outdir, f"{isolate_id}.pt"),
        )


if __name__ == "__main__":
    main()
