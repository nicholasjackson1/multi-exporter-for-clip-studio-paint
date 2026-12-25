"""Summarize controlled component evidence without retaining output paths."""
import argparse
import collections
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.run / "results.json").read_text())
    lookup = {(r.get("duration_ns"), r.get("repetition"), r.get("instrumented")): r for r in rows}
    groups = collections.defaultdict(list)
    for path in args.run.glob("runs/*/*/result.json"):
        row = json.loads(path.read_text())
        consolidated = lookup.get((row.get("duration_ns"), row.get("repetition"), row.get("instrumented")))
        if consolidated is None:
            continue
        profile = path.with_name("performance.json")
        report = json.loads(profile.read_text()) if profile.exists() else {}
        groups[(consolidated["fixture"], tuple(consolidated["formats"]),
            row["instrumented"], row["warmup"])].append((row, report))
    summaries = []
    for (fixture, formats, mode, warmup), entries in sorted(groups.items()):
        resources = [p["resources"] for _, p in entries if p.get("resources", {}).get("available")]
        names = set().union(*(p.get("stages", {}) for _, p in entries))
        stages = {name: {kind + "_median_ms": statistics.median(
            p.get("stages", {}).get(name, {}).get(kind + "_ns", 0) / 1e6 for _, p in entries)
            for kind in ("inclusive", "exclusive")} for name in sorted(names)}
        latencies = [r["first_output_ns"] / 1e6 for r, _ in entries if r.get("first_output_ns") is not None]
        summaries.append({"fixture": fixture, "formats": formats, "instrumented": mode,
            "warmup": warmup, "runs": len(entries), "status_counts": dict(collections.Counter(r["status"] for r, _ in entries)),
            "median_ms": statistics.median(r["duration_ns"] / 1e6 for r, _ in entries),
            "worst_ms": max(r["duration_ns"] / 1e6 for r, _ in entries),
            "first_output_median_ms": statistics.median(latencies) if latencies else None,
            "sampled_peak_bytes_max": {group: {metric: max(x["sampled_peak_bytes"][group][metric] for x in resources)
                for metric in ("working_set", "private")} for group in ("main", "children", "tree")} if resources else None,
            "temporary_disk_peak_bytes_max": max((x["temporary_disk_peak_bytes"] for x in resources), default=None),
            "observed_cpu_seconds_median": statistics.median(x["observed_deltas"]["cpu_seconds"] for x in resources) if resources else None,
            "observed_read_bytes_max": max((x["observed_deltas"]["read_bytes"] for x in resources), default=None),
            "observed_write_bytes_max": max((x["observed_deltas"]["write_bytes"] for x in resources), default=None),
            "observed_faults_max": max((x["observed_deltas"]["faults"] for x in resources), default=None),
            "stages": stages})
    (args.run / "aggregate.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "groups": len(summaries),
        "statuses": dict(collections.Counter(row["status"] for row in rows))}))


if __name__ == "__main__":
    main()
