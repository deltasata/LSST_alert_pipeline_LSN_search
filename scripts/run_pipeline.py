#!/usr/bin/env python
"""Run the whole archive pipeline: Set A -> Set B -> the data for Set B.

    python scripts/run_pipeline.py                       # everything, defaults
    python scripts/run_pipeline.py --parts AB            # stop after Set B
    python scripts/run_pipeline.py --backend fink_xmatch --delivery <dir>
    python scripts/run_pipeline.py --max-objects 1000    # Part C on a sample

Every option defaults to the value in `config/pipeline.yaml`. README.md
describes what each part does.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astropy.time import Time

from lenssn import associate, bulk, checkpoint, parta, partb
from lenssn.alert_counts import TAI_MINUS_UTC_S
from lenssn.config import load_config
from lenssn.logging_utils import configure_logging
from lenssn.sources.lasair_rest import LasairRestSource


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", type=Path, default=None, help="pipeline.yaml (default: config/pipeline.yaml)"
    )
    ap.add_argument("--parts", default="ABC", help="which parts to run: A, AB, ABC, BC, C ...")
    ap.add_argument(
        "--night", default=date.today().isoformat(), help="checkpoint label, YYYY-MM-DD"
    )
    ap.add_argument(
        "--backend", default=None, help="Part B route: pittgoogle | alerce | fink | fink_xmatch"
    )
    ap.add_argument("--strategy", default=None, help="Pitt-Google only: pairs | cone | pixels")
    ap.add_argument("--method", default=None, help="object (Method 1) | alert (Method 2)")
    ap.add_argument(
        "--delivery", type=Path, default=None, help="fink_xmatch only: the finkctl output directory"
    )
    ap.add_argument("--product", default="full", help="Part C: lightcurves | full | forced")
    ap.add_argument(
        "--stamp-route",
        default=None,
        help="Part C, full product: fink | pittgoogle | lasair | ampel. Default: partc.full_route",
    )
    ap.add_argument(
        "--max-objects", type=int, default=None, help="Part C: first N Set B objects only"
    )
    ap.add_argument("--force", action="store_true", help="redo a part whose output already exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    configure_logging(cfg.logging.level)
    if args.method:
        cfg = cfg.model_copy(
            update={"associate": cfg.associate.model_copy(update={"spatial_method": args.method})}
        )
    parts = args.parts.upper()
    setb_root = cfg.paths.candidates / "setb"
    started = time.perf_counter()

    # ---- Part A: Set A from Lasair -------------------------------------
    seta_path = cfg.paths.candidates / f"seta_{args.night}.parquet"
    if "A" in parts:
        end_utc = datetime.now(UTC)
        start_utc = end_utc - timedelta(days=cfg.sherlock_filter.first_detection_within_days)
        if seta_path.is_file() and not args.force:
            print(f"Part A: {seta_path} exists; use --force to refetch")
        elif cfg.sherlock_filter.detection_count_from == "pittgoogle":
            frame, summary = parta.build_seta(cfg, start_utc, end_utc)
            seta_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(seta_path, index=False)
            print(
                f"Part A: {len(frame):,} objects (A0 {summary['a0_objects']:,}, "
                f"{summary['lasair_calls']} Lasair calls) -> {seta_path}"
            )
        else:
            source = LasairRestSource(cfg)
            tai = TAI_MINUS_UTC_S / 86400.0  # Lasair's times are TAI
            start_mjd = Time(start_utc).mjd + tai
            end_mjd = Time(end_utc).mjd + tai
            if cfg.sherlock_filter.detection_count_from == "alerce":
                from lenssn.sources.recount import fetch_candidates_recounted

                frame, _ = fetch_candidates_recounted(
                    cfg, start_mjd=start_mjd, end_mjd=end_mjd, source=source
                )
            else:
                frame = source.fetch_candidates(start_mjd=start_mjd, end_mjd=end_mjd)
            seta_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(seta_path, index=False)
            print(f"Part A: {len(frame):,} objects in {source.calls_used} call(s) -> {seta_path}")

    # ---- Part B: Set A -> Set B ----------------------------------------
    if "B" in parts:
        if not seta_path.is_file():
            found = sorted(cfg.paths.candidates.glob("seta_*.parquet"))
            if not found:
                print("Part B: no Set A. Run with --parts A first.")
                return 1
            seta_path = found[-1]
        import pandas as pd

        set_a = pd.read_parquet(seta_path)
        backend = partb.get_backend(args.backend, config=cfg)
        extra = {}
        if args.strategy:
            extra["strategy"] = args.strategy
        if args.delivery:
            extra["delivery"] = args.delivery
        method = cfg.associate.spatial_method
        print(f"Part B: {len(set_a):,} objects through {backend.name}, method {method}")
        result = backend.run(set_a, config=cfg, progress=True, **extra)
        checkpoint.write_night(
            result.setb,
            setb_root,
            args.night,
            force=True,
            backend=backend.name,
            **associate.setb_summary(result.setb),
        )
        part_dir = checkpoint.partition_dir(setb_root, args.night)
        result.pairs.to_parquet(part_dir / "pairs.parquet", index=False)
        result.groups.to_parquet(part_dir / "groups.parquet", index=False)
        summary = associate.setb_summary(result.setb)
        print(
            f"Part B: Set B {summary['n_set_b']:,} objects "
            f"(X {summary['n_X']:,}, Y {summary['n_Y']:,}), "
            f"{summary['n_ties']:,} ties -> {part_dir}"
        )

    # ---- Part C: the data for Set B ------------------------------------
    if "C" in parts:
        if not checkpoint.is_complete(checkpoint.partition_dir(setb_root, args.night)):
            print(f"Part C: no completed Set B for {args.night}")
            return 1
        set_b = checkpoint.read_night(setb_root, args.night)
        out_dir = cfg.paths.raw / f"setb_night={args.night}"
        if args.product == "lightcurves":
            path = bulk.download_lightcurves(set_b, config=cfg, out_dir=out_dir, force=args.force)
            print(f"Part C: light curves -> {path}")
        elif args.product == "forced":
            path = bulk.download_forced_photometry(
                set_b, config=cfg, out_dir=out_dir, force=args.force
            )
            print(f"Part C: forced photometry -> {path}")
        else:
            stats = bulk.download_full_alerts(
                set_b,
                config=cfg,
                out_dir=out_dir,
                route=args.stamp_route,
                max_objects=args.max_objects,
                force=args.force,
            )
            print(
                f"Part C: {stats['detections']:,} detections, stamps {stats['stamps']} -> {out_dir}"
            )

    print(f"\ndone in {(time.perf_counter() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
