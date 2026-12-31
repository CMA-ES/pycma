"""Compare COCO data sets for one suite with the COCO postprocessor."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("data", nargs="+", type=Path, help="COCO data directories or archives")
    args = parser.parse_args(argv)
    for path in args.data:
        if not path.exists():
            parser.error("COCO data not found: {}".format(path))

    import cocopp

    cocopp.genericsettings.interactive_mode = False
    datasets = cocopp.main(
        ["--output-dir", str(args.output_dir.resolve())]
        + [str(path.resolve()) for path in args.data]
    )
    if isinstance(datasets, int):
        raise SystemExit(datasets)
    if not datasets:
        parser.error("no COCO data sets could be loaded")


if __name__ == "__main__":
    main()
