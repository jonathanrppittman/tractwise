"""Command-line entry point. Subcommands are added as phases land."""

import argparse
from pathlib import Path

from tractwise import __version__


def _download(args: argparse.Namespace) -> None:
    from tractwise.data.download import download

    counts = {"trainset": args.train, "validset": args.valid, "testset": args.test}
    download(
        args.root, {k: v for k, v in counts.items() if v > 0}, workers=args.workers
    )


def _preprocess(args: argparse.Namespace) -> None:
    from tractwise.data.cache import CacheConfig, build_cache

    cfg = CacheConfig(n_points=args.n_points, seed=args.seed)
    build_cache(args.root, args.cache, args.splits, cfg, workers=args.workers)


def _train(args: argparse.Namespace) -> None:
    from tractwise.train import load_config, train

    cfg = load_config(args.config, seed=args.seed, epochs=args.epochs)
    out = args.out or Path("runs") / Path(args.config).stem / f"seed{cfg['seed']}"
    print(train(cfg, out, device=args.device))


def _predict(args: argparse.Namespace) -> None:
    from tractwise.predict import predict_split

    predict_split(args.cache, args.split, args.runs, args.out, device=args.device)


def _baseline(args: argparse.Namespace) -> None:
    from tractwise.baseline import run_recobundles

    run_recobundles(args.cache, args.out, split=args.split, workers=args.workers)


def _evaluate(args: argparse.Namespace) -> None:
    from tractwise.evaluate import evaluate

    rb_dir = args.recobundles if args.recobundles.is_dir() else None
    evaluate(args.predictions, args.out, rb_dir=rb_dir, data_root=args.root,
             split=args.split)  # fmt: skip
    print((args.out / "tables.md").read_text())


def _figures(args: argparse.Namespace) -> None:
    from tractwise.figures import make_figures

    make_figures(args.predictions, args.results, data_root=args.root,
                 map_subject=args.subject)  # fmt: skip


def _animate(args: argparse.Namespace) -> None:
    from tractwise.viz.comet import CometConfig, animate

    pred_file = args.predictions
    if pred_file.is_dir():
        pred_file = sorted(pred_file.glob("sub-*.npz"))[0]
    cfg = CometConfig(
        n_streamlines=args.n_streamlines, seconds=args.seconds,
        size=tuple(args.size), seed=args.seed,
    )  # fmt: skip
    print(f"Saved {animate(pred_file, args.out, cfg)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tractwise", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("download", help="download TractoInferno subjects")
    p.add_argument("--root", type=Path, default=Path("data/tractoinferno"))
    p.add_argument("--train", type=int, default=5, help="number of train subjects")
    p.add_argument("--valid", type=int, default=2, help="number of valid subjects")
    p.add_argument("--test", type=int, default=2, help="number of test subjects")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=_download)

    p = sub.add_parser("preprocess", help="resample, label and cache streamlines")
    p.add_argument("--root", type=Path, default=Path("data/tractoinferno"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--splits", nargs="+", default=["trainset", "validset", "testset"])
    p.add_argument("--n-points", type=int, default=32)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_preprocess)

    p = sub.add_parser("train", help="train one ensemble member")
    p.add_argument("--config", type=Path, default=Path("configs/pointnet.yaml"))
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--out", type=Path, help="default: runs/<config>/seed<seed>")
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=_train)

    p = sub.add_parser("predict", help="run the ensemble and save uncertainty")
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--split", default="testset")
    p.add_argument("--runs", type=Path, default=Path("runs/pointnet"))
    p.add_argument("--out", type=Path, default=Path("outputs/predictions"))
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=_predict)

    p = sub.add_parser("baseline", help="label test streamlines with RecoBundles")
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--split", default="testset")
    p.add_argument("--out", type=Path, default=Path("outputs/recobundles"))
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=_baseline)

    p = sub.add_parser("evaluate", help="metrics, uncertainty analysis, comparison")
    p.add_argument("--predictions", type=Path, default=Path("outputs/predictions"))
    p.add_argument("--recobundles", type=Path, default=Path("outputs/recobundles"))
    p.add_argument("--out", type=Path, default=Path("outputs/results"))
    p.add_argument("--root", type=Path, default=Path("data/tractoinferno"))
    p.add_argument("--split", default="testset", help="split the predictions are on")
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("figures", help="calibration, uncertainty and map figures")
    p.add_argument("--predictions", type=Path, default=Path("outputs/predictions"))
    p.add_argument("--results", type=Path, default=Path("outputs/results"))
    p.add_argument("--root", type=Path, default=Path("data/tractoinferno"))
    p.add_argument("--subject", help="subject for the uncertainty map")
    p.set_defaults(func=_figures)

    p = sub.add_parser("animate", help="comet animation of one subject")
    p.add_argument(
        "--predictions", type=Path, default=Path("outputs/predictions"),
        help="a subject's prediction .npz, or a directory (first subject)",
    )  # fmt: skip
    p.add_argument("--out", type=Path, default=Path("outputs/results/comet.mp4"))
    p.add_argument("--n-streamlines", type=int, default=8000)
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_animate)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
