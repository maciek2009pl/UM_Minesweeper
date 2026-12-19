import argparse

from learn_minesweeper import DIFFICULTIES, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Model gra w minesweeper. (PPO)"
    )
    parser.add_argument(
        "games",
        nargs="?",
        type=int,
    )
    parser.add_argument(
        "--difficulty",
        choices=list(DIFFICULTIES),
        default="easy",
    )
    parser.add_argument("--model-path")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--model-version",
        choices=("latest", "best"),
    )
    model_group.add_argument(
        "--best",
        action="store_true",
    )
    parser.add_argument(
        "--render",
        action="store_true",
    )
    args = parser.parse_args()

    games = args.games
    if games is None:
        while True:
            try:
                games = int(input("Ile gier model powinien rozegrac? ").strip())
            except ValueError:
                print("Podaj poprawna liczbe.")
                continue
            if games > 0:
                break
            print("Podaj poprawna liczbe.")
    elif games <= 0:
        parser.error("Liczba musi byc integer")

    model_version = args.model_version
    if args.best:
        model_version = "best"
    if model_version is None:
        while True:
            model_version = input(
                "Wybierz model [latest/best] (default: latest): "
            ).strip().lower()
            if not model_version:
                model_version = "latest"
            if model_version in ("latest", "best"):
                break
            print("Wybierz model 'latest' or 'best'.")

    use_best = model_version == "best"
    print(f"Using {model_version} model.")

    summary = evaluate(
        episodes=games,
        render=args.render,
        difficulty=args.difficulty,
        model_path=args.model_path,
        use_best=use_best,
    )
    wins = int(summary["wins"])
    print(f"\nGry wygrane: {wins}/{games}")
    print(f"Procent wygranych: {summary['win_rate']:.1f}%")


if __name__ == "__main__":
    main()
