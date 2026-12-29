from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in [
        "evals/datasets/coding",
        "evals/datasets/research",
        "logs",
        "workspace",
    ]:
        path = root / rel
        path.mkdir(parents=True, exist_ok=True)
        print(f"ready: {path}")


if __name__ == "__main__":
    main()
