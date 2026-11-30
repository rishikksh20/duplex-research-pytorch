"""Pin an explicitly selected native HF text encoder for optional semantic observations."""

import argparse
import json

from core.utils.model_cache import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", help="Immutable HF commit; otherwise resolve and pin once")
    parser.add_argument("--dimension", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.dimension <= 512:
        parser.error("dimension must be between 1 and 512")
    record = snapshot(args.model_id, revision=args.revision)
    print(
        json.dumps(
            {
                "policy": {
                    "record": True,
                    "semantic_dim": args.dimension,
                    "semantic_checkpoint": record["path"],
                    "semantic_model_id": args.model_id,
                    "semantic_revision": record["revision"],
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
