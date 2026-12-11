"""E1. A wrong bit and its residual. See benchmarks/README.md for the protocol."""

if __name__ == "__main__":
    if __package__:
        from .shared.catalog import run_numbered
    else:
        from shared.catalog import run_numbered

    run_numbered("E1")
