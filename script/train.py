"""Training is deliberately deferred to Stage 2."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    parser.exit(2, "Stage 1 has no training objective. Policy training begins in Stage 2.\n")
