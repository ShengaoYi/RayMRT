"""Opt-in ablations, set before importing raymrt."""
import os
OPT = frozenset(filter(None, os.getenv("RAYMRT_OPT", "").split(",")))
