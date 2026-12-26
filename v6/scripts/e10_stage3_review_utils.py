#!/usr/bin/env python3
import re


def pair_id_to_seq(pair_id):
    m = re.fullmatch(r"S3P(\d{3})", str(pair_id))
    if not m:
        raise ValueError(f"invalid pair_id: {pair_id!r}")
    n = int(m.group(1))
    if not 1 <= n <= 150:
        raise ValueError(f"pair_id out of range: {pair_id!r}")
    return n
