#!/usr/bin/env python3

import sys

for line in sys.stdin:
    sentiment = line.strip()

    if sentiment in ["Positive", "Negative", "Neutral"]:
        print(f"{sentiment}\t1")
