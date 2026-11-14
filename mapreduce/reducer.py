#!/usr/bin/env python3

import sys

current_sentiment = None
total = 0

for line in sys.stdin:
    line = line.strip()
    sentiment, count = line.split("\t")

    count = int(count)

    if current_sentiment == sentiment:
        total += count
    else:
        if current_sentiment is not None:
            print(f"{current_sentiment}\t{total}")

        current_sentiment = sentiment
        total = count

if current_sentiment is not None:
    print(f"{current_sentiment}\t{total}")
