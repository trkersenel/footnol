# FOOTNOL

AI-powered football tactical intelligence, built from event data, tracking data and broadcast footage.

> **Status: Day 1, foundation in progress.** This README is expanded at the end of Day 1.

## Quick start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
pytest
```

## Data

Event data: [StatsBomb Open Data](https://github.com/hudl/open-data) (Hudl StatsBomb). Raw data is downloaded on demand and never committed. See `data/README.md`.
