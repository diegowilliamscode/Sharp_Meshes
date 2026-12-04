#!/usr/bin/env bash
# One-shot: fetch and score any finished group1 meshes (see score_group1.py; --watch N to keep polling).
exec .venv/bin/python pilot/results/score_objects_tests/group1/score_group1.py "$@"
