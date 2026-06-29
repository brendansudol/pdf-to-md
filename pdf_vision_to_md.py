#!/usr/bin/env python3
"""Compatibility wrapper for the renamed pdf_to_md module."""

from pdf_to_md import main


if __name__ == "__main__":
    raise SystemExit(main())
