#!/usr/bin/env python3
"""Chạy tool tách nền: python tach_nen.py <file hoặc thư mục> -o <thư mục kết quả>"""
import sys

from design_tool.cli import main

if __name__ == "__main__":
    sys.exit(main())
