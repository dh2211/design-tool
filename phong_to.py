#!/usr/bin/env python3
"""Chạy tool phóng to: python phong_to.py <file hoặc thư mục> -o <thư mục kết quả>"""
import sys

from design_tool.cli_upscale import main

if __name__ == "__main__":
    sys.exit(main())
