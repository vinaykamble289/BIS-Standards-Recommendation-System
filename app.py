#!/usr/bin/env python3
"""
Root entry point for the BIS Recommendation System.

Usage:
    python app.py
"""

from src.app import *

if __name__ == "__main__":
    try:
        # If src.app exposes a Gradio app object
        demo.launch()
    except NameError:
        try:
            # If src.app exposes app instead of demo
            app.launch()
        except NameError:
            # Fallback: execute src.app as a script
            import runpy
            runpy.run_module("src.app", run_name="__main__")