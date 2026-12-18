#!/usr/bin/env python3
"""Convenience entry point to reproduce all FairChain-MAS experiments and polished figures."""
from sim_fairness_housing import run_all_experiments
from polish_figures import draw_architecture_diagram, replot_fig3_and_fig4

if __name__ == "__main__":
    run_all_experiments()
    draw_architecture_diagram()
    replot_fig3_and_fig4()
