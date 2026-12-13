"""Reproduce everything: simulate the experiment, read it out, validate the methods,
draw the figures and build the dashboard.  Usage: python run_all.py"""
from experiments import case_study, dashboard, figures, validation

if __name__ == "__main__":
    case_study.run()
    validation.run()
    figures.run()
    dashboard.main()
