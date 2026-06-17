DEPENDENCIES
numpy
scipy
pandas
matplotlib
cvxpy
highspy
networkx

DESCRIPTION

1) models
self explanatory
2) metric
formally defining the linear program
3) solver
the full MILP BnB solver for benchmarking
4) simulate
generates a scenario and runs the full solver on it
5) generate_scenario
used to generate scenarios, see arguments, has SEEDs now to improve cross testing
6) test_assignment
accepts an assignment matrix produced by a solver and benchmarks it against the full solver