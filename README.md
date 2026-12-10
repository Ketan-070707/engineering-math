# Engineering Math Toolkit

Python numerical methods for engineering coursework: Gaussian elimination with partial pivoting, residual checks and composite Simpson integration.

## Run

Python 3.10+; no external dependencies.

```bash
python solver.py solve --matrix '[[2,1],[1,3]]' --rhs '[5,6]'
python solver.py integrate sin 0 3.141592653589793 --intervals 100
python -m unittest discover -s tests -v
```

The system returns x = [1.8, 1.4] and a residual close to zero. The integral approximates 2.

## Algorithms

Gaussian elimination selects the largest available pivot magnitude, swaps rows, eliminates entries below the diagonal and uses back-substitution. The maximum absolute residual measures the discrepancy between Ax and b. Near-zero pivot rejection is a heuristic, not a condition-number calculation.

Composite Simpson's rule divides an interval into an even number of subintervals and uses alternating weights 4 and 2 at interior samples.

## Limitations and development

Floating-point precision limits accuracy for poorly conditioned systems. Simpson integration is best suited to smooth functions.

This starter implementation was generated with AI assistance for a student portfolio. Future work: convergence plots, curvilinear integration and comparison against NumPy.
