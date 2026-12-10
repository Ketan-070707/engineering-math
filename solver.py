"""Numerical methods: Gaussian elimination and composite Simpson integration."""
import argparse
import json
import math


def solve(matrix, rhs, tolerance=1e-12):
    """Solve Ax=b using Gaussian elimination with partial pivoting."""
    n = len(matrix)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in matrix):
        raise ValueError('A must be a nonempty square matrix and b must match it')
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Tolerance must be finite and positive')
    a = [[float(v) for v in row] + [float(b)] for row, b in zip(matrix, rhs)]
    if not all(math.isfinite(v) for row in a for v in row):
        raise ValueError('All inputs must be finite')
    scale = max(abs(v) for row in a for v in row[:-1])
    if scale == 0:
        raise ValueError('Singular matrix')
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[pivot][k]) <= tolerance*scale:
            raise ValueError('Singular or numerically ill-conditioned matrix')
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k+1, n):
            factor = a[i][k]/a[k][k]
            for j in range(k+1, n+1):
                a[i][j] -= factor*a[k][j]
            a[i][k] = 0.0
    x = [0.0]*n
    for i in range(n-1, -1, -1):
        x[i] = (a[i][-1]-sum(a[i][j]*x[j] for j in range(i+1, n)))/a[i][i]
    return x


def residual(matrix, rhs, x):
    return max(abs(sum(v*w for v,w in zip(row,x))-b) for row,b in zip(matrix,rhs))


def simpson(f, a, b, intervals=100):
    """Approximate the signed integral of f from a to b."""
    if not isinstance(intervals, int) or intervals < 2 or intervals % 2:
        raise ValueError('Intervals must be a positive even integer >= 2')
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError('Bounds must be finite')
    if a == b:
        return 0.0
    h = (b-a)/intervals
    values = [f(a+i*h) for i in range(intervals+1)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Function must be finite at all sample points')
    return h/3*(values[0]+values[-1]+4*sum(values[1:-1:2])+2*sum(values[2:-1:2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('solve'); s.add_argument('--matrix', required=True); s.add_argument('--rhs', required=True)
    i = sub.add_parser('integrate'); i.add_argument('function', choices=['sin','cos','exp','square','cube']); i.add_argument('a',type=float); i.add_argument('b',type=float); i.add_argument('--intervals',type=int,default=100)
    args = p.parse_args()
    try:
        if args.command == 'solve':
            A = json.loads(args.matrix); b = json.loads(args.rhs)
            x = solve(A,b)
            print(json.dumps({'solution':x,'max_abs_residual':residual(A,b,x)}, indent=2))
        else:
            f = {'sin':math.sin,'cos':math.cos,'exp':math.exp,'square':lambda x:x*x,'cube':lambda x:x**3}[args.function]
            print(simpson(f,args.a,args.b,args.intervals))
    except (ValueError, TypeError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
