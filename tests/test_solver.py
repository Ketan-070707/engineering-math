import unittest
import math
from solver import solve, residual, simpson

class MathTests(unittest.TestCase):
    def test_system_with_pivot(self):
        A = [[0,2],[1,1]]; b = [4,5]
        x = solve(A,b)
        self.assertEqual(x,[3,2]); self.assertAlmostEqual(residual(A,b,x),0)
    def test_three_variables(self):
        A = [[2,1,-1],[-3,-1,2],[-2,1,2]]; b = [8,-11,-3]
        for got,want in zip(solve(A,b),[2,3,-1]): self.assertAlmostEqual(got,want)
    def test_singular(self):
        with self.assertRaises(ValueError): solve([[1,2],[2,4]],[3,6])
    def test_simpson_exact_cubic(self):
        self.assertAlmostEqual(simpson(lambda x:x**3,0,2,10),4)
    def test_sine_and_reverse(self):
        self.assertAlmostEqual(simpson(math.sin,0,math.pi,100),2,places=7)
        self.assertAlmostEqual(simpson(lambda x:x*x,2,0),-8/3)
    def test_bad_intervals(self):
        with self.assertRaises(ValueError): simpson(math.sin,0,1,3)
