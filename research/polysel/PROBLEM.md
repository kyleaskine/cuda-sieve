# Polynomial selection for the Number Field Sieve, restated as a purely mathematical problem

Written 2026-12-08 by the coordinator. Every constraint below is a question for a separate agent: is it necessary?

## Notation
N is an odd composite integer, not a prime power, of 100 to 250 decimal digits (trial division already done).
For a polynomial h in Z[x] of degree e, the binary form is H(a,b) = b^e * h(a/b). For a pair of integers (a,b) with
gcd(a,b) = 1, H(a,b) is an integer; for f, g below, F(a,b) = Norm(a - b*alpha) up to the leading coefficient, where
alpha is a root of f.
"Smooth" means: all prime factors of the integer are at most a bound B, except for at most a few primes below a larger
bound L (the "large primes"). Pr[ H(a,b) smooth ] is the usual heuristic (Dickman's function of log|H(a,b)| / log B,
corrected by the local root densities of h, called alpha(h) by Murphy).

## Problem A (what we want)
Find a pair of polynomials (f, g) and a bounded region R in the (a,b)-plane of area S, with the shape (skew) of R
free, that together maximise the expected yield per unit of area

    Y(f, g, R) = (1/S) * sum over integer (a,b) in R, gcd(a,b)=1, of  Pr[ F(a,b) smooth ] * Pr[ G(a,b) smooth ],

subject to the following eight constraints. Equivalently: for a required number of smooth pairs, minimise the total
cost = (cost of finding (f,g)) + (cost of enumerating the area of R that yields that many pairs).

* C1 (common root). There is an integer m with f(m) = g(m) = 0 (mod N).
* C2 (linear second polynomial). deg g = 1 (and deg f = d, with d in 4..8 depending on the size of N).
* C3 (irreducibility). f is irreducible over Q; f and g are primitive.
* C4 (integer coefficients). f and g lie in Z[x].
* C5 (two parameters, one region). Relations are pairs of integers (a,b), coprime, taken from the one region R
  for both polynomials, so F and G are binary forms in two variables.
* C6 (one pair). Exactly two polynomials are used.
* C7 (two-sided smoothness). A pair (a,b) counts only if F(a,b) and G(a,b) are both smooth over the same bound.
* C8 (cheap search). Finding (f,g) costs at most a small fraction (about 3 to 12 percent) of the cost of sieving R.

## Why the problem is posed this way (what the constraints are for, in the standard algorithm)
From many pairs (a,b) with F(a,b)*G(a,b) smooth, linear algebra over F_2 finds a subset whose products are squares on
both sides; the ring map Z[alpha] -> Z/N, alpha -> m (needs C1, C3, C4) turns the algebraic square into a square mod
N, and the rational side gives a square in Z; the two squares agree mod N, giving X^2 = Y^2 (mod N), and
gcd(X - Y, N) is a factor with probability at least 1/2. Linear g (C2) makes the second side an ordinary integer.
Smoothness (C7) is what makes the linear algebra small enough to do. Everything else is a convenience of the
standard algorithm or a cost limit.

## What is known and needed from the problem as posed
* Resultant bound: for f, g with a common root mod N and Res(f,g) != 0, |Res(f,g)| >= N, hence
  ||f||^{deg g} * ||g||^{deg f} is at least about N. With C2 and base-m expansion, coefficients of f are about
  N^{1/(d+1)}.
* Asymptotically the best known heuristic cost is L_N[1/3, (64/9)^{1/3}] = L_N[1/3, 1.923] with one pair (C6) and
  L_N[1/3, 1.902] with many polynomials (Coppersmith 1993, which relaxes C6).
* In practice the search (C8) costs about 3 to 12 percent of the job, and doing 3 times more search buys about 9 to 11
  percent in Murphy E against window 0 (our own measurement, c110 to c135).
  CORRECTION 2026-12-08 (found by the C8 agent): the 3x polynomials equal the best 1x window, so against the mean of the
  1x windows the gain is about +7.5 percent (se 1.9, four sizes). See `CONSTRAINTS_SUMMARY.md`.
