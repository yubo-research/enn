# ENN lengthscales

`MBPANNMetric.lengthscales` returns one length per input coordinate. For metric weight `w[j]`, the length is `l[j] = 1 / sqrt(w[j])`. The squared distance between two inputs is `sum((dx / l)**2)`, using differences in the model's input units.

`Optimizer.lengthscales` returns the side multipliers used by TuRBO and MORBO. The optimizer fits the metric in unit-cube coordinates and divides each length by their geometric mean. The multipliers have product one. Multiply them by `bounds[:, 1] - bounds[:, 0]` to express the relative lengths in the original input units. Actual box widths also depend on the current trust-region length and clipping at the bounds.

The optimizer returns `None` before fitting, when weighting is disabled, or for a strategy without an ENN metric. A fitted metric with equal weights returns all ones, including before AUTO has accumulated 100 observations. Both Python properties have no setter.

## Trust-region side lengths

The trust-region side multipliers are proportional to `1/sqrt(w)`, normalized so their product is 1. An earlier formula used `1/w`, which squares the anisotropy. Weights `[1, 4]` then give sides `[2, 0.5]` instead of `[sqrt(2), 1/sqrt(2)]`.

That change was compared before keeping it. Each arm used `ENNSurrogateConfig(weighting=True)`, 30 seeds, a budget of 300 evaluations, and dimensions 10 and 30. The problems were an axis-scaled ellipsoid with coefficients in `{0.01, 0.1, 1, 10, 100}`, Ackley with half the coordinates ignored, and an isotropic sphere. The three arms were the old `1/w` sides, the `1/sqrt(w)` sides, and a cube. Final simple regret is the mean across seeds, with the standard error of that mean. `z` is the seed-paired difference (square-root minus old), divided by the standard error of that difference. A positive `z` means the square-root sides have higher regret.

| Problem | Dimension | n=200, old | n=200, sqrt | n=300, old | n=300, sqrt | z at 300 |
|---|---:|---:|---:|---:|---:|---:|
| Ellipsoid | 10 | 0.705 ± 0.091 | 0.664 ± 0.072 | 0.446 ± 0.067 | 0.465 ± 0.070 | +0.37 |
| Ellipsoid | 30 | 21.4 ± 1.73 | 12.2 ± 1.02 | 11.1 ± 0.84 | 6.57 ± 0.46 | −5.90 |
| Ackley, half inert | 10 | 0.720 ± 0.164 | 0.621 ± 0.160 | 0.577 ± 0.153 | 0.489 ± 0.137 | −0.79 |
| Ackley, half inert | 30 | 5.00 ± 0.14 | 4.80 ± 0.12 | 4.16 ± 0.13 | 3.70 ± 0.14 | −3.84 |
| Sphere | 10 | 0.00912 ± 0.00163 | 0.00938 ± 0.00239 | 0.000647 ± 0.000186 | 0.000651 ± 0.000105 | +0.02 |
| Sphere | 30 | 2.31 ± 0.18 | 2.12 ± 0.13 | 1.51 ± 0.13 | 1.29 ± 0.08 | −2.07 |

At 100 evaluations the three arms match, because AUTO has not yet learned unequal weights. The largest adverse paired gap for the square-root sides is +0.37 standard errors, on the 10-dimensional ellipsoid at 300 evaluations. That is inside the one-standard-error rule for keeping the change. On the 30-dimensional ellipsoid the square-root sides are better by 5.9 standard errors.

A cube was often as good as either shaped box, and better on several of these problems. The comparison above does not change the cube path. It only chooses between the two anisotropic formulas, and the code keeps `1/sqrt(w)`.
