# ENN lengthscales

`MBPANNMetric.lengthscales` returns one length per input coordinate. For metric weight `w[j]`, the length is `l[j] = 1 / sqrt(w[j])`. The squared distance between two inputs is `sum((dx / l)**2)`, using differences in the model's input units.

`Optimizer.lengthscales` returns the side multipliers used by TuRBO and MORBO. The optimizer fits the metric in unit-cube coordinates and divides each length by their geometric mean. The multipliers have product one. Multiply them by `bounds[:, 1] - bounds[:, 0]` to express the relative lengths in the original input units. Actual box widths also depend on the current trust-region length and clipping at the bounds.

The optimizer returns `None` before fitting, when weighting is disabled, or for a strategy without an ENN metric. A fitted metric with equal weights returns all ones, including before AUTO has accumulated 100 observations. Both Python properties have no setter.
