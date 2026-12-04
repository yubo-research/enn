from evals.harness.bounded_y import run_bounded


def evaluate() -> None:
    run_bounded("truncnorm_one_sided_lower")
