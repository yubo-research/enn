from evals.harness.bounded_y import run_bounded


def evaluate() -> None:
    run_bounded("poisson_lower", family="count")
