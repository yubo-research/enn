from evals.harness.bounded_y import run_bounded


def evaluate() -> None:
    run_bounded("binomial", family="count")
