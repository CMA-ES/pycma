"""Record a reproducible CMA-ES experiment on COCO benchmark suites."""

import argparse
import os
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def run_problem(problem, suite_name, budget, seed, kernels):
    """Spend at most budget objective evaluations on one observed problem."""
    import cma
    import numpy as np

    options = {"seed": seed, "verbose": -9}
    if problem.number_of_integer_variables:
        options["integer_variables"] = list(range(problem.number_of_integer_variables))
    if problem.number_of_integer_variables or suite_name == "bbob-boxed":
        options["bounds"] = [problem.lower_bounds, problem.upper_bounds]

    objective = problem
    if problem.number_of_objectives == 1:
        if problem.number_of_constraints:
            objective = cma.ConstrainedFitnessAL(problem, problem.constraint)
        optimizer = cma.CMAEvolutionStrategy(problem.initial_solution, 2, options)
    else:
        import comocma

        starts = np.random.default_rng(seed).uniform(
            problem.lower_bounds, problem.upper_bounds, (kernels, problem.dimension)
        )
        optimizer = comocma.Sofomore(
            comocma.get_cmas(starts, 2, options),
            reference_point=list(problem.largest_fvalues_of_interest),
            opts={"verb_disp": 0, "verb_log": 0},
        )

    while not optimizer.stop() and not problem.final_target_hit:
        remaining = budget - problem.evaluations
        if remaining <= 0:
            break
        solutions = optimizer.ask()
        if not len(solutions):
            break
        evaluated = solutions[:remaining]
        values = [objective(solution) for solution in evaluated]
        if len(evaluated) != len(solutions):
            break  # The observer records the partial batch without updating the optimizer.
        optimizer.tell(solutions, values)
        if objective is not problem:
            objective.update(optimizer)


def run_suite(suite_name, args):
    """Run all matching problem instances and write COCO observer data."""
    import cocoex

    suite = cocoex.Suite(suite_name, "", args.suite_options)
    try:
        count = len(suite)
        if count == 0:
            raise ValueError("no matching problems in {}".format(suite_name))
        observer = cocoex.Observer(
            suite_name,
            {
                "outer_folder": ".",
                "result_folder": suite_name,
                "algorithm_name": args.algorithm,
                "algorithm_info": "seed={}_budget_per_dim={}_kernels={}".format(
                    args.seed, args.budget, args.kernels
                ),
            },
        )
        evaluations = 0
        for index in range(count):
            problem = suite.get_problem(index, observer)
            try:
                run_problem(
                    problem, suite_name, args.budget * problem.dimension, args.seed, args.kernels
                )
                evaluations += problem.evaluations
                if args.verbose:
                    print("{}: {} evaluations".format(problem.id, problem.evaluations))
            finally:
                problem.free()
        label = "problem" if count == 1 else "problems"
        folder = Path(observer.result_folder).resolve()
        print(
            "{}: {} {}, {} evaluations. COCO data: {}".format(
                suite_name, count, label, evaluations, folder
            ),
            flush=True,
        )
    finally:
        suite.free()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", help="repeat to run multiple suites")
    parser.add_argument("--suite-options", default="", help="COCO problem filter")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--algorithm", required=True, help="label for this run in reports")
    parser.add_argument("--budget", type=positive_int, default=1000, help="evaluations per dimension")
    parser.add_argument("--seed", type=positive_int, default=42)
    parser.add_argument("--kernels", type=positive_int, default=5, help="biobjective CMA kernels")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="also print each problem ID and its evaluation count",
    )
    args = parser.parse_args(argv)

    import cma
    import cocoex

    suites = dict.fromkeys(args.suite or ["bbob", "bbob-biobj"])
    if args.seed >= 2**32:
        parser.error("--seed must be smaller than 2**32")
    for suite_name in suites:
        if suite_name not in cocoex.known_suite_names:
            parser.error("unknown COCO suite: {}".format(suite_name))
        if (args.output_dir / suite_name).exists():
            parser.error("output already exists: {}".format(args.output_dir / suite_name))

    print("CMA {} from {}".format(cma.__version__, cma.__file__), flush=True)
    # COCO's native logger expects paths relative to the working directory.
    start_dir = Path.cwd()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_level = cocoex.log_level()
    os.chdir(args.output_dir)
    try:
        # The observer also announces the result directory at the info level.
        if not args.verbose and log_level in ("info", "debug"):
            cocoex.log_level("warning")
        for suite_name in suites:
            run_suite(suite_name, args)
    finally:
        os.chdir(start_dir)
        cocoex.log_level(log_level)


if __name__ == "__main__":
    main()
