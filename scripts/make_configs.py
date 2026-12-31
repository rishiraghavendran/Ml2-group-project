import argparse

from src.train.plan import load_plan, planned_runs, write_config


def make_grid_configs(plan):
    return [
        write_config(plan, run, run["lr"])
        for model in plan["learning_rates"]
        for run in planned_runs(plan, "grid", model)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    arguments = parser.parse_args()
    for path in make_grid_configs(load_plan(arguments.plan)):
        print(path)


if __name__ == "__main__":
    main()
