import argparse

from src.train.plan import (
    config_path, load_plan, planned_runs, read_selection, read_summary, save_selection,
    update_overview, write_config,
)


def select_for_model(plan, model):
    runs = planned_runs(plan, "grid", model)
    scores = {}
    for run in runs:
        summary = read_summary(run["run_name"])
        if summary is None:
            return None
        scores[run["run_name"]] = summary["best_val_auroc_clean"]
    best = max(runs, key=lambda run: scores[run["run_name"]])
    return {
        "run_name": best["run_name"],
        "lr": best["lr"],
        "best_val_auroc_clean": scores[best["run_name"]],
        "at_grid_edge": best["lr"] in (runs[0]["lr"], runs[-1]["lr"]),
        "grid": scores,
    }


def select_learning_rates(plan, accept_edge=()):
    selection = read_selection()
    ready = []
    for model in plan["learning_rates"]:
        chosen = select_for_model(plan, model)
        runs = planned_runs(plan, "remaining", model)
        if chosen is None:
            selection.pop(model, None)
            print(f"{model}: grid is not finished")
        else:
            chosen["edge_accepted"] = model in accept_edge
            selection[model] = chosen
            print(f"{model}: best is {chosen['run_name']}, AUROC {chosen['best_val_auroc_clean']:.4f}")
        if chosen is None or (chosen["at_grid_edge"] and not chosen["edge_accepted"]):
            if chosen is not None:
                print(f"{model}: PAUSED, the best learning rate is at the edge of the grid")
            for run in runs:
                config_path(plan, run["run_name"]).unlink(missing_ok=True)
            continue
        for run in runs:
            write_config(plan, run, chosen["lr"])
        ready.append(model)
    save_selection(selection)
    update_overview(plan)
    return ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--accept-edge", nargs="*", default=[])
    arguments = parser.parse_args()
    ready = select_learning_rates(load_plan(arguments.plan), arguments.accept_edge)
    print(f"ready for the remaining runs: {ready}")


if __name__ == "__main__":
    main()
