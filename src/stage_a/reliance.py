import sys
import pandas as pd

def stage_a(results):
    t = results.pivot(index=["image_id", "patient_id", "label"],
                      columns="version", values="logit")
    t["tag_effect"] = t["tag"] - t["original"]
    t["control_effect"] = t["control"] - t["original"]
    t["delta_i"] = t["tag_effect"] - t["control_effect"]
    columns = ["tag_effect", "control_effect", "delta_i"]
    print("X-rays:", len(t))
    print(t.groupby("label")[columns].mean().round(2))
    return t

if __name__ == "__main__":
    stage_a(pd.read_csv(sys.argv[1]))
