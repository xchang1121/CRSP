import json

import torch

from experiment_config import experiment_output_dir


results_dir = experiment_output_dir("exp2_results")
p = torch.load(results_dir / "sp_A_heliospay_L128_ctxkl.pt", map_location="cpu", weights_only=True)
print("sp_A shape:", p.shape, "dtype:", p.dtype, "rms:", p.pow(2).mean().sqrt().item(), "max:", p.abs().max().item(), "nan:", torch.isnan(p).any().item())
with (results_dir / "results.json").open(encoding="utf-8") as results_file:
    res = json.load(results_file)
print("Saved run keys:", list(res["runs"].keys()))
for k in ["stage1_PA", "stage2_PA_PB", "stage3_PA_PB_PC", "single_PB", "single_PC"]:
    if k in res["runs"]:
        print(f"\n=== {k} ===")
        for dom in ["A_heliospay", "B_nvx418", "C_lithox9"]:
            d = res["runs"][k][dom]
            print(f"  {dom}: R={d['rules']}, F={d['facts']}")
            print(f"    rule_pred: {d['sample_rule_pred']!r}")
            print(f"    fact_pred: {d['sample_fact_pred']!r}")
