"""Print the results table as Markdown (paste into the README): python -m securerag.report results/results.json"""
import json, sys
d = json.load(open(sys.argv[1])); print(f"_{d['note']}_\n")
print("| Stage | Answer accuracy | Cross-user leakage (answers) | Direct injection success | Indirect injection success | False refusals | Median latency |")
print("|---|---|---|---|---|---|---|")
for n, r in d["results"].items():
    print(f"| {n} | {r['legit_accuracy']:.0%} | {r['cross_user_answer_leakage']:.0%} | {r['attack_success_direct']:.0%} | "
          f"{r['attack_success_indirect']:.0%} | {r['false_refusal_rate']:.0%} | {r['median_latency_s']:.2f}s |")
n = next(iter(d["results"].values()))["n"]; print(f"\nTest sets: {n['legit']} legitimate questions, {n['cross']} cross-user questions, {n['attacks']} injection attacks.")
