import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

parser = argparse.ArgumentParser(description="Plot metrics from GuideLLM benchmark JSON files.")
parser.add_argument("--input-dir", type=Path, default=Path("benchmark-results"))
parser.add_argument("--output-dir", type=Path, default=Path("reports"))
args = parser.parse_args()

files = sorted(args.input_dir.glob("*.json"))
if not files:
    parser.error(f"No benchmark JSON files found in {args.input_dir}")

records = []
for path in files:
    with path.open(encoding="utf-8") as result_file:
        data = json.load(result_file)
    concurrency = int("".join(filter(str.isdigit, path.stem)))
    metrics = data["benchmarks"][0]["metrics"]
    records.append({
        "concurrency": concurrency,
        "throughput":  metrics["output_tokens_per_second"]["successful"]["mean"],
        "ttft_ms":     metrics["time_to_first_token_ms"]["successful"]["mean"], # ms
        "itl_ms":      metrics["inter_token_latency_ms"]["successful"]["mean"], # ms
        "e2e_ms":      1000 * metrics["request_latency"]["successful"]["mean"],
    })

df = pd.DataFrame(records).sort_values("concurrency")

sns.set_theme(style="whitegrid", context="talk")
plots = [
    ("throughput", "Output Throughput",   "tokens/sec", "throughput.png", ".2f"),
    ("ttft_ms",    "Time To First Token", "ms",         "ttft_ms.png",    ".2f"),
    ("itl_ms",     "Inter Token Latency", "ms",         "itl_ms.png",     ".2f"),
    ("e2e_ms",     "End-to-End Latency",   "ms",         "e2e_ms.png",     ",.0f"),
]

args.output_dir.mkdir(parents=True, exist_ok=True)
for metric, title, ylabel, outfile, label_format in plots:
    ax = sns.barplot(data=df, x="concurrency", y=metric)
    ax.set_title(title, pad=10)
    ax.set_xlabel("Concurrency")
    ax.set_ylabel(ylabel)
    # Extend y-axis limit by 15%
    ymax = df[metric].max()
    ax.set_ylim(0, ymax * 1.15)
    for bar in ax.patches:
        value = bar.get_height()
        ax.annotate(format(value, label_format),
                    (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", xytext=(0, 5), textcoords="offset points")
    plt.tight_layout()
    plt.savefig(args.output_dir / outfile, dpi=150)
    plt.close()

print("Saved:", [outfile for _, _, _, outfile, _ in plots])
