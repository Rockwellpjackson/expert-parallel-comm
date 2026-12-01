"""Generate publication-quality charts from benchmark CSVs for slides and report.

    python plot_results.py --results ../results --ranks 2 --out ../figures
"""
import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 160,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "fused_v2_1kern":  "#1f77b4",
    "fused_v1_float4": "#2ca02c",
    "fused_v0_scalar": "#9467bd",
    "nccl":            "#d62728",
    "naive":           "#ff7f0e",
}
LABELS = {
    "fused_v2_1kern":  "Fused P2P (1-kernel, float4)",
    "fused_v1_float4": "Fused P2P (3-kernel, float4)",
    "fused_v0_scalar": "Fused P2P (3-kernel, scalar)",
    "nccl":            "Full NCCL Pipeline",
    "naive":           "Naive NCCL Baseline",
}


def plot_latency_and_speedup(df: pd.DataFrame, ranks: int, out_dir: str, H: int = 4096, K: int = 2):
    sub = df[(df["H"] == H) & (df["K"] == K) & (df["routing"] == "uniform")]
    if sub.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    for b in ["fused_v2_1kern", "nccl", "naive"]:
        d = sub[sub["backend"] == b].sort_values("T")
        if d.empty:
            continue
        ax1.loglog(d["T"], d["median_us"], marker="o", linewidth=2.2,
                   color=COLORS[b], label=LABELS[b])
        ax1.fill_between(d["T"], d["p10_us"], d["p90_us"], color=COLORS[b], alpha=0.12)

    ax1.set_xlabel("Tokens per GPU (T)")
    ax1.set_ylabel("Median Step Latency (µs)")
    ax1.set_title(f"Dispatch Latency ({ranks} GPUs, K={K}, H={H})")
    ax1.legend()

    # Speedup panel
    piv = sub.pivot(index="T", columns="backend", values="median_us").sort_index()
    if "fused_v2_1kern" in piv and "nccl" in piv:
        sp_nccl = piv["nccl"] / piv["fused_v2_1kern"]
        ax2.semilogx(sp_nccl.index, sp_nccl.values, marker="o", linewidth=2.2,
                     color=COLORS["nccl"], label="vs Full NCCL")
    if "fused_v2_1kern" in piv and "naive" in piv:
        sp_naive = piv["naive"] / piv["fused_v2_1kern"]
        ax2.semilogx(sp_naive.index, sp_naive.values, marker="s", linewidth=2.2,
                     color=COLORS["naive"], label="vs Naive NCCL")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    ax2.set_xlabel("Tokens per GPU (T)")
    ax2.set_ylabel("Speedup (×)")
    ax2.set_title(f"Fused P2P Speedup Over NCCL ({ranks} GPUs)")
    ax2.legend()

    plt.tight_layout()
    out = os.path.join(out_dir, f"fig1_latency_speedup_{ranks}gpu_K{K}.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_stages(df: pd.DataFrame, ranks: int, out_dir: str):
    if df.empty:
        return
    Ts = sorted(df["T"].unique())
    # Pick up to 4 representative Ts
    if len(Ts) > 4:
        Ts = [Ts[0], Ts[len(Ts)//3], Ts[(2*len(Ts))//3], Ts[-1]]

    fig, axes = plt.subplots(1, len(Ts), figsize=(3.4 * len(Ts), 4.4))
    if len(Ts) == 1:
        axes = [axes]

    nccl_stages = ["count", "count_xchg", "host_sync", "pack", "a2a", "unpack"]
    fused_stages = ["scatter", "publish", "wait"]
    stage_colors = {
        "count": "#8c564b", "count_xchg": "#e377c2", "host_sync": "#d62728",
        "pack": "#ff7f0e", "a2a": "#bcbd22", "unpack": "#7f7f7f",
        "scatter": "#1f77b4", "publish": "#17becf", "wait": "#2ca02c",
    }

    for ax, T in zip(axes, Ts):
        sub = df[df["T"] == T]
        # Bar 0: NCCL, Bar 1: Fused
        bottom = 0.0
        for s in nccl_stages:
            val = sub[(sub["backend"] == "nccl") & (sub["stage"] == s)]["median_us"].sum()
            ax.bar(0, val, bottom=bottom, width=0.55, color=stage_colors[s],
                   label=s if T == Ts[0] else None)
            bottom += val
        bottom = 0.0
        for s in fused_stages:
            val = sub[(sub["backend"] == "fused_v1_float4") & (sub["stage"] == s)]["median_us"].sum()
            ax.bar(1, val, bottom=bottom, width=0.55, color=stage_colors[s],
                   label=s if T == Ts[0] else None)
            bottom += val
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Full NCCL", "Fused (3k)"])
        ax.set_title(f"T = {T}")
        if T == Ts[0]:
            ax.set_ylabel("Stage Time (µs)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=False)
    fig.suptitle(f"Per-Stage GPU Time Breakdown ({ranks} GPUs)", y=1.14, fontsize=13)
    plt.tight_layout()
    out = os.path.join(out_dir, f"fig2_stage_breakdown_{ranks}gpu.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_ablation(df: pd.DataFrame, ranks: int, out_dir: str):
    if df.empty:
        return
    Ts = sorted(df["T"].unique())
    backends = ["fused_v0_scalar", "fused_v1_float4", "fused_v2_1kern", "nccl"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(Ts))
    w = 0.19
    for i, b in enumerate(backends):
        sub = df[df["backend"] == b].set_index("T")
        vals = [sub.loc[t, "median_us"] if t in sub.index else np.nan for t in Ts]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=COLORS[b], label=LABELS[b])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={t}" for t in Ts])
    ax.set_ylabel("Median Latency (µs, log scale)")
    ax.set_title(f"Fused Optimization Ablation ({ranks} GPUs, K=2, H=4096)")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(out_dir, f"fig3_ablation_{ranks}gpu.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_skew(df: pd.DataFrame, ranks: int, out_dir: str):
    if df.empty:
        return
    Ts = sorted(df["T"].unique())
    routings = ["uniform", "zipf", "one_gpu"]
    fig, axes = plt.subplots(1, len(Ts), figsize=(3.8 * len(Ts), 4.2))
    if len(Ts) == 1:
        axes = [axes]
    for ax, T in zip(axes, Ts):
        sub = df[df["T"] == T]
        x = np.arange(len(routings))
        w = 0.25
        for i, b in enumerate(["fused_v2_1kern", "nccl", "naive"]):
            vals = []
            for r in routings:
                m = sub[(sub["backend"] == b) & (sub["routing"] == r)]["median_us"]
                vals.append(float(m.iloc[0]) if len(m) else np.nan)
            ax.bar(x + (i - 1) * w, vals, width=w, color=COLORS[b],
                   label=LABELS[b] if T == Ts[0] else None)
        ax.set_xticks(x)
        ax.set_xticklabels(routings)
        ax.set_title(f"T = {T}")
        if T == Ts[0]:
            ax.set_ylabel("Median Latency (µs)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False)
    fig.suptitle(f"Routing Skew Impact ({ranks} GPUs, K=2, H=4096)", y=1.13, fontsize=13)
    plt.tight_layout()
    out = os.path.join(out_dir, f"fig4_routing_skew_{ranks}gpu.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_bandwidth(df: pd.DataFrame, ranks: int, out_dir: str, H: int = 4096, K: int = 2):
    sub = df[(df["H"] == H) & (df["K"] == K) & (df["routing"] == "uniform")]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for b in ["fused_v2_1kern", "nccl", "naive"]:
        d = sub[sub["backend"] == b].sort_values("T")
        if d.empty:
            continue
        payload_kb = d["T"] * K * (H * 4 + 12) / 1024.0
        ax.semilogx(payload_kb, d["total_gbps"], marker="o", linewidth=2.2,
                    color=COLORS[b], label=LABELS[b])
    ax.set_xlabel("Per-GPU Dispatched Payload (KB)")
    ax.set_ylabel("Effective Throughput (GB/s)")
    ax.set_title(f"Effective Dispatch Throughput ({ranks} GPUs, K={K}, H={H})")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(out_dir, f"fig5_bandwidth_{ranks}gpu.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sweep_csv = os.path.join(args.results, f"sweep_{args.ranks}gpu.csv")
    if os.path.exists(sweep_csv):
        df = pd.read_csv(sweep_csv)
        for K in sorted(df[df["H"] == 4096]["K"].unique()):
            plot_latency_and_speedup(df, args.ranks, args.out, H=4096, K=K)
        plot_bandwidth(df, args.ranks, args.out, H=4096, K=2)

    stages_csv = os.path.join(args.results, f"stages_{args.ranks}gpu.csv")
    if os.path.exists(stages_csv):
        plot_stages(pd.read_csv(stages_csv), args.ranks, args.out)

    ablation_csv = os.path.join(args.results, f"ablation_{args.ranks}gpu.csv")
    if os.path.exists(ablation_csv):
        plot_ablation(pd.read_csv(ablation_csv), args.ranks, args.out)

    skew_csv = os.path.join(args.results, f"skew_{args.ranks}gpu.csv")
    if os.path.exists(skew_csv):
        plot_skew(pd.read_csv(skew_csv), args.ranks, args.out)


if __name__ == "__main__":
    main()
