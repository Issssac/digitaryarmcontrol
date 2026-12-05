"""Generate side-by-side Figure 3:
  (A) Deployed decoder replay outcome per session (1.0x full-strength steady holds, stacked horizontal bars)
  (B) Correct-only hold time under weak contractions (1.0x -> 0.15x amplitude, LDA-gated hybrid vs NNLS alone)

Outputs in analysis/out/:
  - fig3_replay_and_degradation.png / .svg
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

# Exact 6-session replay outcomes from `cargo test --release replay_recordings -- --ignored --nocapture`
SESSIONS = ["S1", "S2", "S3", "S4", "S5", "S6"]
SUBLABELS = [
    "S1 (bipolar)",
    "S2 (bipolar)",
    "S3 (CAR)",
    "S4 (CAR)",
    "S5 (CAR)",
    "S6 (CAR)",
]
# [correct_only, other_also_driving, missed] in %
HIT   = np.array([70.9, 94.6, 94.8, 83.0, 89.7, 84.2])
WRONG = np.array([18.8,  0.9,  4.5, 13.4,  7.3,  9.0])
MISS  = np.array([10.3,  4.4,  0.7,  3.5,  3.0,  6.9])
# Max false-active share across the 3 held-out rest postures (%)
REST_MAX = [0.0, 0.8, 0.0, 0.0, 0.0, 0.0]

SCALES = [1.0, 0.5, 0.3, 0.15]
SCALE_LABELS = ["1.0×\n(full)", "0.5×\n(half)", "0.3×", "0.15×\n(faint)"]
REPLAY_LDA = np.array([
    [70.9, 68.6, 68.4, 40.3],
    [94.6, 64.6, 38.6,  2.3],
    [94.8, 67.5, 46.2, 17.5],
    [83.0, 63.1, 59.1, 18.9],
    [89.7, 91.8, 86.3, 39.6],
    [84.2, 85.9, 77.1, 28.4],
])
REPLAY_NNLS = np.array([
    [40.9, 32.8, 22.7,  9.9],
    [54.8, 17.1, 10.0,  0.0],
    [65.7, 50.0, 28.9, 10.2],
    [20.0,  7.9,  0.0,  0.0],
    [47.7, 39.9, 22.3,  4.9],
    [49.7, 36.1, 24.0,  9.8],
])


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(14.4, 5.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.25,
                           left=0.09, right=0.985, top=0.82, bottom=0.17)

    # ---------- Panel A: Stacked horizontal bars ----------
    axA = fig.add_subplot(gs[0])
    y = np.arange(len(SESSIONS))[::-1]
    h = 0.62

    c_hit   = "#1d4ed8"
    c_wrong = "#f59e0b"
    c_miss  = "#94a3b8"

    axA.barh(y, HIT, height=h, color=c_hit, label="Correct only", edgecolor="white", lw=0.8)
    axA.barh(y, WRONG, left=HIT, height=h, color=c_wrong, label="Other also driving", edgecolor="white", lw=0.8)
    axA.barh(y, MISS, left=HIT + WRONG, height=h, color=c_miss, label="Missed", edgecolor="white", lw=0.8)

    for yi, hi, wi, mi, rmax in zip(y, HIT, WRONG, MISS, REST_MAX):
        # Direct bar labels
        axA.text(hi / 2, yi, f"{hi:.0f}%", ha="center", va="center",
                 color="white", fontsize=11.5, fontweight="bold")
        if wi >= 7.0:
            axA.text(hi + wi / 2, yi, f"{wi:.0f}%", ha="center", va="center",
                     color="#111827", fontsize=10.5, fontweight="bold")
        if mi >= 6.5:
            axA.text(hi + wi + mi / 2, yi, f"{mi:.0f}%", ha="center", va="center",
                     color="#111827", fontsize=10.5, fontweight="bold")
        # Annotate rest false-starts beside each bar
        rtxt = "0%" if rmax == 0 else f"≤{rmax:.1f}%"
        axA.text(101.8, yi, f"rest {rtxt}", ha="left", va="center",
                 color="#374151", fontsize=10.5)

    axA.set_yticks(y)
    axA.set_yticklabels(SUBLABELS, fontsize=12)
    axA.set_xlim(0, 121)
    axA.set_xticks([0, 20, 40, 60, 80, 100])
    axA.set_xlabel("Share of steady-hold time (%)", fontsize=14, labelpad=8)
    axA.set_title("A. Deployed decoder replay per session (1.0×)",
                  fontsize=14, fontweight="bold", loc="left", pad=28)
    axA.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3,
               frameon=False, handlelength=1.2, columnspacing=1.0, fontsize=11)
    axA.grid(axis="x", color="#e5e7eb", lw=0.8, zorder=0)
    axA.set_axisbelow(True)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.spines["left"].set_color("#6b7280")
    axA.spines["bottom"].set_color("#6b7280")

    # ---------- Panel B: Weak-contraction degradation ----------
    axB = fig.add_subplot(gs[1])
    x = np.arange(len(SCALES))
    c_lda = "#1d4ed8"
    c_nnls = "#d95f02"

    for row in REPLAY_LDA:
        axB.plot(x, row, color=c_lda, alpha=0.22, lw=1.2, zorder=2)
    for row in REPLAY_NNLS:
        axB.plot(x, row, color=c_nnls, alpha=0.22, lw=1.2, ls="--", zorder=2)

    axB.fill_between(x, REPLAY_LDA.min(0), REPLAY_LDA.max(0), color=c_lda, alpha=0.12, zorder=1)
    axB.fill_between(x, REPLAY_NNLS.min(0), REPLAY_NNLS.max(0), color=c_nnls, alpha=0.12, zorder=1)

    axB.plot(x, REPLAY_LDA.mean(0), color=c_lda, lw=3.0, marker="o", ms=7.5,
             label="LDA-gated hybrid", zorder=4)
    axB.plot(x, REPLAY_NNLS.mean(0), color=c_nnls, lw=2.6, ls="--", marker="s", ms=7.0,
             label="NNLS baseline only", zorder=4)

    pill = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.3)
    nnls_y = [11.0, 52.5, 31.5, 13.0]
    for i in range(len(SCALES)):
        l_lo, l_hi = round(REPLAY_LDA[:, i].min()), round(REPLAY_LDA[:, i].max())
        n_lo, n_hi = round(REPLAY_NNLS[:, i].min()), round(REPLAY_NNLS[:, i].max())
        axB.annotate(
            f"{l_lo}–{l_hi}%",
            xy=(x[i], REPLAY_LDA[:, i].max()),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold", color=c_lda,
            bbox=pill, zorder=6,
        )
        axB.text(
            x[i], nnls_y[i], f"{n_lo}–{n_hi}%",
            ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=c_nnls,
            bbox=pill, zorder=6,
        )

    axB.set_xticks(x)
    axB.set_xticklabels(SCALE_LABELS, fontsize=12.5)
    axB.set_xlim(-0.3, 3.35)
    axB.set_ylim(-5, 118)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.set_xlabel("Replay amplitude scale", fontsize=14, labelpad=8)
    axB.set_ylabel("Correct-only hold time (%)", fontsize=14, labelpad=6)
    axB.set_title("B. Degradation under weak contractions (n = 6)",
                  fontsize=14, fontweight="bold", loc="left", pad=28)
    axB.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
               frameon=False, handlelength=2.0, columnspacing=1.2, fontsize=11)
    axB.grid(axis="y", color="#e5e7eb", lw=0.8, zorder=0)
    axB.set_axisbelow(True)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.spines["left"].set_color("#6b7280")
    axB.spines["bottom"].set_color("#6b7280")

    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig3_replay_and_degradation.{ext}", dpi=300)
    plt.close(fig)
    print("Wrote fig3_replay_and_degradation (png + svg) to", OUT)


if __name__ == "__main__":
    main()
