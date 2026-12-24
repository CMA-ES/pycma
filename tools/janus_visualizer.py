"""Compare CMA-ES and JANUS on an exponential decay fit.

From the checkout root, run `python -m tools.janus_visualizer` with
Matplotlib and Pillow installed. Neither is required by JANUS.
"""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image

from cma import CMAEvolutionStrategy
from cma.janus import JANUS

OUTPUT = Path(__file__).resolve().parents[1] / "notebooks/pics/janus.gif"
TIMES = np.linspace(0.0, 2.0, 9)
TRUTH = np.array([2.0, 0.8])
OBSERVED = TRUTH[0] * np.exp(-TRUTH[1] * TIMES)
COLORS = ("#2155cc", "#dc4c12")
INK, MUTED = "#122742", "#516680"


def run(seed, guided):
    mean = np.array([1.0, 1.5])
    host = CMAEvolutionStrategy(mean, 0.4, dict(popsize=10, seed=seed, verbose=-9))
    search = JANUS(host) if guided else host
    samples, scores = [], []
    for _ in range(30):
        xs = search.ask()
        rs = [a * np.exp(-b * TIMES) - OBSERVED for a, b in xs]
        losses = [float(np.sum(r**2)) for r in rs]
        samples.append(np.array(xs))
        scores.extend(losses)
        answers = rs if guided else losses
        search.tell(xs, answers)
    return np.array(samples), np.minimum.accumulate(scores)


def render(clouds, medians):
    fig = Figure(figsize=(10.4, 4.3), dpi=100)
    canvas = FigureCanvasAgg(fig)
    panels = [fig.add_axes([left, 0.21, 0.24, 0.58]) for left in (0.081, 0.381)]
    curve = fig.add_axes([0.695, 0.21, 0.28, 0.58])
    fig.text(0.033, 0.917, "Exponential decay", fontsize=18, weight="bold", color=INK)
    fig.text(0.31, 0.917, r"$y = a\,e^{-bt}$", fontsize=16, color=MUTED)
    progress = fig.text(0.975, 0.92, "", ha="right", color=INK, fontsize=12)
    for ax, color, name in zip(panels, COLORS, ("CMA-ES", "JANUS")):
        ax.set_title(name, color=color, fontsize=14, weight="bold", pad=10)
        ax.set_xlabel("Amplitude  $a$", color=INK, fontsize=11)
    panels[0].set_ylabel("Decay rate  $b$", color=INK, fontsize=11)
    curve.set_title("Median best loss", color=INK, fontsize=14, weight="bold", pad=10)
    curve.set_xlabel("Evaluations", color=INK, fontsize=11)
    curve.set(xlim=(0, 305), ylim=(1e-34, 1e2), yscale="log")
    curve.set_yticks(10.0 ** np.arange(-30, 1, 6))
    curve.set_xticks([0, 100, 200, 300])
    curve.axvspan(0, 10, color="#f1f5fa")
    curve.grid(color="#e0e8f1", lw=0.8)
    curve.set_axisbelow(True)
    for ax in panels + [curve]:
        ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#bdd0e1")

    lines, readouts = [], []
    for j, color in enumerate(COLORS):
        lines.append(
            curve.plot(
                [],
                [],
                color=color,
                lw=3.2 - j,
                marker="o",
                ms=8 - 3 * j,
                markevery=[-1],
            )[0]
        )
        readouts.append(
            curve.text(
                0.045,
                0.165 - 0.095 * j,
                "",
                transform=curve.transAxes,
                family="monospace",
                color=color,
                weight="bold",
                ha="left",
                fontsize=10.5,
            )
        )
    fig.text(
        0.35,
        0.026,
        "Seed 1    •    Faint dots show the previous generation    •    +  True parameters",
        ha="center",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.835,
        0.026,
        "20 seeds   /   sum of squared errors",
        ha="center",
        fontsize=10,
        color=MUTED,
    )

    # Use the same zoom for both methods. The true parameters only enter
    # the synthetic observations and this plot, never the optimizer.
    extent = np.max(np.abs(clouds - TRUTH), axis=(0, 2, 3))
    radii = np.maximum.accumulate(extent[::-1])[::-1] * 1.12
    u, v = np.meshgrid(*[np.linspace(-1, 1, 130)] * 2)
    cmap = LinearSegmentedColormap.from_list("loss", ["#ffffff", "#e5f4fc", "#c2dbf3"])
    zoom = fig.text(0.52, 0.92, "", color=MUTED, ha="center", fontsize=11)
    frames = []
    for i, radius in enumerate(radii):
        a, b = TRUTH[0] + u * radius, TRUTH[1] + v * radius
        loss = sum((a * np.exp(-b * t) - y) ** 2 for t, y in zip(TIMES, OBSERVED))
        zoom.set_text(f"{radii[0] / radius:,.1f}× zoom")
        loss = np.log10(loss / radius**2 + 1e-6)
        levels = np.linspace(-2, 1.2, 11)
        dots = []
        for ax, points, color in zip(panels, clouds, COLORS):
            for artist in list(ax.collections):
                artist.remove()
            ax.contourf(a, b, loss, levels, cmap=cmap, extend="both")
            ax.contour(
                a,
                b,
                loss,
                levels,
                colors="#94bad9",
                linewidths=0.65,
                linestyles="solid",
            )
            ax.set(xlim=(a.min(), a.max()), ylim=(b.min(), b.max()))
            step = 10.0 ** np.floor(np.log10(radius * 0.8))
            tick = step * np.floor(0.8 * radius / step)
            ax.set_xticks(TRUTH[0] + np.array([-tick, 0, tick]))
            ax.set_yticks(TRUTH[1] + np.array([-tick, 0, tick]))
            ax.ticklabel_format(useOffset=False, style="plain")
            if i:
                ax.scatter(*points[i - 1].T, s=30, color=color, alpha=0.24, lw=0)
            dots.append(
                ax.scatter(
                    [], [], s=68, color=color, edgecolor="white", lw=1.1, zorder=3
                )
            )
            for c, width in (("white", 4.2), (INK, 2.2)):
                ax.scatter(
                    *TRUTH, s=165, color=c, linewidths=width, marker="+", zorder=4
                )
        # Reveal half a batch at a time. Each tell still consumes all ten points.
        for count in (5, 10):
            n = 10 * i + count
            for dot, points in zip(dots, clouds):
                dot.set_offsets(points[i, :count])
            for j, (line, values) in enumerate(zip(lines, medians)):
                line.set_data(np.arange(1, n + 1), values[:n])
                name = ("CMA-ES", "JANUS")[j]
                readouts[j].set_text(f"{name}  {values[n - 1]:.2e}")
            progress.set_text(
                f"Generation  {i + 1:02d} / 30      •      {n} evaluations"
            )
            canvas.draw()
            frame = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
            if not frames:
                frames.append(frame.quantize(160))
            else:
                frames.append(frame.quantize(palette=frames[0], dither=0))
    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[200] * (len(frames) - 1) + [2500],
    )


def main():
    clouds, medians = [], []
    for guided in (False, True):
        runs = [run(seed, guided) for seed in range(1, 21)]
        clouds.append(runs[0][0])
        medians.append(np.median([scores for _, scores in runs], axis=0))
    render(np.array(clouds), medians)


if __name__ == "__main__":
    main()
