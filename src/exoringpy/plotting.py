"""Matplotlib views: the sky picture, light curves, comparisons and a split-screen animation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .geometry import Occulter
from .lightcurve import TransitModel

# Palette: categorical slot 1 (blue) for ringed models, slot 2 (orange) for the ring-free
# comparison; text and axes stay in neutral inks so colour only ever marks identity.
RINGED = "#257de0"
PLAIN = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SKY = "#0b1020"
OUTLINE = "#9aa4b8"


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _occulter_patches(occ: Occulter, x: float, y: float, n: int = 400):
    """Matplotlib patches for the ring annulus and the planet body, centred at (x, y)."""
    from matplotlib.patches import PathPatch, Polygon
    from matplotlib.path import Path

    s = occ.shapes
    patches = {}
    if s.ring_outer is not None and s.ring_outer[1] > 0:
        from .geometry import Region

        outer = Region([s.ring_outer], s.angle).polygon(n) + (x, y)
        verts = [outer]
        codes = [np.r_[Path.MOVETO, np.full(len(outer) - 1, Path.LINETO)]]
        if s.ring_inner is not None and s.ring_inner[1] > 0:
            inner = Region([s.ring_inner], s.angle).polygon(n)[::-1] + (x, y)
            verts.append(inner)
            codes.append(np.r_[Path.MOVETO, np.full(len(inner) - 1, Path.LINETO)])
        path = Path(np.concatenate(verts), np.concatenate(codes))
        patches["ring"] = lambda **kw: PathPatch(path, **kw)
    from .geometry import Region

    body = Region([s.planet], s.angle).polygon(n) + (x, y)
    patches["planet"] = lambda **kw: Polygon(body, closed=True, **kw)
    return patches


def draw_sky(model: TransitModel, x: float, y: float, ax=None, star_resolution: int = 500, xlim=None):
    """Draw the limb-darkened star with the planet and rings silhouetted at sky position (x, y)."""
    plt = _plt()
    from matplotlib.patches import Circle

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.set_facecolor(SKY)
    g = np.linspace(-1.0, 1.0, star_resolution)
    gx, gy = np.meshgrid(g, g)
    img = model.star.ld.intensity(np.hypot(gx, gy))
    img = np.ma.masked_where(np.hypot(gx, gy) > 1.0, img)
    star_img = ax.imshow(img, extent=(-1, 1, -1, 1), origin="lower", cmap="afmhot", vmin=0.0, vmax=1.15, interpolation="bilinear")
    star_disk = Circle((0, 0), 1.0, transform=ax.transData)
    star_img.set_clip_path(star_disk)

    occ = model.occulter
    opacity = occ.shapes.ring_opacity
    artists = []
    for clip in (True, False):
        makers = _occulter_patches(occ, x, y)
        if clip:  # dark silhouette, visible only against the star
            if "ring" in makers:
                p = makers["ring"](facecolor="black", edgecolor="none", alpha=max(opacity, 0.05))
                ax.add_patch(p)
                p.set_clip_path(Circle((0, 0), 1.0, transform=ax.transData))
                artists.append(p)
            p = makers["planet"](facecolor="black", edgecolor="none")
            ax.add_patch(p)
            p.set_clip_path(Circle((0, 0), 1.0, transform=ax.transData))
            artists.append(p)
        else:  # faint outline so the system is visible off the stellar disk too
            for key in ("ring", "planet"):
                if key in makers:
                    p = makers[key](facecolor="none", edgecolor=OUTLINE, linewidth=0.8)
                    ax.add_patch(p)
                    artists.append(p)

    reach = 1.05 + occ.extent
    ax.set_xlim(*(xlim or (-reach - 0.3, reach + 0.3)))
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax, artists


def plot_light_curve(time, flux, ax=None, label=None, color=RINGED, hours=True, t0=0.0, data=None, data_err=None):
    """Plot a model light curve in ppm of dimming relative to the out-of-transit level."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    scale = 24.0 if hours else 1.0
    t = (np.asarray(time) - t0) * scale
    if data is not None:
        ax.errorbar(t, data, yerr=data_err, fmt="o", ms=2.5, color=TEXT_2, alpha=0.5, elinewidth=0.6, zorder=1, label="data")
    ax.plot(t, flux, color=color, linewidth=2, label=label, zorder=3)
    ax.set_xlabel("Time from mid-transit (hours)" if hours else "Time from mid-transit (days)")
    ax.set_ylabel("Relative flux")
    _style_axes(ax)
    return ax


def plot_comparison(model: TransitModel, time=None, n: int = 1500, axes=None):
    """Ringed model vs. the same planet without rings, with a difference panel (ppm).

    The difference panel shows exactly what the rings add to the light curve, which is the signal
    an observation needs to detect.
    """
    plt = _plt()
    time = model.time_grid(n) if time is None else np.asarray(time)
    ringed = model.light_curve(time)
    plain = model.without_rings().light_curve(time)
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    else:
        fig = axes[0].figure
    t0 = model.orbit.t0
    plot_light_curve(time, plain, ax=axes[0], color=PLAIN, label="Same planet, no rings", t0=t0)
    plot_light_curve(time, ringed, ax=axes[0], color=RINGED, label="Ringed planet", t0=t0)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    axes[0].set_xlabel("")

    axes[1].plot((time - t0) * 24, (ringed - plain) * 1e6, color=RINGED, linewidth=2)
    axes[1].axhline(0, color=TEXT_2, linewidth=0.8)
    axes[1].set_ylabel("Rings - no rings\n(ppm)")
    axes[1].set_xlabel("Time from mid-transit (hours)")
    _style_axes(axes[1])
    fig.tight_layout()
    return fig, axes


def plot_transit(model: TransitModel, t_now: Optional[float] = None, time=None, n: int = 1500, compare: bool = True):
    """Split-screen figure: the sky view at ``t_now`` above the full light curve."""
    plt = _plt()
    time = model.time_grid(n) if time is None else np.asarray(time)
    t_now = model.orbit.t0 if t_now is None else t_now
    flux = model.light_curve(time)
    fig, (ax_sky, ax_lc) = plt.subplots(2, 1, figsize=(8, 7.5), gridspec_kw={"height_ratios": [1.1, 1]})
    x, y, _ = model.orbit.position(t_now)
    draw_sky(model, float(x), float(y), ax=ax_sky)
    t0 = model.orbit.t0
    if compare and model.rings is not None:
        plot_light_curve(time, model.without_rings().light_curve(time), ax=ax_lc, color=PLAIN, label="No rings", t0=t0)
    plot_light_curve(time, flux, ax=ax_lc, color=RINGED, label="Ringed planet" if model.rings else "Planet", t0=t0)
    now = float(model.light_curve(np.array([t_now]))[0])
    ax_lc.plot([(t_now - t0) * 24], [now], "o", ms=8, color=RINGED, markeredgecolor="white", markeredgewidth=2, zorder=4)
    if compare and model.rings is not None:
        ax_lc.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    fig.tight_layout()
    return fig


def animate_transit(model: TransitModel, time=None, n_frames: int = 120, filename: Optional[str] = None, fps: int = 20, compare: bool = True):
    """Split-screen animation: the silhouette crosses the star while the light curve is traced out.

    Returns the :class:`matplotlib.animation.FuncAnimation`.  If ``filename`` is given it is saved
    (``.gif`` uses Pillow; ``.mp4`` needs ffmpeg).
    """
    plt = _plt()
    from matplotlib.animation import FuncAnimation

    time = model.time_grid(n_frames) if time is None else np.asarray(time)
    flux = model.light_curve(time)
    plain = model.without_rings().light_curve(time) if (compare and model.rings is not None) else None
    xs, ys, _ = model.orbit.position(time)
    t0 = model.orbit.t0
    hours = (time - t0) * 24

    fig, (ax_sky, ax_lc) = plt.subplots(2, 1, figsize=(7, 6.5), gridspec_kw={"height_ratios": [1.1, 1]})
    reach = 1.05 + model.sky_extent
    xlim = (-reach - 0.3, reach + 0.3)
    _, sky_artists = draw_sky(model, float(xs[0]), float(ys[0]), ax=ax_sky, xlim=xlim)

    if plain is not None:
        ax_lc.plot(hours, plain, color=PLAIN, linewidth=1.5, alpha=0.8, label="No rings")
    ax_lc.plot(hours, flux, color=RINGED, linewidth=1, alpha=0.25)
    (trace,) = ax_lc.plot([], [], color=RINGED, linewidth=2, label="Ringed planet" if model.rings else "Planet")
    (dot,) = ax_lc.plot([], [], "o", ms=8, color=RINGED, markeredgecolor="white", markeredgewidth=2)
    ax_lc.set_xlabel("Time from mid-transit (hours)")
    ax_lc.set_ylabel("Relative flux")
    lo = min(flux.min(), plain.min() if plain is not None else 1.0)
    ax_lc.set_ylim(lo - 0.08 * (1 - lo), 1 + 0.08 * (1 - lo) + 1e-6)
    ax_lc.set_xlim(hours[0], hours[-1])
    if plain is not None:
        ax_lc.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    _style_axes(ax_lc)
    fig.tight_layout()

    state = {"artists": sky_artists}

    def update(k):
        for a in state["artists"]:
            a.remove()
        # Re-draw only the silhouette (the star image stays).
        from matplotlib.patches import Circle

        occ = model.occulter
        makers = _occulter_patches(occ, float(xs[k]), float(ys[k]))
        new = []
        if "ring" in makers:
            p = makers["ring"](facecolor="black", edgecolor="none", alpha=max(occ.shapes.ring_opacity, 0.05))
            ax_sky.add_patch(p)
            p.set_clip_path(Circle((0, 0), 1.0, transform=ax_sky.transData))
            new.append(p)
        p = makers["planet"](facecolor="black", edgecolor="none")
        ax_sky.add_patch(p)
        p.set_clip_path(Circle((0, 0), 1.0, transform=ax_sky.transData))
        new.append(p)
        for key in ("ring", "planet"):
            if key in makers:
                q = makers[key](facecolor="none", edgecolor=OUTLINE, linewidth=0.8)
                ax_sky.add_patch(q)
                new.append(q)
        state["artists"] = new
        trace.set_data(hours[: k + 1], flux[: k + 1])
        dot.set_data([hours[k]], [flux[k]])
        return new + [trace, dot]

    anim = FuncAnimation(fig, update, frames=len(time), interval=1000 / fps, blit=False)
    if filename:
        anim.save(filename, fps=fps, dpi=90)
    return anim
