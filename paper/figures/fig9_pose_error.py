"""Figure 9: what '25 degrees and 25 mm' means, drawn as true vs estimated ultrasound frames."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Arc

BLUE, ORANGE, AQUA, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985", "#222222"

def fan(cx, cy, angle_deg, depth=120, top=30, bottom=130):
    """Ultrasound fan outline (trapezoid-like) centred at (cx, cy), rotated by angle_deg."""
    pts = np.array([[-top/2, depth/2], [top/2, depth/2], [bottom/2, -depth/2], [-bottom/2, -depth/2]])
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return pts @ R.T + [cx, cy]

cases = [("A: 5°, 5 mm", 5, (5, 0), True),
         ("B: 20°, 20 mm", 20, (14, -14), True),
         ("C: 45°, 10 mm", 45, (10, 0), False),
         ("D: 10°, 45 mm", 10, (45, 0), False),
         ("E: 180° (upside down)", 180, (0, 0), False)]

fig, axes = plt.subplots(2, 3, figsize=(12, 8.4)); axes = axes.ravel(); axes[5].axis("off")
for ax, (name, rot, (dx, dy), ok) in zip(axes, cases):
    ax.add_patch(Ellipse((0, 0), 110, 60, angle=20, fc="#f3e1d9", ec=GREY, lw=1))
    ax.text(0, -38, "kidney", ha="center", color=GREY, fontsize=9)
    ax.add_patch(Polygon(fan(0, 0, 0), closed=True, fill=False, ec=AQUA, lw=2.2, ls="--"))
    ax.add_patch(Polygon(fan(dx, dy, rot), closed=True, fill=False, ec=BLUE if ok else ORANGE, lw=2.2))
    ax.plot(0, 0, "o", color=AQUA, ms=6); ax.plot(dx, dy, "o", color=BLUE if ok else ORANGE, ms=6)
    if abs(dx) + abs(dy) > 0:
        ax.annotate("", xy=(dx, dy), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    # small marker on the "top" of each fan (probe side) so the 180° case is visible
    for (x, y, r, c) in [(0, 0, 0, AQUA), (dx, dy, rot, BLUE if ok else ORANGE)]:
        a = np.radians(r); ax.plot(x - 60*np.sin(a), y + 60*np.cos(a), "s", color=c, ms=7)
    ax.set_xlim(-115, 130); ax.set_ylim(-100, 100); ax.set_aspect("equal"); ax.axis("off")
    verdict = "SUCCESS (inside 25/25)" if ok else "FAIL (outside 25/25)"
    ax.set_title(f"{name}\n{verdict}", fontsize=12, color=INK if ok else ORANGE, fontweight="bold" if ok else "normal")
    ax.plot([-100, -50], [-92, -92], color=INK, lw=2); ax.text(-75, -88, "50 mm", ha="center", fontsize=8)

fig.suptitle("Dashed green = true position of the frame.  Solid = the model's answer.\n"
             "Square = probe side (top of the image).  Arrow = translation error.", fontsize=10.5, y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.savefig("fig9_pose_error.png", dpi=130)
