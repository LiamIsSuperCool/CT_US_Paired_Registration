"""Figure 10: slide-ready summary of Model A (plain labels, for the presentation)."""
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8985", "#222222", "#666666"
models = ["Paper\nrecipe", "Paper recipe,\n2x longer", "Paper recipe\n+ side search", "Improved recipe\n+ side search (best)", "Improved + side\nsearch + wide view"]
train = [79, 47, 68, 100, 100]
new = [4, 0, 0, 11, 0]

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [2.3, 1]})
x = range(len(models))
a.bar([i - 0.2 for i in x], train, 0.38, color=BLUE, label="training kidneys")
a.bar([i + 0.2 for i in x], new, 0.38, color=ORANGE, label="new patients")
for i in x:
    a.text(i - 0.2, train[i] + 2, f"{train[i]}%", ha="center", fontsize=10, color=INK)
    a.text(i + 0.2, new[i] + 2, f"{new[i]}%", ha="center", fontsize=10, color=INK)
a.set_xticks(list(x)); a.set_xticklabels(models, fontsize=10)
a.set_ylim(0, 115); a.set_ylabel("frames within 25° and 25 mm (%)", fontsize=10)
a.set_title("Model A learns the training kidneys, not new patients", fontsize=12, color=INK)
a.legend(frameon=False, loc="upper left", fontsize=10)

labels = ["Model A\n(best)", "fixed guess\n(no images)", "random\nguess"]
vals = [38, 45, 132]
b.bar(range(3), vals, 0.6, color=[BLUE, GREY, "#c9c8c4"])
for i, v in enumerate(vals):
    b.text(i, v + 3, f"{v}°", ha="center", fontsize=11, color=INK)
b.axhline(25, color=ORANGE, lw=1.5, ls="--"); b.text(2.45, 27, "goal 25°", ha="right", color=ORANGE, fontsize=10)
b.set_xticks(range(3)); b.set_xticklabels(labels, fontsize=10)
b.set_ylim(0, 150); b.set_ylabel("median rotation error (°)", fontsize=10)
b.set_title("Final test, 12 untouched kidneys", fontsize=12, color=INK)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
plt.tight_layout()
plt.savefig("fig10_model_a_slide.png", dpi=170)
