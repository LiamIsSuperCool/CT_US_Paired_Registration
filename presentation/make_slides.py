"""
Course presentation: Markova et al. 2022 on TRUSTED kidney CT/US. Writes presentation/course_slides.pptx.

Needs python-pptx (pip install python-pptx). Run from the project root:
    .venv/bin/python presentation/make_slides.py paper/figures
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

here = Path(__file__).parent
figures = Path(sys.argv[1])   # project paper/figures folder

deck = Presentation()
deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
BLANK = deck.slide_layouts[6]
DARK, ACCENT = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x2E, 0x75, 0xB6)


def text_box(slide, left, top, width, height, lines, size=20, bold_first=False, color=DARK):
    frame = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    frame.word_wrap = True
    for number, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if number == 0 else frame.add_paragraph()
        indent = line.startswith("  ")
        paragraph.text = ("– " if indent else "• " if line and not bold_first else "") + line.strip()
        paragraph.font.size = Pt(size - 3 if indent else size)
        paragraph.font.color.rgb = color
        paragraph.level = 1 if indent else 0
        paragraph.space_after = Pt(6)
        if bold_first and number == 0:
            paragraph.font.bold = True
    return frame


def slide(title, bullets=(), image=None, image_left=6.9, image_width=6.0, bullet_width=None, notes=""):
    page = deck.slides.add_slide(BLANK)
    heading = text_box(page, 0.5, 0.3, 12.3, 0.9, [title], size=32, bold_first=True, color=ACCENT)
    if bullets:
        text_box(page, 0.6, 1.4, bullet_width or (6.2 if image else 12.0), 5.6, bullets, size=20)
    if image:
        page.shapes.add_picture(str(image), Inches(image_left), Inches(1.5), width=Inches(image_width))
    page.notes_slide.notes_text_frame.text = notes
    return page


def table(page, rows, left, top, width, column_widths=None, size=14):
    shape = page.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(0.4 * len(rows)))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = shape.table.cell(r, c)
            cell.text = str(value)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(size)
                paragraph.font.bold = r == 0
    if column_widths:
        for c, w in enumerate(column_widths):
            shape.table.columns[c].width = Inches(w)


# 1 Title
page = deck.slides.add_slide(BLANK)
text_box(page, 0.8, 2.2, 11.7, 1.5, ["Global 2D/3D Registration via Local Descriptor Learning:",
                                     "Does it transfer from MR/US to kidney CT/US?"], size=36, bold_first=False, color=ACCENT)
text_box(page, 0.8, 4.3, 11.7, 1.2, ["Mina Masoumi and Patrick Liam O'Connor",
                                     "Course project · Method: Markova et al. 2022 · Data: TRUSTED (Ndzimbong et al. 2025)"], size=20)

slide("Objective",
      ["Markova et al. (2022) register a tracked 2D ultrasound (US) frame to a 3D MRI with no initial pose",
       "They suggest the method should work for other modalities, but only show liver MR/US",
       "Our question: does it work for CT and US?",
       "  Paired kidney CT and 3D US from the TRUSTED dataset",
       "  If it does not work: find out why, and try to improve it",
       "Directly relevant to our PhD and Mitacs work on CT/US guidance"])

slide("The method (Markova et al. 2022)",
      ["Two U-Nets (2D for US, 3D for MR/CT) give a 32-number descriptor per cell (1/8 resolution)",
       "Similarity of a US cell and an MR/CT cell: dot product of descriptors",
       "  Plus a learned 'no match' (sink) score; dual softmax turns scores into match probabilities",
       "Training loss: soft negative log-likelihood around the true matching cell",
       "Confident matches → RANSAC → rigid pose of the US frame in the MR/CT",
       "Their data: 16 patients, liver MR + tracked 2D US sweeps",
       "  Before any refinement: median error 12.4° / 13.8 mm, 80.6% of test cases within 25°/25 mm",
       "  A separate local refinement step comes after; we compare only with the numbers before it"],
      notes="Global = no starting pose needed; the whole volume is searched.")

slide("Dataset: TRUSTED",
      ["48 abdominal CTs and 59 3D US kidney volumes from 39 patients",
       "Kidney masks (STAPLE of several annotators) and 7 landmarks per kidney",
       "We resample everything to 1.25 mm",
       "Ground-truth pose: rigid fit to landmarks + kidney surface (landmark error 2.8 mm)",
       "5-fold cross-validation by patient, as given by the dataset"],
      image=here / "example_frame.png", image_left=6.6, image_width=6.4,
      bullet_width=5.9, notes="Figure: one 2D frame cut from the 3D US, and the CT at the same place under the ground truth.")

slide("Our adaptation to CT/US",
      ["No tracked 2D US in TRUSTED → we cut 2D frames (192×256 px) from each 3D US volume",
       "  Training: random positions and tilts; random polygon crops of the fan (as in the paper)",
       "  Test: a sweep of 9 parallel frames 10 mm apart through the kidney, or 1 frame",
       "Same networks, loss, sink, dual softmax; mutual nearest neighbours + RANSAC (2000 iterations, 10 mm inliers)",
       "Added: kidney segmentation heads on both networks (auxiliary task)",
       "Search region in the CT: whole CT, a 240 mm cube around the kidney our network finds, or around the true kidney",
       "Success: rotation error < 15° and translation error < 20 mm at the kidney centre"])

page = slide("Differences from the paper", [])
table(page, [["", "Markova et al.", "Ours (TRUSTED)"],
             ["Organ and modalities", "Liver, MRI + US", "Kidney, CT + US"],
             ["US images", "Real tracked 2D frames", "2D frames cut from 3D US"],
             ["Training correspondences", "Deformable registration (valid everywhere)", "One rigid transform per kidney"],
             ["Patients", "16 (30 sweeps, 3957 frames)", "39 (59 kidneys)"],
             ["Match selection", "Confidence threshold", "Mutual nearest neighbours"],
             ["Extra", "–", "Kidney segmentation heads"],
             ["CT/MR orientation in training", "Not reported", "Never rotated (fixed scanner orientation)"]],
      0.7, 1.5, 11.9, [3.6, 4.2, 4.1], size=15)

page = slide("Main result: the method does not transfer", [])
table(page, [["Setting (59 held-out kidneys)", "Registered", "Median rotation error"],
             ["Ours, whole CT, 9 frames", "0/59", "145°"],
             ["Ours, CT region around the kidney our network finds", "2–3/59", "85–100°"],
             ["Ours, CT region around the true kidney (cheating)", "3–5/59", "62–65°"],
             ["No image: always the average training rotation", "–", "69°"],
             ["Markova et al., liver MR/US, before refinement", "80.6% within 25°/25 mm", "12.4°"]],
      0.7, 1.5, 11.9, [6.3, 2.8, 2.8], size=16)
text_box(page, 0.7, 4.6, 12, 2.4, ["Even with the true kidney region given, at most 5 of 59 kidneys register",
                                   "The predicted rotation is no better than ignoring the image",
                                   "Failed poses count as failures (rotation error 180°)"], size=20)

slide("Why? 1 — the descriptors overfit",
      ["Correct matches (best CT cell within 15 mm):",
       "  Training patients: 53–61%",
       "  New patients: 3–8%, flat after 1000 of 20,000 steps",
       "Inside the kidney 20%, more than 50 mm away 3%",
       "The kidney segmentation heads do generalise (Dice CT 80–93%, US 68–72%)",
       "  → the networks see the kidney, but the descriptors do not match across patients"],
      image=figures / "learning_curves.png", image_width=6.0)

slide("Why? 2 — RANSAC is not the bottleneck",
      ["Oracle test: give RANSAC the true matches, then replace more and more with wrong ones",
       "100% correct: 59/59 registered",
       "9 frames: still 53–59/59 with 10–20% correct matches",
       "Below ~5% correct, RANSAC is expected to fail:",
       "  with 2000 tries, it draws 3 correct matches with 22% chance at 5% correct, 5% at 3% correct",
       "→ The pose step is fine; it needs better matches"],
      image=here / "oracle.png", image_width=6.0)

slide("Why? 3 — RANSAC gets too few correct matches",
      ["Descriptors are far above chance: 3.7% correct vs 0.1% by chance",
       "  Inside the kidney 10.3%, within 20 mm 5.5%, further away 1.7%",
       "But of the matches RANSAC receives, only 1.2% are correct (median)",
       "  Median 2 correct matches per kidney; 31/59 kidneys have fewer than 3",
       "  A rigid fit needs at least 3, so more RANSAC tries cannot help them",
       "Kidneys oriented unlike any training kidney match worse (r = −0.51; −0.65 within patients)",
       "  Within ~15° of a training kidney: 10–20% correct; beyond 40°: ~0%"],
      image=here / "why_it_fails.png", image_left=6.4, image_width=6.6, bullet_width=5.8,
      notes="Run 3, all 59 held-out kidneys. scripts/why_it_fails.py.")

page = slide("Attempts to fix the descriptors (fold 1, 12 kidneys)", [])
table(page, [["Run", "Change", "Correct matches near kidney", "Registered"],
             ["3", "Paper setup + kidney segmentation", "–  (7.7% overall)", "0–3/12"],
             ["4", "Loss only on cells ≤ 20 mm from the kidney", "11.2%", "0–2/12"],
             ["5", "Remove far cells before the dual softmax", "14.2%", "0–1/12"],
             ["6", "Run 5 + paper's exact sink weighting (Eq. 4)", "15.5%", "0–2/12"],
             ["7*", "Run 6, no CT rotation", "10.6%", "0–1/12"],
             ["7*", "Run 6 + CT rotated up to 45° in training", "10.6%", "0–1/12"],
             ["7*", "Run 6 + CT rotated any angle in training", "11.0%", "0–1/12"],
             ["8", "Run 6 + CT rotated up to 45°, full length", "14.6%", "0–2/12"]],
      0.7, 1.5, 11.9, [0.8, 5.6, 3.3, 2.2], size=16)
text_box(page, 0.7, 5.7, 12, 1.6, ["* Short screens (4,000 instead of 20,000 steps); identical settings differ by ~3 points",
                                   "Run 8 raises the correct matches RANSAC gets (run 3: 4.8% → 7.0%, fold 1), still below the 10–20% needed"], size=18)

page = slide("Why? 4 — where are the correct matches lost?", [])
table(page, [["Step (fold 1, share of kidney cells correct within 10 mm)", "Run 3", "Run 6", "Run 8"],
             ["CT search region contains the true position", "84%", "92%", "98%"],
             ["Best match by plain descriptor similarity", "4.1%", "5.9%", "6.5%"],
             ["Best match after the dual softmax (used)", "4.5%", "6.1%", "6.5%"],
             ["True cell among the best 5", "12.2%", "15.4%", "17.7%"],
             ["Mutual matches given to RANSAC", "4.8%", "7.3%", "7.0%"]],
      0.7, 1.4, 11.9, [7.1, 1.6, 1.6, 1.6], size=15)
text_box(page, 0.7, 4.6, 12, 2.6,
         ["The selection steps lose almost nothing: the descriptors themselves are the bottleneck",
          "The network cannot tell its right matches from wrong ones (AUC 0.54–0.57; 0.5 = no idea)",
          "  so keeping only the most confident matches does not help",
          "Patient 263 (0 correct matches in every run): CT without contrast (kidney 28 HU vs 110–276 HU)"],
         size=17)

page = slide("Why does it fail? Hypotheses", [])
table(page, [["Hypothesis", "Evidence so far", "Status"],
             ["RANSAC / pose step is the problem", "Oracle: works with 10–20% correct matches", "Rejected"],
             ["Descriptors carry no information", "3.7% correct vs 0.1% chance", "Rejected"],
             ["Descriptors overfit to training patients", "53–61% vs 3–8% correct matches", "Supported"],
             ["Too few RANSAC inputs are correct", "Only 1.2% correct; RANSAC needs 10–20%", "Supported"],
             ["Match selection throws away good matches", "Match audit: same share before and after", "Rejected"],
             ["Unseen US-to-CT orientations match worse", "r = −0.51, also within patients; CT rotation in training: no reliable gain", "Partly"],
             ["Kidney looks alike inside (few unique points)", "Only ~10% correct even inside the kidney (median)", "Open"],
             ["Labels from one rigid transform per kidney", "Kidney-focused training (runs 4–6) barely helped", "Weak"],
             ["Too few patients", "39 here vs 16 in the paper", "Weak"]],
      0.7, 1.4, 11.9, [4.6, 5.0, 2.3], size=14)

slide("Conclusions",
      ["A faithful implementation of Markova et al. does not register kidney CT/US on TRUSTED",
       "Failure chain: weak descriptors on new patients → median 2 correct matches per kidney → RANSAC fails",
       "The descriptors are not useless (35× chance) and RANSAC works with 10–20% correct matches",
       "Kidneys oriented unlike the training kidneys match worst; kidney focus or CT rotation gave no reliable gain",
       "The matching steps after the descriptors lose almost nothing; the descriptors are the bottleneck",
       "The networks do learn the kidney (segmentation generalises), but not patient-independent matching"])

slide("Next steps",
      ["RESECT (public brain MRI / 3D ultrasound): does our implementation work on MRI/US, as in the paper?",
       "Score whole poses with the descriptors instead of picking single matches (needs no 3 correct matches)",
       "Use the kidney segmentation (which generalises) to start the registration",
       "Learning curve: train on 8, 16 and all patients"])

deck.save(here / "course_slides.pptx")
print("saved", here / "course_slides.pptx")
