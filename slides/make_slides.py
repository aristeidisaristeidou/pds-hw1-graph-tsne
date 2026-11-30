#!/usr/bin/env python3
"""Φτιάχνει τα 5 slides της παρουσίασης (slides/slides.pptx) από τα δεδομένα του repo.

    python3 -m venv ~/.venvs/slides && ~/.venvs/slides/bin/pip install python-pptx
    ~/.venvs/slides/bin/python slides/make_slides.py            # από τη ρίζα του repo

Το αποτέλεσμα είναι κανονικό αρχείο PowerPoint: κείμενα, κουτιά και βέλη αλλάζουν με το χέρι, και τα δύο
γραφήματα (speedup ανά φάση, crossover) είναι γραφήματα του PowerPoint (δεξί κλικ → Edit Data).
**Προσοχή:** όταν αρχίσουν οι αλλαγές με το χέρι, πηγή γίνεται το ίδιο το .pptx. Ένα νέο τρέξιμο του script
γράφει από την αρχή το slides.pptx και σβήνει τις αλλαγές (γι' αυτό αρνείται να το σβήσει χωρίς FORCE=1).

Από πού βγαίνει κάθε νούμερο:
- Τα γραφήματα και ο πίνακας του slide 4 διαβάζονται εδώ από τα αρχεία του report
  (threads_2026-11-28ci_summary.csv, crossover_2026-11-28ci.{csv,txt}, calibrate_2026-11-27.txt).
- Τα νούμερα μέσα στο κείμενο είναι αυτά του report, με το [E#] τους στο κάτω μέρος κάθε slide
  (EXPERIMENTS.md· τα τυπώνει το scripts/report_numbers.py ή το script του κάθε πειράματος).
Σημειώσεις ομιλητή: στα ελληνικά, με τον αγγλικό όρο δίπλα (ο χρήστης μιλά ελληνικά, τα slides είναι αγγλικά).
"""
import csv
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict
from copy import deepcopy

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIM = os.path.join(ROOT, "results", "timings")
SUMMARY = os.path.join(TIM, "threads_2026-11-28ci_summary.csv")
CROSS = os.path.join(TIM, "crossover_2026-11-28ci.csv")
CALIB = os.path.join(TIM, "calibrate_2026-11-27.txt")
EMBED = os.path.join(ROOT, "figures", "embedding_k49_norm_10NN.png")
OUT = os.path.join(ROOT, "slides", "slides.pptx")

# Χρώματα: ίδια με τα σχήματα του report (scripts/plot_threads.py, plot_crossover.py), ώστε μια φάση ή ένα
# εργαλείο να έχει το ίδιο χρώμα παντού. Το μοτίβο της παρουσίασης: κάθε φάση με το χρώμα της στα slides 2–4.
PHASES = ["beta", "sym", "attr", "build", "centers", "walk"]
PNAME = {"beta": "β, p(j|i)", "sym": "symmetrization", "attr": "attraction", "build": "tree build",
         "centers": "centers of mass", "walk": "walk"}
PCOLOR = dict(zip(PHASES, ["257DE0", "F47230", "00B894", "F2A600", "EE7FAC", "008A17"]))
TCOLOR = {"seq": "666666", "openmp": "257DE0", "cilk": "F47230", "pthreads": "00B894"}
TNAME = {"seq": "seq gcc", "openmp": "OpenMP", "cilk": "OpenCilk", "pthreads": "Pthreads"}
GRAPHS = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
TEXT, MUTED, GRID, CARD = "1F2933", "5F6B7A", "D9DEE5", "F3F5F8"
FONT = "Calibri"            # ασφαλής γραμματοσειρά: υπάρχει σε κάθε Office, ίδιο πλάτος και στον έλεγχο


def rgb(h):
    return RGBColor.from_string(h)


def tint(h, f):
    """Ανάμειξη με λευκό (f = μερίδιο του λευκού): ανοιχτό φόντο στο χρώμα μιας φάσης."""
    c = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(v + (255 - v) * f):02X}" for v in c)


I = Inches


# --------------------------------------------------------------------------------------------------
# Δεδομένα
# --------------------------------------------------------------------------------------------------
def load_summary():
    S = {}
    for r in csv.DictReader(open(SUMMARY)):
        S[(r["graph"], r["version"], r["mode"], int(r["p"]))] = r
    return S


def load_calibration():
    """Ανάγνωση (GB/s) και αριθμητική (× του p=1) ανά p, από το make calibrate."""
    read, comp = {}, {}
    for line in open(CALIB):
        m = re.match(r"\s*(\d+)\s*\|\s*([\d.]+)\s*\|.*\(([\d.]+)\)\s*$", line)
        if m:
            p = int(m.group(1))
            read[p], comp[p] = float(m.group(2)), float(m.group(3))
    return read, comp


def load_crossover():
    """Διάμεσος (πάνω στους γύρους) του λόγου ακριβές / Barnes-Hut, όπως στο scripts/plot_crossover.py,
    και το σημείο τομής κάθε σειράς από το crossover_<ημ>.txt (scripts/summarize_crossover.py)."""
    D = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(CROSS)):
        D[(r["version"], int(r["p"]))][int(r["n"])].append(float(r["direct_over_bh"]))
    curves = {k: [(n, st.median(v[n])) for n in sorted(v)] for k, v in D.items()}
    cross = {}
    for m in re.finditer(r"\('(\w+)', (\d+)\) crossover n ≈ \[(\d+)\]", open(CROSS.replace(".csv", ".txt")).read()):
        cross[(m.group(1), int(m.group(2)))] = int(m.group(3))
    return curves, cross


# --------------------------------------------------------------------------------------------------
# Βοηθητικά για κείμενο και σχήματα
# --------------------------------------------------------------------------------------------------
def fill_text(tf, paras, size=14, color=TEXT, bold=False, align=PP_ALIGN.LEFT, space_after=0,
              anchor=MSO_ANCHOR.TOP, margins=(0, 0, 0, 0)):
    """paras: λίστα παραγράφων· η καθεμία είναι str ή λίστα από (κείμενο, {size, bold, color, italic,
    sup, sub}). Οι εκθέτες (10⁻¹⁴) γίνονται με baseline, όχι με χαρακτήρες Unicode που λείπουν από γραμματοσειρές."""
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = (I(m) for m in margins)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
            if o.get("sup"):
                f._rPr.set("baseline", "30000")
            if o.get("sub"):
                f._rPr.set("baseline", "-25000")


def text(shapes, x, y, w, h, paras, name=None, **kw):
    tb = shapes.add_textbox(I(x), I(y), I(w), I(h))
    fill_text(tb.text_frame, paras, **kw)
    if name:
        tb.name = name
    return tb


def box(shapes, x, y, w, h, fill=None, line=None, lw=1.0, radius=0.06, dash=None,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None, paras=None, **kw):
    s = shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
        if dash:
            s.line.dash_style = dash
    else:
        s.line.fill.background()
    s.shadow.inherit = False          # το θέμα του python-pptx βάζει σκιά από προεπιλογή
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE and radius is not None:
        s.adjustments[0] = radius
    if name:
        s.name = name
    if paras:
        kw.setdefault("margins", (0.12, 0.06, 0.12, 0.06))
        fill_text(s.text_frame, paras, **kw)
    return s


def arrow(shapes, x1, y1, x2, y2, color=MUTED, lw=1.5, head=True, dash=None, name=None):
    c = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(lw)
    if dash:
        c.line.dash_style = dash
    if head:
        c.line._get_or_add_ln().append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))
    if name:
        c.name = name
    return c


def slide_title(slide, t, size=30):
    title = slide.shapes.title
    title.left, title.top, title.width, title.height = I(0.6), I(0.3), I(12.15), I(0.85)
    tf = title.text_frame
    tf.clear()
    fill_text(tf, [t], size=size, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def data_ref(slide, t):
    """Από πού είναι τα νούμερα του slide: στη μέση της γραμμής του υποσέλιδου (τα άλλα δύο κομμάτια του
    υποσέλιδου είναι στο layout)."""
    text(slide.shapes, 4.4, 7.02, 4.5, 0.3, [t], size=10, color=MUTED, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.BOTTOM, name="Data sources")


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# --------------------------------------------------------------------------------------------------
# Βοηθητικά για τα γραφήματα του PowerPoint
# --------------------------------------------------------------------------------------------------
def chart_style(chart, size=12):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.font.color.rgb = rgb(TEXT)
    chart.has_title = False


def no_fill(chart):
    """Διάφανο φόντο στο γράφημα και στην περιοχή σχεδίασης: ό,τι είναι πίσω (π.χ. η λωρίδα του crossover)
    φαίνεται. Σειρά στοιχείων του OOXML: το spPr του chartSpace αμέσως μετά το c:chart."""
    cs = chart._chartSpace
    sp = f'<c:spPr {nsdecls("c", "a")}><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>'
    old = cs.find(qn("c:spPr"))
    if old is not None:
        cs.remove(old)
    cs.find(qn("c:chart")).addnext(parse_xml(sp))
    pa = cs.find(qn("c:chart")).find(qn("c:plotArea"))
    old = pa.find(qn("c:spPr"))
    if old is not None:
        pa.remove(old)
    ext = pa.find(qn("c:extLst"))
    el = parse_xml(f'<c:spPr {nsdecls("c", "a")}><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>')
    if ext is not None:
        ext.addprevious(el)
    else:
        pa.append(el)


def plot_layout(chart, x, y, w, h):
    """Η εσωτερική περιοχή σχεδίασης σε σταθερή θέση (κλάσματα του γραφήματος), ώστε οι γραμμές αναφοράς
    που είναι σχήματα πάνω από το γράφημα να πέφτουν ακριβώς στις τιμές τους."""
    pa = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    old = pa.find(qn("c:layout"))
    if old is not None:
        pa.remove(old)
    pa.insert(0, parse_xml(
        f'<c:layout {nsdecls("c")}><c:manualLayout><c:layoutTarget val="inner"/><c:xMode val="edge"/>'
        f'<c:yMode val="edge"/><c:x val="{x}"/><c:y val="{y}"/><c:w val="{w}"/><c:h val="{h}"/>'
        f'</c:manualLayout></c:layout>'))


def axis_title(axis, t, size=12):
    axis.has_title = True
    tf = axis.axis_title.text_frame
    tf.clear()
    fill_text(tf, [t], size=size, color=MUTED)
    # χωρίς έντονα (η προεπιλογή του PowerPoint για τίτλους αξόνων)
    for r in tf.paragraphs[0].runs:
        r.font.bold = False


def quiet_axis(axis, size=12, gridlines=True):
    axis.tick_labels.font.size = Pt(size)
    axis.tick_labels.font.color.rgb = rgb(MUTED)
    axis.format.line.color.rgb = rgb("B8C0CC")
    axis.has_major_gridlines = gridlines
    if gridlines:
        axis.major_gridlines.format.line.color.rgb = rgb("E5E8EC")
        axis.major_gridlines.format.line.width = Pt(0.75)
    axis.has_minor_gridlines = False


def log_axis(axis, lo, hi):
    axis.minimum_scale = lo
    axis.maximum_scale = hi
    axis._element.find(qn("c:scaling")).insert(0, parse_xml(f'<c:logBase {nsdecls("c")} val="10"/>'))


# --------------------------------------------------------------------------------------------------
# Το πρότυπο: 16:9, χρώματα του θέματος, υποσέλιδο στο layout «Title Only»
# --------------------------------------------------------------------------------------------------
def setup(prs):
    k = 13.333 / 10.0
    prs.slide_width, prs.slide_height = I(13.333), I(7.5)
    # Το πρότυπο του python-pptx είναι 4:3· τα placeholders του master και των layouts τεντώνονται
    # οριζόντια, αλλιώς οι τίτλοι κάθονται στο αριστερό 75% του slide.
    for container in [prs.slide_master] + list(prs.slide_layouts):
        for shp in container.shapes:
            if shp.left is not None:
                shp.left, shp.width = int(shp.left * k), int(shp.width * k)

    # Χρώματα του θέματος = της παρουσίασης: ό,τι νέο σχήμα προσθέσει ο χρήστης στο PowerPoint παίρνει
    # από εδώ τα χρώματά του (accent 1–6 = οι έξι φάσεις).
    theme = prs.slide_master.part.part_related_by(RT.THEME)
    root = etree.fromstring(theme.blob)
    a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    cs = root.find(f"{{{a}}}themeElements/{{{a}}}clrScheme")
    cs.set("name", "PDS HW1")
    want = {"dk2": TEXT, "lt2": CARD, "hlink": "1F5FBF", "folHlink": "6B4FA0"}
    want.update({f"accent{i + 1}": PCOLOR[ph] for i, ph in enumerate(PHASES)})
    for tag, val in want.items():
        el = cs.find(f"{{{a}}}{tag}")
        for ch in list(el):
            el.remove(ch)
        etree.SubElement(el, f"{{{a}}}srgbClr").set("val", val)
    theme._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    # Υποσέλιδο στο layout «Title Only» (όλα τα slides εκτός από το 1): αλλάζει σε ένα σημείο
    # (View → Slide Master). Ο αριθμός του slide είναι πεδίο, άρα μένει σωστός αν αλλάξει η σειρά.
    lay = prs.slide_layouts[5]
    a_ns, p_ns = nsdecls("a"), nsdecls("p")

    def footer(sid, name, x, w, algn, body):
        return parse_xml(
            f'<p:sp {p_ns} {a_ns}><p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr txBox="1"/>'
            f'<p:nvPr userDrawn="1"/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{int(I(x))}" y="{int(I(7.02))}"/>'
            f'<a:ext cx="{int(I(w))}" cy="{int(I(0.3))}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:noFill/></p:spPr><p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="b"/>'
            f'<a:lstStyle/><a:p><a:pPr algn="{algn}"/>{body}</a:p></p:txBody></p:sp>')

    rpr = f'<a:rPr lang="en-US" sz="1000" dirty="0"><a:solidFill><a:srgbClr val="{MUTED}"/></a:solidFill>' \
          f'<a:latin typeface="{FONT}"/></a:rPr>'
    left = f'<a:r>{rpr}<a:t>Aristeidis Aristeidou · PDS 2026, Homework 1</a:t></a:r>'
    right = (f'<a:r>{rpr}<a:t>github.com/aristeidisaristeidou/pds-hw1-graph-tsne   </a:t></a:r>'
             f'<a:fld id="{{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}}" type="slidenum">{rpr}<a:t>‹#›</a:t></a:fld>')
    tree = lay.shapes._spTree
    tree.append(footer(90, "Footer: author", 0.6, 4.0, "l", left))
    tree.append(footer(91, "Footer: repository and slide number", 8.75, 4.0, "r", right))


# --------------------------------------------------------------------------------------------------
# Slide 1: το πρόβλημα και το αποτέλεσμα
# --------------------------------------------------------------------------------------------------
def slide1(prs, S):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    t = s.shapes.title
    t.left, t.top, t.width, t.height = I(0.6), I(0.5), I(12.15), I(0.85)
    fill_text(t.text_frame, ["Graph t-SNE gradient with Barnes–Hut"], size=40, bold=True,
              anchor=MSO_ANCHOR.MIDDLE)
    sub = s.placeholders[1]
    sub.left, sub.top, sub.width, sub.height = I(0.6), I(1.35), I(12.15), I(0.95)
    fill_text(sub.text_frame, [
        [("Sequential, OpenMP, OpenCilk and Pthreads versions in C", {"size": 22, "color": TEXT})],
        [("Aristeidis Aristeidou · AEM 11113 · PDS 2026, Homework 1 · "
          "github.com/aristeidisaristeidou/pds-hw1-graph-tsne", {"size": 14, "color": MUTED})]],
        space_after=4)

    text(s.shapes, 0.6, 2.6, 5.4, 1.0, [
        [("One gradient = 4 (F", {}), ("attr", {"sub": True}), (" − F", {}), ("rep", {"sub": True}),
         ("): attraction along the edges of a sparse graph, repulsion from all points through a "
          "quadtree (Barnes–Hut, θ = 0.5).", {})]], size=16, name="Problem")

    # Οι τρεις αριθμοί: από τα αρχεία (ο πρώτος) και από τον Table 1 / E6 του report (ο δεύτερος).
    sp = []
    for g in GRAPHS:
        seq = float(S[(g, "seq", "base", 1)]["total"])
        sp += [seq / float(S[(g, v, "opt", 15)]["total"]) for v in ("openmp", "cilk", "pthreads")]
    stats = [
        ([(f"{min(sp):.1f}–{max(sp):.1f}×", {})],
         "speedup with 15 threads over sequential gcc (optimized mode, every version and graph)"),
        ([("≤ 4.3·10", {}), ("−14", {"sup": True})],
         "largest difference between the four versions; β identical to the last bit"),
        ([("38.5k–540k", {})], "nodes in the three graphs, with 0.6M to 30.5M nonzeros"),
    ]
    for i, (big, label) in enumerate(stats):
        y = 3.75 + i * 0.95
        text(s.shapes, 0.6, y, 2.55, 0.8, [big], size=30, bold=True, anchor=MSO_ANCHOR.MIDDLE,
             name=f"Stat {i + 1}")
        text(s.shapes, 3.25, y, 2.75, 0.8, [label], size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE,
             name=f"Stat {i + 1} label")

    # Η εικόνα t-SNE: κόβονται οι τίτλοι της (γράμματα ~7pt στην οθόνη) και μπαίνουν ως κείμενο, για να
    # διαβάζονται και να αλλάζουν.
    W, crop = 6.45, 0.14
    pic = s.shapes.add_picture(EMBED, I(6.3), I(2.95), width=I(W))
    pic.crop_top = crop
    pic.height = I(W * 1004 * (1 - crop) / 1905)
    pic.name = "t-SNE of k49_norm_10NN"
    text(s.shapes, 6.3, 2.55, W, 0.35, ["k49_norm_10NN, 38,547 points coloured by label"], size=12,
         color=MUTED, align=PP_ALIGN.CENTER, name="Picture caption")
    ytxt = 2.95 + W * 1004 * (1 - crop) / 1905 + 0.08
    text(s.shapes, 6.3, ytxt, W / 2, 0.55,
         [[("Y", {}), ("0", {"sub": True}), (" (given)", {})], "same label among the 10 nearest: 50%"],
         size=12, color=MUTED, align=PP_ALIGN.CENTER, name="Left label")
    text(s.shapes, 6.3 + W / 2, ytxt, W / 2, 0.55,
         ["after 500 iterations of our gradient", "same label among the 10 nearest: 75%"],
         size=12, color=MUTED, align=PP_ALIGN.CENTER, name="Right label")

    notes(s, "Καλησπέρα. Η εργασία ζητά ένα gradient του t-SNE πάνω σε μεγάλο αραιό γράφημα. Έχει δύο μέρη: "
             "την έλξη (attraction) πάνω στις ακμές του γραφήματος, και την άπωση (repulsion) από όλα τα "
             "σημεία, που την προσεγγίζουμε με ένα quadtree, δηλαδή με Barnes–Hut. Το έγραψα σε C, σε "
             "τέσσερις εκδόσεις: sequential, OpenMP, OpenCilk και Pthreads. Οι τέσσερις συμφωνούν: το β "
             "είναι ίδιο ως το τελευταίο bit, και οι δυνάμεις διαφέρουν το πολύ 4,3 επί 10 στη μείον 14. "
             "Με 15 threads είναι 5,9 έως 8 φορές ταχύτερες από το σειριακό. Δεξιά: 500 επαναλήψεις με "
             "το gradient μας ξεχωρίζουν τις κλάσεις του k49.\n\n"
             "[Νούμερα: speedup = Table 2 κάτω, E3· συμφωνία = Table 1 και E6· εικόνα = scripts/embed.c.]")


# --------------------------------------------------------------------------------------------------
# Slide 2: οι δομές δεδομένων
# --------------------------------------------------------------------------------------------------
def slide2(prs):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    slide_title(s, "CSR for the graph, a Morton-sorted quadtree for the repulsion")
    sh = s.shapes

    lanes = [
        (1.45, "Rows of the graph", "P and attraction, in CSR",
         [("beta", "bisection per row; exp vectorized with AVX2"),
          ("sym", "P = (p(j|i) + p(i|j)) / 2n; a cursor per row finds p(i|j)"),
          ("attr", [("one pass over P in CSR order; the y", {}), ("j", {"sub": True}),
                    (" are gathered from memory", {})])]),
        (2.85, "Points", "repulsion, with a quadtree",
         [("build", "32-bit Morton keys, radix sort: every cell is a contiguous range"),
          ("centers", "summed from the leaves up, level by level"),
          ("walk", "explicit stack; accept a cell if diagonal / distance < θ = 0.5")]),
    ]
    BW, BH, X0, GAP = 2.65, 1.1, 2.45, 0.4
    for y, head, sub, boxes in lanes:
        text(sh, 0.6, y + 0.1, 1.7, 0.9, [[(head, {"bold": True, "size": 15})], [(sub, {"size": 12, "color": MUTED})]],
             name=f"Lane: {head}")
        for i, (ph, detail) in enumerate(boxes):
            x = X0 + i * (BW + GAP)
            box(sh, x, y, BW, BH, fill=tint(PCOLOR[ph], 0.82), line=PCOLOR[ph], lw=1.25,
                name=f"Phase: {PNAME[ph]}",
                paras=[[(PNAME[ph], {"bold": True, "size": 15})],
                       [(detail, {"size": 12})] if isinstance(detail, str) else
                       [(t, dict(o, size=12)) for t, o in detail]], space_after=2)
            if i < 2:
                arrow(sh, x + BW + 0.04, y + BH / 2, x + BW + GAP - 0.04, y + BH / 2)
        arrow(sh, X0 + 3 * BW + 2 * GAP + 0.04, y + BH / 2, 11.66, y + BH / 2)
    box(sh, 11.7, 1.45, 1.05, 2.5, fill=CARD, line="B8C0CC", name="Gradient",
        paras=[[("gradient", {"bold": True, "size": 15})],
               [("4 (F", {"size": 12}), ("attr", {"size": 12, "sub": True}), (" − F", {"size": 12}),
                ("rep", {"size": 12, "sub": True}), (")", {"size": 12})]],
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margins=(0.04, 0.05, 0.04, 0.05))

    # Κάτω αριστερά: το quad (4 παιδιά μαζί, ένας έλεγχος AVX2)
    box(sh, 0.6, 4.4, 5.95, 2.0, fill=CARD, name="Card: quads")
    for k, (dx, dy) in enumerate([(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)]):
        box(sh, 0.9 + dx, 4.85 + dy, 0.46, 0.46, fill=tint(PCOLOR["walk"], 0.7 - 0.12 * k), line=PCOLOR["walk"],
            radius=None, shape=MSO_SHAPE.RECTANGLE, name=f"Quad child {k + 1}")
    text(sh, 0.8, 5.9, 1.2, 0.3, ["128 bytes"], size=11, color=MUTED, align=PP_ALIGN.CENTER, name="Quad size")
    text(sh, 2.2, 4.6, 4.2, 1.7, [
        [("Quads", {"bold": True, "size": 15})],
        "The 4 children of a cell are stored together with their centers of mass: one AVX2 operation "
        "tests all four.",
        "Adaptive tree: ≤ 16 points per leaf, depth ≤ 16."], size=13, space_after=4, name="Quads text")

    # Κάτω δεξιά: τι έδωσαν οι δύο επιλογές μαζί
    box(sh, 6.8, 4.4, 5.95, 2.0, fill=CARD, name="Card: walk gain")
    text(sh, 7.05, 4.6, 5.5, 0.4, [[("Points in Morton order + quads", {"bold": True, "size": 15})]],
         name="Walk gain title")
    text(sh, 7.05, 5.05, 2.6, 1.1, [[("71 → 21 ms", {"size": 32, "bold": True})]], anchor=MSO_ANCHOR.MIDDLE,
         name="Walk gain stat")
    text(sh, 9.75, 5.0, 2.85, 1.25, [
        "sequential walk, k49_norm_10NN: Morton order 1.7×, then quads + AVX2 another 1.9–2.0×"],
         size=13, color=MUTED, anchor=MSO_ANCHOR.MIDDLE, name="Walk gain label")

    data_ref(s, "Data: EXPERIMENTS.md E8, E10")
    notes(s, "Ο υπολογισμός έχει δύο ανεξάρτητους κλάδους. Πάνω οι γραμμές του γραφήματος, σε CSR: το β κάθε "
             "γραμμής με διχοτόμηση (bisection) και exp με AVX2, μετά η συμμετρικοποίηση (symmetrization) με "
             "έναν cursor ανά γραμμή, και η έλξη σε ένα πέρασμα. Κάτω το δέντρο: κάθε σημείο παίρνει κλειδί "
             "Morton και ένα radix sort τα ταξινομεί, οπότε κάθε κελί είναι μια συνεχόμενη περιοχή σημείων. "
             "Τα τέσσερα παιδιά ενός κελιού είναι μαζί, σε ένα quad 128 bytes: το walk τα ελέγχει με μία "
             "εντολή AVX2. Και τα σημεία περνούν με σειρά Morton, άρα διαδοχικά σημεία βρίσκουν τα ίδια κελιά "
             "στην cache. Μαζί: το σειριακό walk από 71 σε 21 ms.\n\n"
             "[Αν ρωτήσουν για το όριο βάθους 16: το 61% των σημείων του coPapersDBLP είναι σε ομάδες ίδιων "
             "σημείων, που κανένα σπάσιμο δεν χωρίζει (E8).]")


# --------------------------------------------------------------------------------------------------
# Slide 3: ο παραλληλισμός
# --------------------------------------------------------------------------------------------------
def slide3(prs):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    slide_title(s, "Dynamic chunks everywhere; overlap pairs memory with compute")
    sh = s.shapes
    cards = [
        ("Split the work", "Every loop in chunks of ~1,000 nonzeros or 64 points, at most n/8p, so that each "
                           "thread gets at least 8. Handed out dynamically: degrees range from 1 to 3,299."),
        ("Build the tree in parallel", "Radix sort with a histogram per thread and a parallel prefix sum. Quads "
                                       "one level at a time, centers bottom-up, a barrier between levels."),
        ("Each tool its own way", "OpenMP: parallel for, schedule(dynamic). OpenCilk: cilk_for and work "
                                  "stealing. Pthreads: our own thread pool; idle threads spin 10 ms, then sleep."),
    ]
    for i, (h, body) in enumerate(cards):
        x = 0.6 + i * 4.15
        box(sh, x, 1.35, 3.85, 1.65, fill=CARD, name=f"Card: {h}",
            paras=[[(h, {"bold": True, "size": 15})], body], size=13, space_after=4,
            margins=(0.2, 0.15, 0.2, 0.1))

    text(sh, 0.6, 3.3, 12.15, 0.4, [[("Optimized mode (Pthreads, OpenCilk): after β, a memory-bound branch "
                                       "runs next to a compute-bound one", {"bold": True, "size": 16})]],
         name="Overlap title")
    rows = [(3.9, "all p threads"), (4.5, "A: round(p/4) threads"), (5.1, "R: the other threads")]
    for y, lab in rows:
        text(sh, 0.6, y, 1.9, 0.45, [lab], size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE, name=f"Lane: {lab}")
    H = 0.45

    def seg(x1, x2, y, ph, label, dash=None, fill=None, color=TEXT):
        c = PCOLOR.get(ph, "8A94A3")
        return box(sh, x1, y, x2 - x1, H, fill=fill or tint(c, 0.8), line=c, lw=1.0, dash=dash, radius=0.12,
                   name=f"Timeline: {label}", paras=[[(label, {"size": 12, "color": color})]],
                   align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margins=(0.03, 0, 0.03, 0))

    seg(2.6, 4.0, 3.9, "beta", "β, p(j|i)")
    seg(4.0, 11.0, 4.5, "sym", "symmetrization + attraction, fused: memory-bound (~3×)")
    seg(4.0, 5.1, 5.1, "build", "build")
    seg(5.1, 6.2, 5.1, "centers", "centers")
    seg(6.2, 9.6, 5.1, "walk", "walk: compute-bound (~8×)")
    seg(9.6, 11.0, 5.1, "sym", "help A", dash=MSO_LINE_DASH_STYLE.DASH, fill="FFFFFF")
    box(sh, 11.0, 3.9, 1.75, H, fill=CARD, line="8A94A3", lw=1.0, radius=0.12, name="Timeline: gradient",
        paras=[[("gradient", {"size": 12})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
        margins=(0.03, 0, 0.03, 0))
    arrow(sh, 2.6, 5.8, 12.75, 5.8, color="8A94A3", lw=1.25, name="Time axis")
    text(sh, 10.3, 5.85, 2.45, 0.3, ["time (not to scale)"], size=11, color=MUTED, align=PP_ALIGN.RIGHT,
         name="Time label")
    text(sh, 0.6, 6.25, 12.15, 0.6, [
        "Base mode runs the phases one after another, which gives the per-phase times. OpenMP keeps fusion only: "
        "nested parallel regions created new threads every time (147–166 against 119–122 ms)."],
         size=13, color=MUTED, name="Base mode and OpenMP")

    data_ref(s, "Data: EXPERIMENTS.md E13–E20")
    notes(s, "Όλοι οι βρόχοι κόβονται σε κομμάτια (chunks) των περίπου χιλίων μη μηδενικών ή 64 σημείων, με "
             "όριο n/8p, ώστε κάθε thread να παίρνει τουλάχιστον οκτώ. Μοιράζονται δυναμικά, γιατί οι γραμμές "
             "διαφέρουν πολύ σε κόστος. Το δέντρο χτίζεται κι αυτό παράλληλα: radix sort με ιστόγραμμα ανά "
             "thread και παράλληλο prefix sum, και τα quads ένα επίπεδο τη φορά, με barrier ανάμεσα. Στον "
             "optimized τρόπο, μετά το β, ο κλάδος A, που περιορίζεται από τη μνήμη, τρέχει σε p/4 threads "
             "δίπλα στον κλάδο R, που περιορίζεται από τους υπολογισμούς· δεν ανταγωνίζονται για τον ίδιο "
             "πόρο. Όταν τελειώσει ο R, βοηθά τον A. Στο OpenMP κράτησα μόνο το fusion.\n\n"
             "[Αν ρωτήσουν γιατί όχι overlap στο OpenMP: τα φωλιασμένα parallel της libgomp έφτιαχναν ~158 νέα "
             "threads ανά εκτέλεση· coPapersDBLP, 16 threads: 147–166 έναντι 119–122 ms (E20). Το ~3× και "
             "~8× στο σχήμα: τα speedup της έλξης και του walk στα 15 threads (E3).]")


# --------------------------------------------------------------------------------------------------
# Slide 4: τι περιορίζει κάθε φάση
# --------------------------------------------------------------------------------------------------
def slide4(prs, S, read, comp):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    slide_title(s, "Compute-bound phases scale 8–9×, memory-bound phases 1–4×")
    sh = s.shapes

    # Το speedup κάθε φάσης: σειριακό gcc / Pthreads με 15 threads, base mode (ο Table 2 του report).
    cd = CategoryChartData()
    cd.categories = GRAPHS
    for ph in PHASES:
        cd.add_series(PNAME[ph], [float(S[(g, "seq", "base", 1)][ph]) / float(S[(g, "pthreads", "base", 15)][ph])
                                  for g in GRAPHS], number_format="0.0")
    CX, CY, CW, CH = 0.5, 1.3, 8.1, 5.45
    PX, PY, PW, PH = 0.085, 0.13, 0.715, 0.76      # η περιοχή σχεδίασης (κλάσματα του γραφήματος)
    YMAX = 10.0
    grp = sh.add_group_shape()
    grp.name = "Speedup per phase (chart and machine limits)"
    # Τα όρια του μηχανήματος (make calibrate): γραμμές ΠΙΣΩ από το γράφημα (διάφανο φόντο), στη θέση της
    # τιμής τους, ώστε οι μπάρες και οι ετικέτες τους να μένουν πάνω από τις γραμμές.
    x1 = CX + CW * PX
    x2 = CX + CW * (PX + PW)
    limits = [(comp[16], f"arithmetic: {comp[16]:.1f}×", "16 threads vs 1"),
              (read[4] / read[1], f"read bandwidth: {read[4] / read[1]:.1f}×", "its peak, at 4 threads")]
    for v, l1, l2 in limits:
        y = CY + CH * (PY + PH * (1 - v / YMAX))
        arrow(grp.shapes, x1, y, x2, y, color="8A94A3", lw=1.5, head=False, dash=MSO_LINE_DASH_STYLE.DASH,
              name=f"Limit: {l1}")
        text(grp.shapes, x2 + 0.08, y - 0.27, CX + CW - x2 - 0.08, 0.55,
             [[(l1, {"bold": True, "size": 12})], [(l2, {"size": 11, "color": MUTED})]], name=f"Label: {l1}")

    gf = grp.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, I(CX), I(CY), I(CW), I(CH), cd)
    gf.name = "Chart: speedup per phase"
    ch = gf.chart
    chart_style(ch)
    no_fill(ch)
    plot_layout(ch, PX, PY, PW, PH)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 55, 0
    for ph, ser in zip(PHASES, plot.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(PCOLOR[ph])
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.0", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(10)
    dl.font.color.rgb = rgb(TEXT)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, YMAX, 2
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = '0"×"', False
    quiet_axis(va)
    axis_title(va, "speedup with 15 threads, Pthreads (× seq gcc)")
    ca = ch.category_axis
    quiet_axis(ca, size=13, gridlines=False)

    # Δεξιά: τα σύνολα του optimized mode με 15 threads (Table 2 κάτω)
    text(sh, 8.85, 1.3, 3.9, 0.4, [[("Total with 15 threads, optimized mode", {"bold": True, "size": 15})]],
         name="Totals title")
    tools = ["openmp", "cilk", "pthreads"]
    gft = sh.add_table(4, 4, I(8.85), I(1.8), I(3.9), I(2.4))
    gft.name = "Table: totals"
    tb = gft.table
    tb.first_row, tb.horz_banding = True, False
    for j, w in enumerate([1.35, 0.85, 0.85, 0.85]):
        tb.columns[j].width = I(w)
    tb.rows[0].height = I(0.36)
    for r in range(1, 4):
        tb.rows[r].height = I(0.68)

    def cell(r, c, paras, fill="FFFFFF", align=PP_ALIGN.CENTER):
        ce = tb.cell(r, c)
        ce.fill.solid()
        ce.fill.fore_color.rgb = rgb(fill)
        ce.vertical_anchor = MSO_ANCHOR.MIDDLE
        ce.margin_left = ce.margin_right = I(0.05)
        ce.margin_top = ce.margin_bottom = I(0.02)
        ce.text_frame.clear()
        fill_text(ce.text_frame, paras, align=align, anchor=MSO_ANCHOR.MIDDLE,
                  margins=(0.05, 0.02, 0.05, 0.02))
        tcPr = ce._tc.get_or_add_tcPr()
        ln = parse_xml(f'<a:lnB {nsdecls("a")} w="9525"><a:solidFill><a:srgbClr val="{GRID}"/></a:solidFill></a:lnB>')
        first_fill = tcPr.find(qn("a:solidFill"))
        first_fill.addprevious(ln)

    cell(0, 0, [[("", {"size": 12})]], fill=CARD)
    for j, v in enumerate(tools):
        cell(0, j + 1, [[(TNAME[v], {"size": 12, "bold": True})]], fill=CARD)
    for i, g in enumerate(GRAPHS):
        seq = float(S[(g, "seq", "base", 1)]["total"])
        cell(i + 1, 0, [[(g, {"size": 12, "bold": True})], [(f"seq {seq:.3g} ms", {"size": 11, "color": MUTED})]],
             align=PP_ALIGN.LEFT)
        for j, v in enumerate(tools):
            t = float(S[(g, v, "opt", 15)]["total"])
            cell(i + 1, j + 1, [[(f"{seq / t:.1f}×", {"size": 15, "bold": True})],
                                [(f"{t:.3g} ms", {"size": 11, "color": MUTED})]])

    text(sh, 8.85, 4.45, 3.9, 2.35, [
        [("Optimized vs base", {"bold": True}), (", same rounds, Pthreads: −21%, −2.6% and −24%. It pays "
                                                 "where the memory phases are large.", {})],
        [("15 threads, not 16", {"bold": True}), (": one hardware thread left to Windows. 15 is the best p, or "
                                                  "within the CI of the best, in 34 of 36 cases.", {})]],
         size=13, space_after=8, name="Notes on the results")

    data_ref(s, "Data: EXPERIMENTS.md E1, E3, E4")
    notes(s, "Το κύριο αποτέλεσμα: το speedup κάθε φάσης με 15 threads, στα Pthreads. Το walk, και το β στο "
             "k49 που έχει βάρη, φτάνουν 8–9×: όσο μεγαλώνει η αριθμητική του μηχανήματος, 8,4× στα 16 "
             "threads. Η έλξη και η συμμετρικοποίηση μένουν στο 2–4×: περιορίζονται από τη μνήμη, που φτάνει "
             "το πολύ 3,2× στα 4 threads και μετά πέφτει. Στα γραφήματα χωρίς βάρη και το β απλώς διαβάζει "
             "μνήμη. Γι' αυτό, στον base τρόπο, το k49 φτάνει 6,5× και το coPapersDBLP μόνο 5×· εκεί ο "
             "optimized τρόπος κερδίζει 24%. Μετράμε με 15 threads: με 16, κάθε δουλειά των Windows "
             "καθυστερεί ένα thread, και τα άλλα το περιμένουν στο barrier.\n\n"
             "[Αν ρωτήσουν για άγνωστο γράφημα 1 εκατ. κόμβων: synth1M_w, propagation blocking στη "
             "συμμετρικοποίηση, −37 έως −38% στο σύνολο στα 15 threads (E21). Τα ποσοστά του optimized: "
             "διάμεσος του λόγου opt / base ανά γύρο (E4).]")


# --------------------------------------------------------------------------------------------------
# Slide 5: ακριβές άθροισμα, πρόβλεψη, bug
# --------------------------------------------------------------------------------------------------
def slide5(prs, curves, cross):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    slide_title(s, "Exact sum, prediction and a bug")
    sh = s.shapes
    shown = [("seq", 1), ("openmp", 15), ("cilk", 15), ("pthreads", 15)]
    lo, hi = min(cross[k] for k in shown), max(cross[k] for k in shown)
    text(sh, 0.6, 1.3, 6.6, 0.45, [[(f"The exact O(n²) sum wins only below n ≈ {lo:,}–{hi:,}",
                                     {"bold": True, "size": 15})]], name="Crossover title")

    CX, CY, CW, CH = 0.5, 1.8, 6.75, 4.35
    PX, PY, PW, PH = 0.13, 0.04, 0.83, 0.68
    XLO, XHI, YLO, YHI = 100, 50000, 0.1, 20
    cd = XyChartData()
    for v, p in shown:
        ser = cd.add_series(f"{TNAME[v]}, {p} thread{'s' if p > 1 else ''}", number_format="0.00")
        for n, r in curves[(v, p)]:
            ser.add_data_point(n, r)
    grp = sh.add_group_shape()
    grp.name = "Crossover (chart, band and the line at 1)"

    def xf(n):
        return CX + CW * (PX + PW * (math.log10(n) - math.log10(XLO)) / (math.log10(XHI) - math.log10(XLO)))

    def yf(v):
        return CY + CH * (PY + PH * (1 - (math.log10(v) - math.log10(YLO)) / (math.log10(YHI) - math.log10(YLO))))

    # η λωρίδα του crossover, πίσω από το γράφημα (το γράφημα έχει διάφανο φόντο)
    box(grp.shapes, xf(lo), yf(YHI), xf(hi) - xf(lo), yf(YLO) - yf(YHI), fill="FBE3C6", radius=None,
        shape=MSO_SHAPE.RECTANGLE, name="Crossover band")
    gf = grp.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, I(CX), I(CY), I(CW), I(CH), cd)
    gf.name = "Chart: exact / Barnes-Hut"
    ch = gf.chart
    chart_style(ch)
    no_fill(ch)
    plot_layout(ch, PX, PY, PW, PH)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    for (v, p), ser in zip(shown, ch.plots[0].series):
        ser.smooth = False
        ser.format.line.color.rgb = rgb(TCOLOR[v])
        ser.format.line.width = Pt(2.25)
        if p > 1:
            ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        ser.marker.style = XL_MARKER_STYLE.NONE
    xa, ya = ch.category_axis, ch.value_axis
    log_axis(xa, XLO, XHI)
    log_axis(ya, YLO, YHI)
    # Σε λογαριθμικό άξονα το «autoZero» είναι το 1: ο άξονας x θα περνούσε από το y = 1. Το python-pptx
    # γράφει το crosses στον κάθετο άξονα: ya.crosses = πού πάνω στο y κόβει ο x.
    ya.crosses = XL_AXIS_CROSSES.MINIMUM
    xa.crosses = XL_AXIS_CROSSES.MINIMUM
    quiet_axis(xa)
    quiet_axis(ya)
    xa.tick_labels.number_format, xa.tick_labels.number_format_is_linked = "#,##0", False
    ya.tick_labels.number_format, ya.tick_labels.number_format_is_linked = "General", False
    axis_title(xa, "n (first n points of k49_norm_10NN)")
    axis_title(ya, "exact time / Barnes–Hut time")
    arrow(grp.shapes, xf(XLO), yf(1), xf(XHI), yf(1), color="3E4A59", lw=1.25, head=False, name="Line at 1")
    text(grp.shapes, xf(hi) + 0.08, yf(0.2) - 0.2, 2.0, 0.55, [f"crossover", f"n = {lo:,}–{hi:,}"], size=11,
         color=MUTED, name="Band label")
    text(grp.shapes, xf(XHI) - 2.2, yf(1) + 0.05, 2.15, 0.3, ["below 1: exact is faster"], size=11, color=MUTED,
         align=PP_ALIGN.RIGHT, name="Below-1 label")
    text(sh, 0.6, 6.25, 6.6, 0.6, [
        "On all 38,547 points Barnes–Hut is 13× faster with 1 thread and 15× with 15 threads (Pthreads)."],
         size=13, color=MUTED, name="Exact sum, full n")

    # Δεξιά: η πρόβλεψη και το bug
    box(sh, 7.55, 1.3, 5.2, 2.4, fill=CARD, name="Card: prediction")
    text(sh, 7.8, 1.45, 4.8, 0.4, [[("Prediction for coPapersDBLP, before running it", {"bold": True, "size": 15})]],
         name="Prediction title")
    text(sh, 7.8, 1.9, 4.8, 0.6, [[("691 → 583 ms", {"bold": True, "size": 30}),
                                   ("   predicted → measured", {"size": 13, "color": MUTED})]],
         anchor=MSO_ANCHOR.MIDDLE, name="Prediction stat")
    text(sh, 7.8, 2.6, 4.8, 1.2, [
        "The tree phases came out right; the row phases too high: the weights stream at 0.5 ns, not 1 ns, "
        "and the neighbours of a node are close in memory (median |i − j| = 70)."],
         size=13, name="Prediction text")
    box(sh, 7.55, 3.9, 5.2, 2.4, fill=CARD, name="Card: bug")
    text(sh, 7.8, 4.05, 4.8, 0.4, [[("Bug: a slow symmetrization", {"bold": True, "size": 15})]], name="Bug title")
    text(sh, 7.8, 4.5, 4.8, 0.6, [[("72.7 → 4.0 ms", {"bold": True, "size": 30}),
                                   ("   com-Amazon", {"size": 13, "color": MUTED})]],
         anchor=MSO_ANCHOR.MIDDLE, name="Bug stat")
    text(sh, 7.8, 5.2, 4.8, 1.1, [
        [("Binary search for p(i|j) in row j: 19–39 ns per nonzero, 10–12× the whole attraction. Fix: "
          "1/d", {}), ("j", {"sub": True}), (" for uniform rows, a cursor per row otherwise.", {})]],
         size=13, name="Bug text")
    text(sh, 7.55, 6.42, 5.2, 0.5, [
        "AI: Claude Code wrote the code from designs we agreed on; the binary search was its idea (NOTES.md)."],
         size=11, color=MUTED, name="Use of AI")

    data_ref(s, "Data: EXPERIMENTS.md E5, E7, E23")
    notes(s, "Τρία πράγματα που ζητά η εκφώνηση. Πρώτο, το ακριβές O(n²) άθροισμα, κι αυτό παράλληλο, με "
             "tiling: κερδίζει μόνο κάτω από 1.400 με 1.800 σημεία. Σε όλο το k49 το Barnes–Hut είναι 13 "
             "φορές ταχύτερο με ένα thread και 15 με δεκαπέντε. Δεύτερο, η πρόβλεψη για το coPapersDBLP, "
             "γραμμένη πριν το τρέξω: 691 ms, μετρήθηκαν 583. Οι φάσεις του δέντρου βγήκαν σωστές· των "
             "γραμμών όχι, γιατί η μνήμη ήταν ταχύτερη απ' όσο υπέθεσα. Τρίτο, ένα bug απόδοσης: η "
             "συμμετρικοποίηση έψαχνε το p(i|j) με δυαδική αναζήτηση. Με έναν cursor ανά γραμμή, στο "
             "com-Amazon από 72,7 σε 4 ms. Ευχαριστώ.\n\n"
             "[Το γράφημα δείχνει seq με 1 thread και τα τρία εργαλεία με 15· οι γραμμές με 1 thread των "
             "εργαλείων πέφτουν μέσα στην ίδια λωρίδα (E5, Fig. 2 του report).]")


def main():
    if os.path.exists(OUT) and os.environ.get("FORCE") != "1":
        sys.exit(f"{OUT} exists: it may hold edits made in PowerPoint. Rerun with FORCE=1 to overwrite it.")
    S = load_summary()
    read, comp = load_calibration()
    curves, cross = load_crossover()
    prs = Presentation()
    setup(prs)
    slide1(prs, S)
    slide2(prs)
    slide3(prs)
    slide4(prs, S, read, comp)
    slide5(prs, curves, cross)
    cp = prs.core_properties
    cp.title = "Graph t-SNE gradient with Barnes–Hut"
    cp.author = cp.last_modified_by = "Aristeidis Aristeidou"
    cp.subject = "PDS 2026, Homework 1"
    prs.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
