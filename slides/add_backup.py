"""Προσθέτει στο slides/slides.pptx μία κρυφή εφεδρική διαφάνεια (6η): speedup ως προς το p.

Γιατί χωριστό script: το make_slides.py έφτιαξε τις 5 διαφάνειες της ομιλίας, και μετά το .pptx αλλάζει με
το χέρι στο PowerPoint· ένα νέο τρέξιμό του θα έσβηνε αυτές τις αλλαγές. Αυτό το script ΠΡΟΣΘΕΤΕΙ μία
διαφάνεια στο υπάρχον αρχείο και δεν αγγίζει τις άλλες.

Γιατί κρυφή: η εκφώνηση ζητά 5 διαφάνειες σε ≤ 4 λεπτά. Η 6η δεν εμφανίζεται στην προβολή· στις ερωτήσεις
(«πώς κλιμακώνει με το p;») ο ομιλητής πληκτρολογεί 6 και Enter.

Τι δείχνει: το speedup κάθε εργαλείου ως προς το σειριακό gcc, σε κάθε p, base και optimized, για τα τρία
γραφήματα (ό,τι το μεσαίο πάνελ του Fig. 1 του report), με γραφήματα του PowerPoint (Edit Data). Μόνο speedup,
όχι και χρόνους: μαζί θα ήταν 36 γραμμές σε μία διαφάνεια· οι χρόνοι με 15 threads είναι στο slide 4.

Χρήση (από τη ρίζα του repo, με το python-pptx του venv):
    ~/.venvs/slides/bin/python slides/add_backup.py [είσοδος.pptx [έξοδος.pptx]]
Χωρίς ορίσματα αλλάζει το slides/slides.pptx επί τόπου. Αρνείται αν το αρχείο έχει ήδη τη διαφάνεια.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_slides as M  # noqa: E402  (τα χρώματα, τα δεδομένα και τα βοηθητικά των 5 διαφανειών)
from pptx import Presentation  # noqa: E402
from pptx.chart.data import XyChartData  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE  # noqa: E402
from pptx.enum.dml import MSO_LINE_DASH_STYLE  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches as I, Pt  # noqa: E402

TITLE = "Backup: speedup rises up to 15 threads, falls above 16"
TOOLS = ["openmp", "cilk", "pthreads"]


def minus(s):
    """Το σύμβολο πλην (−) αντί για το ενωτικό (-) που γράφει η Python."""
    return s.replace("-", "−")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else M.OUT
    dst = sys.argv[2] if len(sys.argv) > 2 else src
    prs = Presentation(src)
    for sl in prs.slides:
        if sl.shapes.title is not None and sl.shapes.title.text_frame.text.startswith("Backup:"):
            sys.exit(f"{src} already has the backup slide: nothing to do.")

    S = M.load_summary()
    P = sorted({k[3] for k in S if k[0] == M.GRAPHS[0] and k[1] == "pthreads" and k[2] == "base"})

    def sp(g, v, m, p):
        # η ίδια βάση με τον Table 2 και το Fig. 1 του report: σειριακό gcc, base, 1 thread
        return float(S[(g, "seq", "base", 1)]["total"]) / float(S[(g, v, m, p)]["total"])

    # Τα νούμερα του κειμένου, πάνω σε ΟΛΕΣ τις 18 γραμμές (3 γραφήματα × 3 εργαλεία × 2 modes)· τυπώνονται για
    # έλεγχο. Κάθε εύρος βγαίνει από όλες τις εκδόσεις, όχι από μία.
    lines = [(g, v, m) for g in M.GRAPHS for v in TOOLS for m in ("base", "opt")]
    at4 = [sp(*l, 4) for l in lines]
    gain = [sp(*l, 15) / sp(*l, 8) - 1 for l in lines]          # από 8 σε 15 threads
    d16 = [sp(*l, 16) / sp(*l, 15) - 1 for l in lines]          # 16 ως προς 15
    over = [sp(*l, p) for l in lines for p in (24, 32)]         # περισσότερα threads από τα 16 hardware threads
    print(f"p=4: {min(at4):.2f}-{max(at4):.2f}   8->15: +{min(gain):.0%}..+{max(gain):.0%}   "
          f"16 vs 15: {min(d16):+.1%}..{max(d16):+.1%}   24/32: {min(over):.2f}-{max(over):.2f}")

    s = prs.slides.add_slide(prs.slide_layouts[5])     # «Title Only»: έχει το υποσέλιδο και τον αριθμό
    s._element.set("show", "0")                         # κρυφή: δεν εμφανίζεται στην προβολή
    M.slide_title(s, TITLE)
    sh = s.shapes

    # Υπόμνημα σε μία γραμμή, από σχήματα (ένα για τα τρία γραφήματα): χρώμα = εργαλείο, είδος γραμμής = mode,
    # όπως στο Fig. 1 του report. Τα πλάτη των κειμένων εκτιμώνται από το πλήθος των χαρακτήρων (13pt Calibri).
    x, y = 0.6, 1.33
    for v in TOOLS:
        M.box(sh, x, y - 0.08, 0.16, 0.16, fill=M.TCOLOR[v], radius=None, shape=MSO_SHAPE.RECTANGLE,
              name=f"Legend swatch: {M.TNAME[v]}")
        M.text(sh, x + 0.24, y - 0.15, 1.2, 0.3, [M.TNAME[v]], size=13, anchor=MSO_ANCHOR.MIDDLE,
               name=f"Legend: {M.TNAME[v]}")
        x += 0.24 + 0.09 * len(M.TNAME[v]) + 0.35
    x += 0.3
    for label, dash, mark in [("base (phase by phase)", None, True),
                              ("optimized", MSO_LINE_DASH_STYLE.DASH, False),
                              ("ideal (= p)", MSO_LINE_DASH_STYLE.DASH_DOT, False)]:
        M.arrow(sh, x, y, x + 0.5, y, color="6B7684", lw=2.0, head=False, dash=dash, name=f"Legend line: {label}")
        if mark:
            M.box(sh, x + 0.19, y - 0.06, 0.12, 0.12, fill="6B7684", shape=MSO_SHAPE.OVAL, radius=None,
                  name="Legend marker")
        M.text(sh, x + 0.6, y - 0.15, 2.6, 0.3, [label], size=13, anchor=MSO_ANCHOR.MIDDLE,
               name=f"Legend: {label}")
        x += 0.6 + 0.085 * len(label) + 0.4

    # Τρία γραφήματα με τους ΙΔΙΟΥΣ άξονες (0–32 threads, speedup 0–10), ώστε να συγκρίνονται με μια ματιά.
    # Σταθερή περιοχή σχεδίασης (plot_layout), για να πέφτουν οι ετικέτες «8 cores» / «16 hardware threads»
    # δίπλα στις κάθετες γραμμές του πλέγματος.
    CW, CH, CY, GAP = 4.1, 4.15, 1.95, 0.08
    PX, PY, PW, PH = 0.13, 0.03, 0.83, 0.78
    XMAX = 32
    for i, g in enumerate(M.GRAPHS):
        cx = 0.45 + i * (CW + GAP)
        M.text(sh, cx + CW * PX, CY - 0.35, CW * PW, 0.33, [[(g, {"bold": True, "size": 15})]],
               align=PP_ALIGN.CENTER, name=f"Graph name: {g}")
        cd = XyChartData()
        order = []
        for v in TOOLS:
            for m in ("base", "opt"):
                ser = cd.add_series(f"{M.TNAME[v]} {m}", number_format="0.00")
                for p in P:
                    ser.add_data_point(p, round(sp(g, v, m, p), 3))
                order.append((v, m))
        # το ιδανικό speedup (= p) ως ευθεία ως το πάνω όριο του άξονα (10)
        ide = cd.add_series("ideal (= p)", number_format="0")
        for p in (1, 10):
            ide.add_data_point(p, p)
        gf = sh.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, I(cx), I(CY), I(CW), I(CH), cd)
        gf.name = f"Chart: speedup, {g}"
        ch = gf.chart
        M.chart_style(ch)
        M.no_fill(ch)
        M.plot_layout(ch, PX, PY, PW, PH)
        ch.has_legend = False
        sers = list(ch.plots[0].series)
        for (v, m), ser in zip(order, sers):
            ser.smooth = False
            ser.format.line.color.rgb = M.rgb(M.TCOLOR[v])
            ser.format.line.width = Pt(2.0)
            if m == "opt":
                ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
                ser.marker.style = XL_MARKER_STYLE.NONE
            else:
                ser.marker.style = XL_MARKER_STYLE.CIRCLE
                ser.marker.size = 5
                ser.marker.format.fill.solid()
                ser.marker.format.fill.fore_color.rgb = M.rgb(M.TCOLOR[v])
                ser.marker.format.line.color.rgb = M.rgb(M.TCOLOR[v])
        ide = sers[-1]
        ide.smooth = False
        ide.format.line.color.rgb = M.rgb("8A94A3")
        ide.format.line.width = Pt(1.25)
        ide.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH_DOT
        ide.marker.style = XL_MARKER_STYLE.NONE
        xa, ya = ch.category_axis, ch.value_axis
        xa.minimum_scale, xa.maximum_scale, xa.major_unit = 0, XMAX, 8
        ya.minimum_scale, ya.maximum_scale, ya.major_unit = 0, 10, 2
        M.quiet_axis(xa)
        M.quiet_axis(ya)
        xa.tick_labels.number_format, xa.tick_labels.number_format_is_linked = "0", False
        ya.tick_labels.number_format, ya.tick_labels.number_format_is_linked = "0", False
        M.axis_title(xa, "threads p")
        if i == 0:
            M.axis_title(ya, "speedup vs seq gcc")

            # οι κάθετες γραμμές του πλέγματος στο 8 και στο 16 = πυρήνες και hardware threads· ετικέτες μόνο
            # στο πρώτο γράφημα, κοντά στον άξονα x, όπου δεν περνά καμία καμπύλη
            def xf(p):
                return cx + CW * (PX + PW * p / XMAX)
            yb = CY + CH * (PY + PH) - 0.5
            M.text(sh, xf(8) + 0.04, yb, 0.8, 0.45, ["8 cores"], size=10, color=M.MUTED, name="Label: 8 cores")
            M.text(sh, xf(16) + 0.04, yb, 0.9, 0.45, ["16 hardware", "threads"], size=10, color=M.MUTED,
                   name="Label: 16 hardware threads")

    M.text(sh, 0.6, 6.12, 12.1, 0.85, [
        [("1–4 threads: ", {"bold": True}),
         (f"{min(at4):.1f}–{max(at4):.1f}× at 4, where read bandwidth peaks.   ", {}),
         ("8 → 15: ", {"bold": True}),
         (f"+{min(gain):.0%} to +{max(gain):.0%}, from the compute-bound phases.", {})],
        [("16: ", {"bold": True}), (minus(f"same as 15 or slower (down to {min(d16):.0%}).   "), {}),
         ("24 and 32 (more threads than the 16 hardware threads): ", {"bold": True}),
         (f"{min(over):.1f}–{max(over):.1f}×.", {})]],
        size=13, space_after=4, name="Takeaways")
    M.data_ref(s, "Data: EXPERIMENTS.md E1, E3, E4")
    M.notes(s, "[Εφεδρική, κρυφή: δεν τη δείχνω στην ομιλία. Αν ρωτήσουν για την κλιμάκωση: στην προβολή "
               "πληκτρολογώ 6 και Enter.]\n\n"
               "Speedup ως προς το σειριακό gcc, για κάθε p. Χρώμα = εργαλείο· συνεχής γραμμή = base, φάση-φάση· "
               "διακεκομμένη = optimized. Ως τα 4 threads 3 με 3,7 φορές: εκεί κορυφώνεται το read bandwidth. "
               "Από 8 σε 15 κερδίζουμε 10 με 40% ακόμα, από τις φάσεις υπολογισμού, όπως το walk. Το 16ο thread "
               "δεν βοηθά: με πιασμένα και τα 16, κάθε δουλειά των Windows σταματά ένα thread και τα άλλα το "
               "περιμένουν στο barrier. Πάνω από 16 (oversubscription) πέφτει στο 2 με 6: threads που κάνουν spin "
               "παίρνουν τη CPU από threads με δουλειά. Το optimized κερδίζει πολύ στο coPapersDBLP, σχεδόν "
               "τίποτα στο com-Amazon (E4, slide 4).")
    prs.save(dst)
    print(f"wrote {dst} ({len(prs.slides)} slides, the last one hidden)")


if __name__ == "__main__":
    main()
