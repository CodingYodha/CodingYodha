"""Regenerates the artwork in assets/. Edit the text below, then: python build.py
Painted layers are generated here; lettering becomes vector outlines so it looks the same everywhere.
(Devanagari outlines come from deva.json, made once by deva.ps1.)"""
import base64, html, io, json, math, os, random
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen

FDIR = os.path.expandvars("%LOCALAPPDATA%/Microsoft/Windows/Fonts/")
FONTS = {k: TTFont(FDIR + f"CormorantGaramond-{v}.ttf") for k, v in
         {"bold": "Bold", "semi": "SemiBold", "italic": "MediumItalic"}.items()}
DEVA = json.load(open("deva.json", encoding="utf-8-sig"))

INK, PAPER, NAVY, CRIMSON = "#24190f", "#f1e3c4", "#122d4f", "#96251f"
RED, GOLD, LIGHTGOLD, TEAL, OCHRE = "#c4471f", "#c2922f", "#e8c46a", "#1f5f66", "#a86a18"


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ---------------------------------------------------------------- painting tools
class Canvas:
    """Raster painting surface, drawn at SS x the layout size."""
    SS = 2

    def __init__(self, w, h, seed=1):
        self.w, self.h = w * self.SS, h * self.SS
        self.rnd, self.np = random.Random(seed), np.random.default_rng(seed)
        base = np.array(rgb(PAPER), float)
        a = base + self.noise(220)[..., None] * 9 + self.noise(55)[..., None] * 4 + self.noise(3)[..., None] * 7
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        edge = np.minimum(np.minimum(xx, self.w - 1 - xx), np.minimum(yy, self.h - 1 - yy)) / (70 * self.SS)
        age = np.clip(1 - edge * (1 + self.noise(50) * .5), 0, 1)[..., None]
        a = a * (1 - age * .5) + np.array((150, 105, 55)) * age * .5
        self.img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")

    def noise(self, cell):
        """Smooth noise in roughly -1..1, feature size `cell` layout px."""
        c = max(2, int(cell * self.SS))
        small = self.np.normal(0, .5, (self.h // c + 3, self.w // c + 3)).astype(np.float32)
        big = Image.fromarray(small).resize((small.shape[1] * c, small.shape[0] * c), Image.BICUBIC)
        return np.asarray(big)[:self.h, :self.w]

    def P(self, pts):
        return [(x * self.SS, y * self.SS) for x, y in pts]

    def mask(self):
        m = Image.new("L", (self.w, self.h), 0)
        return m, ImageDraw.Draw(m)

    def fill(self, mask, color, alpha=1.0, mottle=20, rough=0):
        """Lay pigment through a mask, with mottling and optionally torn edges."""
        box = mask.getbbox()
        if not box:
            return
        m = np.asarray(mask, np.float32) / 255
        if rough:
            yy, xx = np.mgrid[0:self.h, 0:self.w]
            dx, dy = self.noise(5) * rough * self.SS, self.noise(6) * rough * self.SS
            m = m[np.clip(yy + dy, 0, self.h - 1).astype(int), np.clip(xx + dx, 0, self.w - 1).astype(int)]
        tex = self.noise(28) * mottle + self.noise(2) * mottle * .5
        col = np.clip(np.array(rgb(color), np.float32) + tex[..., None], 0, 255)
        layer = np.dstack([col, m * 255 * alpha]).astype(np.uint8)
        self.img.alpha_composite(Image.fromarray(layer, "RGBA"))

    def poly(self, pts, color, **kw):
        m, d = self.mask()
        d.polygon(self.P(pts), fill=255)
        self.fill(m, color, **kw)

    def disc(self, x, y, r, color, **kw):
        m, d = self.mask()
        d.ellipse(self.P([(x - r, y - r), (x + r, y + r)]), fill=255)
        self.fill(m, color, **kw)

    def ring(self, x, y, r, color, width=1, alpha=.6):
        m, d = self.mask()
        d.ellipse(self.P([(x - r, y - r), (x + r, y + r)]), outline=255, width=max(1, int(width * self.SS)))
        self.fill(m, color, alpha=alpha, mottle=0)

    def stroke(self, pts, color, width, alpha=1.0, mottle=12):
        m, d = self.mask()
        n = len(pts) - 1
        for i in range(n):
            w = max(1, int(width * self.SS * (.25 + .75 * math.sin(math.pi * (i + .5) / n) ** .5)))
            seg = self.P(pts[i:i + 2])
            d.line(seg, fill=255, width=w)
            d.ellipse([seg[1][0] - w / 2, seg[1][1] - w / 2, seg[1][0] + w / 2, seg[1][1] + w / 2], fill=255)
        self.fill(m, color, alpha=alpha, mottle=mottle)

    def cloud(self, x, y, R, turn=1, start=0.0):
        """A curling brush-stroke cloud: many bristle lines along a spiral."""
        layers = [("#0e2440", 1.0, 70, 10), ("#1d4670", .9, 45, 6), ("#4c7ea3", .85, 30, 4), ("#eadfc2", .9, 18, 2.4)]
        for color, alpha, count, width in layers:
            m, d = self.mask()
            for _ in range(count):
                off = self.rnd.gauss(0, R * .13)
                t0, t1 = self.rnd.uniform(0, .45), self.rnd.uniform(.55, 1)
                pts = []
                for i in range(50):
                    t = t0 + (t1 - t0) * i / 49
                    r = R * (1.25 - t) + off * (1 - t * .7)
                    a = start + turn * t * 1.6 * math.tau
                    pts.append((x + math.cos(a) * r + (1 - t) ** 3 * R * .9 * turn, y + math.sin(a) * r * .72))
                d.line(self.P(pts), fill=255, width=max(1, int(self.rnd.uniform(.4, 1) * width * self.SS)), joint="curve")
            self.fill(m, color, alpha=alpha, mottle=14)

    def flower(self, x, y, r, color, heart):
        for i in range(5):
            a = i * math.tau / 5 + r
            self.disc(x + math.cos(a) * r * .7, y + math.sin(a) * r * .7, r * .55, color, mottle=18)
        self.disc(x, y, r * .28, heart, mottle=6)

    def branch(self, x, y, angle, length, color, heart, depth=4):
        ex, ey = x + math.cos(angle) * length, y + math.sin(angle) * length
        mx, my = (x + ex) / 2 + self.rnd.uniform(-9, 9), (y + ey) / 2 + self.rnd.uniform(-9, 9)
        self.stroke([(x, y), (mx, my), (ex, ey)], color, depth * 1.2)
        for _ in range(3):
            lx, ly = self.rnd.uniform(-16, 16), self.rnd.uniform(-16, 16)
            self.flower(mx + lx, my + ly, self.rnd.uniform(4, 9), color, heart)
        if depth > 1:
            for da in (-.6, .5):
                self.branch(ex, ey, angle + da + self.rnd.uniform(-.2, .2), length * .76, color, heart, depth - 1)

    def lotus(self, x, y, s, color, line):
        for a, k in ((-78, .72), (78, .72), (-52, .86), (52, .86), (-26, .96), (26, .96), (0, 1.08)):
            a = math.radians(a - 90)
            ux, uy, L = math.cos(a), math.sin(a), s * k
            side = [(x + ux * L * t - uy * math.sin(math.pi * t) * s * .17 * w, y + uy * L * t + ux * math.sin(math.pi * t) * s * .17 * w)
                    for w, ts in ((1, range(0, 21)), (-1, range(20, -1, -1))) for t in (i / 20 for i in ts)]
            self.poly(side, color, mottle=22)
            self.stroke(side + side[:1], line, 1.4, alpha=.8)

    def skyline(self, x0, x1, base, color, alpha):
        """Faded temple towers."""
        x = x0
        while x < x1:
            w, h = self.rnd.uniform(34, 70), self.rnd.uniform(45, 125)
            left = [(x + w * .5 * (i / 8) ** 1.7 * .9, base - h * (1 - i / 8) - (3 if i % 2 else 0)) for i in range(9)]
            pts = [(x, base)] + [(x + w / 2 - w / 2 * ((i / 8) ** .7), base - h + h * i / 8 + (4 if i % 2 else 0)) for i in range(8, -1, -1)]
            pts += [(x + w / 2 + w / 2 * ((i / 8) ** .7), base - h + h * i / 8 + (4 if i % 2 else 0)) for i in range(9)] + [(x + w, base)]
            self.poly(pts, color, alpha=alpha, mottle=10)
            self.disc(x + w / 2, base - h - 6, 5, color, alpha=alpha)
            self.stroke([(x + w / 2, base - h - 8), (x + w / 2, base - h - 24)], color, 2.5, alpha=alpha)
            x += w * .85

    def flag(self, x, y, h, size, color):
        self.stroke([(x, y), (x + 1, y + h)], "#5a3a16", 7)
        self.disc(x, y - 6, 6, GOLD)
        wave = lambda t: math.sin(t * 6.5) * size * .07 * (.3 + t)
        top = [(x + size * t, y + 4 + size * .2 * t + wave(t)) for t in (i / 20 for i in range(21))]
        bot = [(x + size * t, y + size * .72 - size * .2 * t + wave(t)) for t in (i / 20 for i in range(20, -1, -1))]
        self.poly(top + bot, color, mottle=24)
        self.stroke(top, LIGHTGOLD, 3)
        cx, cy = x + size * .36, y + size * .37
        for i in range(12):
            a = i * math.tau / 12
            self.stroke([(cx, cy), (cx + math.cos(a) * size * .17, cy + math.sin(a) * size * .17)], LIGHTGOLD, 3)
        self.disc(cx, cy, size * .09, LIGHTGOLD)

    def border(self, y, height):
        W = self.w / self.SS
        self.poly([(0, y), (W, y), (W, y + height), (0, y + height)], NAVY, mottle=14)
        for yy in (y + 3, y + height - 3):
            self.stroke([(0, yy), (W / 2, yy), (W, yy)], GOLD, 2.5)
        c, r = y + height / 2, height * .28
        for i in range(int(W // 34) + 1):
            x = i * 34 + 10
            self.poly([(x, c - r), (x + r, c), (x, c + r), (x - r, c)], GOLD, mottle=30)
            self.disc(x + 17, c, 2.4, LIGHTGOLD)

    def specks(self, n, color):
        for _ in range(n):
            self.disc_fast(self.rnd.uniform(0, self.w), self.rnd.uniform(0, self.h), self.rnd.uniform(.6, 2.4), color)

    def disc_fast(self, x, y, r, color):
        ImageDraw.Draw(self.img, "RGBA").ellipse([x - r, y - r, x + r, y + r], fill=rgb(color) + (70,))

    def data_uri(self, scale=1.5):
        out = self.img.convert("RGB").resize((int(self.w / self.SS * scale), int(self.h / self.SS * scale)), Image.LANCZOS)
        b = io.BytesIO()
        out.save(b, "JPEG", quality=84, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


# ---------------------------------------------------------------- vector layer
class Svg:
    def __init__(self, w, h, label, radius=14):
        self.w, self.h, self.label, self.r = w, h, label, radius
        self.body, self.glyphs, self.css = [], {}, []

    def add(self, s):
        self.body.append(s)

    def paint(self, canvas):
        self.add(f'<image width="{self.w}" height="{self.h}" href="{canvas.data_uri()}"/>')

    def width(self, s, size, font):
        f = FONTS[font]
        cmap, gs = f.getBestCmap(), f.getGlyphSet()
        return sum(gs[cmap[ord(c)]].width for c in s) * size / f["head"].unitsPerEm

    def text(self, x, y, s, size, font="semi", fill=INK, anchor="start"):
        f = FONTS[font]
        cmap, gs, k = f.getBestCmap(), f.getGlyphSet(), size / f["head"].unitsPerEm
        adv, uses = 0, []
        for ch in s:
            name = cmap[ord(ch)]
            gid = f"{font}-{ord(ch)}"
            if gid not in self.glyphs:
                pen = SVGPathPen(gs)
                gs[name].draw(pen)
                self.glyphs[gid] = pen.getCommands()
            uses.append(f'<use href="#{gid}" x="{adv}"/>')
            adv += gs[name].width
        x -= adv * k * {"start": 0, "middle": .5, "end": 1}[anchor]
        self.add(f'<g transform="translate({x:.1f} {y}) scale({k:.5f} {-k:.5f})" fill="{fill}">{"".join(uses)}</g>')

    def deva(self, key, x, y, height, fill, anchor="start"):
        g = DEVA[key]
        k = height / g["h"]
        x -= g["w"] * k * {"start": 0, "middle": .5, "end": 1}[anchor]
        self.add(f'<path transform="translate({x:.1f} {y}) scale({k:.4f})" d="{g["d"]}" fill="{fill}"/>')

    def save(self, path):
        label = html.escape(self.label)
        defs = "".join(f'<path id="{i}" d="{d}"/>' for i, d in self.glyphs.items())
        css = "".join(self.css) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
        open(path, "w", encoding="utf-8").write(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{label}">'
            f'<title>{label}</title><style>{css}</style><defs>{defs}<clipPath id="card"><rect width="{self.w}" height="{self.h}" rx="{self.r}"/></clipPath></defs>'
            f'<g clip-path="url(#card)">{"".join(self.body)}</g></svg>')


# ---------------------------------------------------------------- hero
def hero():
    W, H = 1200, 660
    c = Canvas(W, H, 11)
    c.poly([(800, 150), (1178, 138), (1184, 560), (808, 566)], NAVY, rough=7)
    c.poly([(1040, 205), (1188, 200), (1190, 450), (1046, 456)], CRIMSON, rough=7)
    c.poly([(690, 420), (835, 414), (840, 566), (694, 570)], TEAL, alpha=.85, rough=9)
    c.disc(925, 255, 182, RED, mottle=30, rough=3)
    for r, a in ((200, .55), (214, .4), (232, .28), (252, .18)):
        c.ring(925, 255, r, "#7a4a1c", 1.2, a)
    c.branch(1185, 440, -2.1, 62, LIGHTGOLD, CRIMSON)
    c.skyline(640, 1200, 590, "#6b4a2a", .42)
    c.flag(728, 150, 440, 112, CRIMSON)
    c.cloud(1090, 62, 92, 1, 2.4)
    c.cloud(925, 42, 58, -1, .4)
    c.cloud(800, 72, 44, 1, 1.2)
    c.cloud(1170, 150, 46, -1, 2.0)
    c.border(590, 34)
    c.poly([(0, 624), (W, 624), (W, H), (0, H)], CRIMSON)
    c.lotus(1128, 590, 76, "#a8331f", LIGHTGOLD)
    c.specks(700, "#7a4a1c")

    s = Svg(W, H, "Shivaprasad B. Gowda (CodingYodha). AI and ML engineer and researcher. B.Tech CSE (AI and ML), IIIT Nagpur. "
                  "Research intern at IIT Roorkee. Now learning backend and agentic engineering.")
    s.paint(c)

    # name plate
    s.add(f'<rect x="62" y="52" width="384" height="92" fill="{NAVY}"/><rect x="69" y="59" width="370" height="78" fill="none" stroke="{GOLD}" stroke-width="2"/>')
    s.deva("yoddha", 88, 60, 74, LIGHTGOLD)
    s.add(f'<path d="M235 72V124" stroke="{GOLD}" stroke-width="1.5"/>')
    s.text(252, 108, "CodingYodha", 29, "semi", PAPER)

    s.text(58, 244, "Shivaprasad", 112, "bold")
    s.text(60, 340, "B. Gowda", 112, "bold", CRIMSON)
    s.add(f'<path d="M64 372H286M326 372H548" stroke="{GOLD}" stroke-width="3"/><path d="M306 360l12 12-12 12-12-12z" fill="{CRIMSON}"/>')
    s.text(62, 424, "AI / ML Engineer and Researcher", 45, "bold", NAVY)
    s.text(63, 464, "Deep Learning \u00b7 NLP \u00b7 Computer Vision", 31)
    s.text(63, 502, "B.Tech CSE (AI & ML), IIIT Nagpur", 29, "italic")
    s.text(63, 536, "Research Intern, IIT Roorkee", 29, "italic")
    label = "Now learning: Backend + Agentic Engineering"
    w = s.width(label, 25, "bold") + 56
    s.add(f'<rect x="62" y="550" width="{w:.0f}" height="34" fill="{INK}"/><circle cx="80" cy="567" r="5.5" fill="{LIGHTGOLD}" class="pulse"/>')
    s.text(96, 575, label, 25, "bold", PAPER)

    # chakra wheel with a neural network inside
    cx, cy = 945, 345
    s.add(f'<circle cx="{cx}" cy="{cy}" r="166" fill="{NAVY}" opacity=".93"/>')
    s.add(f'<g class="spin" style="transform-origin:{cx}px {cy}px">')
    for r, sw in ((166, 9), (150, 2), (132, 3)):
        s.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{GOLD}" stroke-width="{sw}"/>')
    for i in range(32):
        a = i * math.tau / 32
        x, y = cx + math.cos(a) * 141, cy + math.sin(a) * 141
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5 if i % 2 else 3}" fill="{LIGHTGOLD}"/>')
    for i in range(16):
        a = i * math.tau / 16
        x, y = cx + math.cos(a) * 180, cy + math.sin(a) * 180
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{GOLD}" stroke="{INK}" stroke-width="1.5"/>')
    s.add("</g>")
    layers = [[(cx - 90, cy + d) for d in (-52, 0, 52)], [(cx - 30, cy + d) for d in (-78, -26, 26, 78)],
              [(cx + 30, cy + d) for d in (-78, -26, 26, 78)], [(cx + 90, cy + d) for d in (-26, 26)]]
    rnd, n = random.Random(4), 0
    for a, b in zip(layers, layers[1:]):
        for x1, y1 in a:
            for x2, y2 in b:
                d = f"M{x1} {y1}L{x2} {y2}"
                s.add(f'<path d="{d}" stroke="{LIGHTGOLD}" stroke-width="1" opacity=".35"/>')
                n += 1
                if n % 3 == 0:
                    s.add(f'<circle r="3.5" fill="#fff3d0"><animateMotion dur="{rnd.uniform(1.6, 3.2):.1f}s" begin="{rnd.uniform(0, 2):.1f}s" repeatCount="indefinite" path="{d}"/></circle>')
    for li, layer in enumerate(layers):
        for i, (x, y) in enumerate(layer):
            s.add(f'<circle cx="{x}" cy="{y}" r="11" fill="{RED if li == 3 else GOLD}" stroke="{PAPER}" stroke-width="2"/>')
    s.deva("motto", 40, 624, 33, LIGHTGOLD)
    motto_end = 40 + DEVA["motto"]["w"] * 33 / DEVA["motto"]["h"]
    s.text(motto_end + 20, 649, "patience \u00b7 focus \u00b7 victory", 23, "italic", PAPER)
    s.text(1160, 649, "Deep learning from scratch \u00b7 paper code \u00b7 real-time CV", 24, "italic", PAPER, "end")
    s.css.append(".spin{animation:sp 60s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}"
                 ".pulse{animation:pu 1.6s infinite}@keyframes pu{50%{opacity:.25}}")
    s.save("assets/hero.svg")


# ---------------------------------------------------------------- section headers
def header(name, title, color, seed):
    W, H = 1200, 104
    c = Canvas(W, H, seed)
    c.poly([(0, 0), (92, 0), (84, H), (0, H)], color, rough=6)
    c.poly([(98, 0), (112, 0), (104, H), (90, H)], GOLD, rough=4)
    c.lotus(45, 76, 48, "#d9a63f", PAPER)
    c.cloud(1110, 40, 46, -1, .6)
    c.cloud(1185, 80, 36, 1, 2.2)
    c.specks(120, "#7a4a1c")
    s = Svg(W, H, title, 10)
    s.paint(c)
    s.text(140, 70, title, 56, "bold")
    x = 160 + s.width(title, 56, "bold")
    s.add(f'<path d="M{x:.0f} 54H970" stroke="{GOLD}" stroke-width="3"/><path d="M984 46l8 8-8 8-8-8z" fill="{color}"/>')
    s.save(f"assets/{name}.svg")


# ---------------------------------------------------------------- skills
def skills():
    W, H = 1200, 470
    cols = [("Core AI", NAVY, ["Machine Learning", "Deep Learning", "NLP", "Computer Vision", "LoRA / PEFT fine-tuning"]),
            ("Libraries", CRIMSON, ["PyTorch", "scikit-learn", "Hugging Face", "NumPy", "Pandas", "CuPy"]),
            ("Languages & Tools", OCHRE, ["Python", "C++", "SQL", "Git", "Linux", "Jupyter"]),
            ("Now Learning", TEAL, ["Backend Engineering", "Agentic Engineering"])]
    c = Canvas(W, H, 5)
    for i, (_, color, _items) in enumerate(cols):
        x = 30 + i * 290
        c.poly([(x, 30), (x + 270, 28), (x + 272, 112), (x + 2, 116)], color, rough=3)
    c.disc(1035, 345, 74, RED, alpha=.9, rough=3)
    for r in (86, 97):
        c.ring(1035, 345, r, "#7a4a1c", 1.2, .4)
    c.lotus(1035, 392, 82, "#d9a63f", CRIMSON)
    c.cloud(955, 425, 40, 1, 1.0)
    c.cloud(1130, 430, 46, -1, 2.6)
    c.specks(350, "#7a4a1c")
    s = Svg(W, H, "Skills. " + " ".join(f"{t}: {', '.join(v)}." for t, _, v in cols))
    s.paint(c)
    for i, (title, color, items) in enumerate(cols):
        x = 30 + i * 290
        s.text(x + 135, 84, title, min(36, 36 * 230 / s.width(title, 36, "bold")), "bold", PAPER, "middle")
        s.add(f'<rect x="{x + 8}" y="38" width="254" height="68" fill="none" stroke="{LIGHTGOLD}" stroke-width="1.5"/>')
        for j, item in enumerate(items):
            y = 170 + j * 52
            s.add(f'<path d="M{x + 14} {y - 15}l7 7-7 7-7-7z" fill="{color}"/>')
            size = min(30, 30 * 232 / s.width(item, 30, "semi"))
            s.text(x + 30, y, item, size)
            if j < len(items) - 1:
                s.add(f'<path d="M{x + 30} {y + 18}H{x + 256}" stroke="{GOLD}" stroke-width="1" opacity=".6"/>')
    s.save("assets/skills.svg")


os.makedirs("assets", exist_ok=True)
hero()
skills()
header("h-about", "About", NAVY, 21)
header("h-skills", "Skills", CRIMSON, 22)
header("h-research", "Research & Experience", TEAL, 23)
header("h-projects", "Projects", OCHRE, 24)
header("h-connect", "Connect", CRIMSON, 25)
