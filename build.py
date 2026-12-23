"""Regenerates the artwork in assets/. Edit the text below, then: python build.py
Painted layers are generated here; lettering becomes vector outlines so it looks the same everywhere.
The elephant painting is art/elephant.jpg."""
import base64, html, io, math, os, random
import cv2
import numpy as np
import layers
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen

FDIR = os.path.expandvars("%LOCALAPPDATA%/Microsoft/Windows/Fonts/")
FONTS = {k: TTFont(FDIR + f"CormorantGaramond-{v}.ttf") for k, v in
         {"bold": "Bold", "semi": "SemiBold", "italic": "MediumItalic"}.items()}

INK, PAPER, NAVY, CRIMSON = "#24190f", "#f1e3c4", "#122d4f", "#96251f"
RED, GOLD, LIGHTGOLD, TEAL, OCHRE = "#c4471f", "#c2922f", "#e8c46a", "#1f5f66", "#a86a18"


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ---------------------------------------------------------------- painting tools
class Canvas:
    """Raster painting surface, drawn at SS x the layout size."""
    SS = 2

    def __init__(self, w, h, seed=1, blank=False):
        self.w, self.h = w * self.SS, h * self.SS
        self.rnd, self.np = random.Random(seed), np.random.default_rng(seed)
        if blank:
            self.img = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            return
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

    def place(self, bgr, x, y, size, left=140, top=40):
        """Blend a painting into the paper, fading its left and top edges."""
        n = int(size * self.SS)
        art = Image.fromarray(bgr[..., ::-1].copy()).resize((n, n), Image.LANCZOS)
        yy, xx = np.mgrid[0:n, 0:n] / self.SS
        a = np.clip((xx + self.noise(22)[:n, :n] * 40) / left, 0, 1) * np.clip((yy + self.noise(18)[:n, :n] * 16) / top, 0, 1)
        art.putalpha(Image.fromarray((a * a * (3 - 2 * a) * 255).astype(np.uint8)))
        self.img.alpha_composite(art, (int(x * self.SS), int(y * self.SS)))

    def sprite(self):
        """The painted part of a blank layer: (x, y, w, h, uri) in layout units."""
        box = self.img.getbbox()
        x, y, x1, y1 = [v / self.SS for v in box]
        out = self.img.crop(box).resize((max(1, round((x1 - x) * 1.5)), max(1, round((y1 - y) * 1.5))), Image.LANCZOS)
        return x, y, x1 - x, y1 - y, webp(out)

    def data_uri(self, scale=1.5):
        out = self.img.convert("RGB").resize((int(self.w / self.SS * scale), int(self.h / self.SS * scale)), Image.LANCZOS)
        b = io.BytesIO()
        out.save(b, "JPEG", quality=84, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def webp(img):
    b = io.BytesIO()
    img.save(b, "WEBP", quality=88, method=6)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


# ---------------------------------------------------------------- vector layer
class Svg:
    def __init__(self, w, h, label, radius=14):
        self.w, self.h, self.label, self.r = w, h, label, radius
        self.body, self.glyphs, self.css, self.defs = [], {}, [], []
        self.clip = f'<rect width="{w}" height="{h}" rx="{radius}"/>'

    def add(self, s):
        self.body.append(s)

    def paint(self, canvas):
        self.add(f'<image width="{self.w}" height="{self.h}" href="{canvas.data_uri()}"/>')

    def width(self, s, size, font):
        f = FONTS[font]
        cmap, gs = f.getBestCmap(), f.getGlyphSet()
        return sum(gs[cmap[ord(c)]].width for c in s) * size / f["head"].unitsPerEm

    def text(self, x, y, s, size, font="semi", fill=INK, anchor="start", track=0):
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
            adv += gs[name].width + track / k
        adv -= track / k
        x -= adv * k * {"start": 0, "middle": .5, "end": 1}[anchor]
        self.add(f'<g transform="translate({x:.1f} {y}) scale({k:.5f} {-k:.5f})" fill="{fill}">{"".join(uses)}</g>')

    def save(self, path):
        label = html.escape(self.label)
        defs = "".join(f'<path id="{i}" d="{d}"/>' for i, d in self.glyphs.items()) + "".join(self.defs)
        css = "".join(self.css) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
        open(path, "w", encoding="utf-8").write(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{label}">'
            f'<title>{label}</title><style>{css}</style><defs>{defs}<clipPath id="card">{self.clip}</clipPath></defs>'
            f'<g clip-path="url(#card)">{"".join(self.body)}</g></svg>')


# ---------------------------------------------------------------- moving parts
def image(x, y, w, h, uri, extra=""):
    return f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" href="{uri}" {extra}/>'


def moving(s, sprite, cls, origin, delay, at=(0, 0)):
    """Put a sprite on the page inside an animated group. Negative delays start each one mid-swing."""
    x, y, w, h, uri = sprite
    s.add(f'<g class="{cls}" style="transform-origin:{origin[0]}px {origin[1]}px;animation-delay:-{delay}s">{image(x + at[0], y + at[1], w, h, uri)}</g>')


SWAY = (".sway{animation:sway 3.4s ease-in-out infinite alternate}@keyframes sway{from{transform:rotate(-4.5deg)}to{transform:rotate(4.5deg) scale(1.04)}}"
        ".curl{animation:curl 4.6s ease-in-out infinite alternate}@keyframes curl{from{transform:translate(-4px,1px) rotate(-9deg)}to{transform:translate(4px,-1px) rotate(9deg)}}")


def lotus(s, W, H, x, y, size, color, line, delay):
    layer = Canvas(W, H, 1, blank=True)
    layer.lotus(x, y, size, color, line)
    moving(s, layer.sprite(), "sway", (x, y), delay)


def swirl(s, x, y, R, turn, start, seed, delay):
    half = int(R * 3.2)
    layer = Canvas(half * 2, half * 2, seed, blank=True)
    layer.cloud(half, half, R, turn, start)
    moving(s, layer.sprite(), "curl", (x, y), delay, (x - half, y - half))


def painting_parts(s, x, y, size):
    """The clouds and the flag of the elephant painting, laid over the still background."""
    art = layers.load("art/elephant.jpg")
    flag = layers.flag_mask(art)
    clouds = layers.cloud_masks(art, flag)
    k = size / art.shape[1]                      # painting pixels -> page units
    pad = 30                                     # extra cloud past the right edge, so drifting never shows a gap

    def cut(mask, extend=0):
        rgb_art, m = art[..., ::-1].copy(), mask.copy()
        if extend:
            rgb_art = cv2.copyMakeBorder(rgb_art, 0, 0, 0, extend, cv2.BORDER_REFLECT)
            m = cv2.copyMakeBorder(m, 0, 0, 0, extend, cv2.BORDER_REFLECT)
        bx, by, bw, bh = cv2.boundingRect(m)
        alpha = cv2.GaussianBlur(m, (3, 3), 0)[by:by + bh, bx:bx + bw].astype(float)
        fade = np.clip((np.arange(by, by + bh) * k) / 40, 0, 1)      # same soft top edge as the background
        alpha *= (fade * fade * (3 - 2 * fade))[:, None]
        pix = rgb_art[by:by + bh, bx:bx + bw]
        out = Image.fromarray(np.dstack([pix, alpha.astype(np.uint8)]), "RGBA")
        out = out.resize((round(bw * k * 1.5), round(bh * k * 1.5)), Image.LANCZOS)
        return x + bx * k, y + by * k, bw * k, bh * k, webp(out)

    for i, mask in enumerate(clouds):
        moving(s, cut(mask, extend=pad), f"cloud{i % 2}", (0, 0), (0, 2.6, 5)[i % 3])
    s.css.append(".cloud0{animation:c0 6s ease-in-out infinite alternate}@keyframes c0{from{transform:translate(-11px,0)}to{transform:translate(9px,1.5px)}}"
                 ".cloud1{animation:c1 4.5s ease-in-out infinite alternate}@keyframes c1{from{transform:translate(8px,1px)}to{transform:translate(-10px,-1.5px)}}")
    wave_flag(s, cut(flag))


def wave_flag(s, cloth, strips=52, frames=24, period=3.4):
    """Cloth in the wind: thin strips that stay joined edge to edge, bent by a wave running away from the pole.
    Each strip also darkens or brightens with its slope, which reads as folds catching the light."""
    x0, y0, w, h, uri = cloth
    s.defs.append(image(x0, y0, w, h, uri, 'id="cloth"'))

    def lift(x, t):
        # one ripple shape that only travels away from the pole: both parts move at the same speed.
        # It grows over the first two thirds, then keeps its size, so crests roll off the end instead of the tip flapping.
        u = min(1, (x - x0) / w / .65)
        phase = math.tau * ((x - x0) / 165 - t)
        return 7.5 * u * u * (3 - 2 * u) * (math.sin(phase) + .16 * math.sin(2 * phase + 1.3))

    step = w / strips
    for i in range(strips):
        a, b = x0 + i * step, x0 + (i + 1) * step
        keys = []
        for f in range(frames + 1):
            t = f / frames
            d0, d1 = lift(a, t), lift(b, t)
            slope = (d1 - d0) / step
            light = 1 - min(.28, max(-.16, slope * .55))
            keys.append(f"{100 * t:.2f}%{{transform:translate(0px,{d0:.3f}px) skewY({math.degrees(math.atan(slope)):.3f}deg);filter:brightness({light:.3f})}}")
        s.css.append(f"@keyframes m{i}{{{''.join(keys)}}}.m{i}{{transform-origin:{a:.2f}px 0px;animation:m{i} {period}s linear infinite}}")
        s.defs.append(f'<clipPath id="w{i}"><rect x="{a - .6:.2f}" y="{y0 - 30:.0f}" width="{step + 1.2:.2f}" height="{h + 60:.0f}"/></clipPath>')
        s.add(f'<g class="m{i}"><use href="#cloth" clip-path="url(#w{i})"/></g>')


# ---------------------------------------------------------------- hero
def hero():
    W, H = 1200, 672
    c = Canvas(W, H, 11)
    art = layers.load("art/elephant.jpg")
    flag = layers.flag_mask(art)
    c.place(layers.background(art, flag, layers.cloud_masks(art, flag)), 1200 - 624, 0, 624)
    c.border(590, 34)
    c.poly([(0, 624), (W, 624), (W, H), (0, H)], CRIMSON)
    c.specks(350, "#7a4a1c")

    lines = [("AI / ML Engineer and Researcher", "bold", NAVY, 40),
             ("Deep Learning \u00b7 NLP \u00b7 Computer Vision", "bold", CRIMSON, 34),
             ("B.Tech CSE (AI & ML), IIIT Nagpur", "italic", INK, 38)]
    s = Svg(W, H, "Shivaprasad B. Gowda (CodingYodha). " + ". ".join(l[0] for l in lines) +
                  ". Now learning backend and agentic engineering. Disco, vinco, regno.")
    s.paint(c)
    painting_parts(s, 1200 - 624, 0, 624)

    # name plate
    s.add(f'<rect x="62" y="52" width="330" height="92" fill="{NAVY}"/><rect x="69" y="59" width="316" height="78" fill="none" stroke="{GOLD}" stroke-width="2"/>')
    s.text(227, 111, "CodingYodha", 48, "bold", LIGHTGOLD, "middle")

    s.text(58, 254, "Shivaprasad", 112, "bold")
    s.text(60, 352, "B. Gowda", 112, "bold", CRIMSON)
    s.add(f'<path d="M64 390H286M326 390H548" stroke="{GOLD}" stroke-width="3"/><path d="M306 378l12 12-12 12-12-12z" fill="{CRIMSON}"/>')
    for i, (text, font, color, size) in enumerate(lines):
        s.add(f'<g class="line l{i}" style="animation-delay:{i * 4}s">')
        s.text(62, 464, text, size, font, color)
        s.add("</g>")
    label = "Now learning: Backend + Agentic Engineering"
    w = s.width(label, 27, "bold") + 58
    s.add(f'<rect x="62" y="514" width="{w:.0f}" height="44" fill="{INK}"/><circle cx="82" cy="536" r="6" fill="{LIGHTGOLD}" class="pulse"/>')
    s.text(100, 545, label, 27, "bold", PAPER)

    for x, word, anchor in ((56, "DISCO", "start"), (600, "VINCO", "middle"), (1144, "REGNO", "end")):
        s.text(x, 660, word, 34, "bold", LIGHTGOLD, anchor, track=9)

    s.css.append(".line{opacity:0;animation:cycle 12s ease-in-out infinite}"
                 "@keyframes cycle{0%{opacity:0;transform:translateY(8px)}6%,28%{opacity:1;transform:none}34%,100%{opacity:0;transform:translateY(-8px)}}"
                 ".pulse{animation:pu 1.6s infinite}@keyframes pu{50%{opacity:.25}}"
                 "@media (prefers-reduced-motion:reduce){.l0{opacity:1}}")
    s.save("assets/hero.svg")


# ---------------------------------------------------------------- statement
def statement():
    W, H = 1200, 176
    c = Canvas(W, H, 8)
    c.poly([(0, 0), (W, 0), (W, H), (0, H)], NAVY, mottle=12)
    c.specks(160, "#c2922f")
    lines = ["In this Era where everybody can code, I offer my unique perspective",
             "and creativity, wielding the power of AI."]
    s = Svg(W, H, " ".join(lines))
    s.paint(c)
    s.add(f'<rect x="14" y="14" width="{W - 28}" height="{H - 28}" fill="none" stroke="{GOLD}" stroke-width="2.5"/>')
    for x in (14, W - 14):
        s.add(f'<path d="M{x} 74l14 14-14 14-14-14z" fill="{LIGHTGOLD}"/>')
    for i, line in enumerate(lines):
        s.text(600, 78 + i * 54, line, 42, "italic", PAPER if i == 0 else LIGHTGOLD, "middle")
    s.save("assets/statement.svg")


# ---------------------------------------------------------------- section headers
def header(name, title, color, seed):
    W, H = 1200, 104
    c = Canvas(W, H, seed)
    c.poly([(0, 0), (92, 0), (84, H), (0, H)], color, rough=6)
    c.poly([(98, 0), (112, 0), (104, H), (90, H)], GOLD, rough=4)
    c.specks(120, "#7a4a1c")
    s = Svg(W, H, title, 10)
    s.paint(c)
    lotus(s, W, H, 45, 76, 48, "#d9a63f", PAPER, seed % 5 * .7)
    swirl(s, 1110, 40, 46, -1, .6, seed, seed % 4 * 1.1)
    swirl(s, 1185, 80, 36, 1, 2.2, seed + 40, seed % 3 * 1.7 + .9)
    s.css.append(SWAY)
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
    c.specks(350, "#7a4a1c")
    s = Svg(W, H, "Skills. " + " ".join(f"{t}: {', '.join(v)}." for t, _, v in cols))
    s.paint(c)
    lotus(s, W, H, 1035, 392, 82, "#d9a63f", CRIMSON, .4)
    swirl(s, 955, 425, 40, 1, 1.0, 61, 1.2)
    swirl(s, 1130, 430, 46, -1, 2.6, 62, 3.1)
    s.css.append(SWAY)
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


# ---------------------------------------------------------------- mac windows
W = 1200
BAR = 68


def wrap(s, text, size, font, width):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and s.width(trial, size, font) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur]


def para(s, x, y, text, size=30, font="semi", fill=INK, width=1100, lead=None):
    """Draw wrapped text from baseline y; return the baseline after it."""
    for line in wrap(s, text, size, font, width):
        s.text(x, y, line, size, font, fill)
        y += lead or size * 1.3
    return y


def window(name, title, rows, seed):
    """rows: list of (height, draw(svg, top), label). One SVG per row, so each row can carry its own link.
    All rows are cut from one painted sheet, so they join without a seam."""
    heights = [BAR + rows[0][0]] + [r[0] for r in rows[1:]]
    total = sum(heights)
    c = Canvas(W, total, seed)
    sheet = c.img
    top = 0
    for i, ((_, draw, label), h) in enumerate(zip(rows, heights)):
        s = Svg(W, h, label, 0)
        c.img = sheet.crop((0, top * c.SS, W * c.SS, (top + h) * c.SS))
        c.w, c.h = c.img.size
        s.paint(c)
        first, last = i == 0, i == len(rows) - 1
        y0, y1 = (1 if first else -20), (h - 1 if last else h + 20)
        if first:
            s.add(f'<rect width="{W}" height="{BAR}" fill="{NAVY}"/><path d="M0 {BAR}H{W}" stroke="{GOLD}" stroke-width="3"/>')
            for j, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
                s.add(f'<circle cx="{40 + j * 34}" cy="{BAR / 2}" r="11" fill="{color}"/>')
            s.text(W / 2, 45, title, 32, "bold", PAPER, "middle")
        draw(s, BAR if first else 0)
        s.add(f'<rect x="1.5" y="{y0}" width="{W - 3}" height="{y1 - y0}" rx="18" fill="none" stroke="{GOLD}" stroke-width="3"/>')
        # round only the outer corners of the whole window
        s.clip = f'<rect y="{0 if first else -20}" width="{W}" height="{h + (0 if first else 20) + (0 if last else 20)}" rx="19"/>'
        s.save(f"assets/{name}-{i}.svg")
        top += h


def diamond(s, x, y, color=None):
    s.add(f'<path d="M{x} {y - 8}l8 8-8 8-8-8z" fill="{color or CRIMSON}"/>')


def about_window():
    intro = "I'm Shivaprasad B. Gowda, a 3rd-year B.Tech CSE (AI & ML) student at IIIT Nagpur (2028 batch, CGPA 9.20)."
    bullets = ["I build deep learning models from scratch, write research code and build real-time computer vision systems.",
               "I've worked across core AI: Machine Learning, Deep Learning, NLP and Computer Vision.",
               "I'm currently learning backend and agentic engineering.",
               "Outside code, I paint, cook, speak in public and connect with people. I love seeing happy faces eat my food."]

    def draw(s, top):
        y = para(s, 52, top + 60, intro, 33, "bold", NAVY) + 18
        for b in bullets:
            diamond(s, 62, y - 10)
            y = para(s, 90, y, b, 31, width=1060) + 14

    window("about", "about.md", [(496, draw, " ".join([intro] + bullets))], 31)


PAPER_TITLE = "Representations Have Trajectories: Characterizing Temporal Representation Dynamics in Neural Networks"


def research_window():
    summary = ("A large-scale study of how representation geometry changes during training. It identifies three "
               "recurring trajectories and a failure mode called Destructive Representation Collapse.")

    def paper(s, top):
        s.text(52, top + 58, "First-author paper", 34, "bold", CRIMSON)
        y = para(s, 52, top + 108, PAPER_TITLE, 36, "bold", NAVY, lead=42)
        s.text(52, y + 6, "Shivaprasad B. Gowda, Sparsh Mittal \u00b7 arXiv 2026", 29, "italic")
        y = para(s, 52, y + 54, summary, 30)
        s.text(1148, y + 8, "Read the paper on arXiv \u203a", 28, "bold", CRIMSON, "end")

    def experience(s, top):
        s.add(f'<path d="M52 {top + 8}H1148" stroke="{GOLD}" stroke-width="2"/>')
        s.text(52, top + 58, "Experience", 34, "bold", CRIMSON)
        s.text(52, top + 108, "Where", 30, "bold", OCHRE)
        s.text(358, top + 108, "Details", 30, "bold", OCHRE)
        s.add(f'<path d="M52 {top + 124}H1148" stroke="{GOLD}" stroke-width="1" opacity=".7"/>')
        rows = [
            ("IIT Roorkee", "Feb 2026 \u2013 Jun 2026",
             "Research Intern (Deep Learning)",
             "Studied representation trajectories & rank collapse across 4,084 runs."),
            ("FOSSEE, IIT Bombay", "Oct 2025 \u2013 Feb 2026",
             "AI/ML Intern (Chemical Engineering)",
             "Built PLS + kernel-SVR hybrids for 12 crude-oil properties (R\u00b2 up to 0.99)."),
            ("ElevateTrust.AI", "Mar 2025 \u2013 Jun 2025",
             "ML & Computer Vision Intern",
             "Built CamEdge, real-time YOLOv8 + ByteTrack counting on RTSP streams."),
        ]
        for i, (org, dates, role, desc) in enumerate(rows):
            y = top + 164 + i * 94
            s.text(52, y, org, 29, "bold", NAVY)
            s.text(52, y + 30, dates, 22, "italic", OCHRE)
            s.text(358, y, role, 27, "bold", INK)
            s.text(358, y + 34, desc, 26, "semi", INK)
            s.add(f'<path d="M52 {y + 56}H1148" stroke="{GOLD}" stroke-width="1" opacity=".7"/>')

    window("research", "research.md",
           [(390, paper, f"First-author paper: {PAPER_TITLE}. {summary}"),
            (428, experience,
             "Experience: IIT Roorkee (Feb 2026 - Jun 2026), Research Intern (Deep Learning) - Studied representation trajectories & rank collapse across 4,084 runs. "
             "FOSSEE, IIT Bombay (Oct 2025 - Feb 2026), AI/ML Intern (Chemical Engineering) - Built PLS + kernel-SVR hybrids for 12 crude-oil properties (R² up to 0.99). "
             "ElevateTrust.AI (Mar 2025 - Jun 2025), ML & Computer Vision Intern - Built CamEdge, real-time YOLOv8 + ByteTrack counting on RTSP streams.")], 32)


PROJECTS = [("implementations", "ViT, MAE and VideoMAE built from scratch in PyTorch"),
            ("4_gaps", "Experiment code for my paper on destructive rank collapse"),
            ("CamEdge", "Real-time detection, tracking and counting with YOLOv8 + ByteTrack"),
            ("MedScribe-Testing-Suite", "LoRA fine-tuning of Gemma-3-1B to turn prescription talk into structured JSON"),
            ("ResGAN", "Residual GAN that generates synthetic multi-channel EEG signals"),
            ("MNIST_scratch", "Neural network with no deep learning framework, 98.17% test accuracy")]


def projects_window():
    def head(s, top):
        s.text(52, top + 48, "Project", 30, "bold", OCHRE)
        s.text(450, top + 48, "What it does", 30, "bold", OCHRE)
        s.add(f'<path d="M36 {top + 67}H1164" stroke="{GOLD}" stroke-width="2.5"/>')

    def row(name, desc):
        def draw(s, top):
            lines = wrap(s, desc, 29, "semi", 690)
            mid = top + 45
            diamond(s, 56, mid)
            s.text(78, mid + 10, name, 32, "bold", NAVY)
            s.add(f'<path d="M78 {mid + 19}h{s.width(name, 32, "bold"):.0f}" stroke="{NAVY}" stroke-width="1.5"/>')
            for i, line in enumerate(lines):
                s.text(450, mid + 9 - (len(lines) - 1) * 18 + i * 36, line, 29)
            s.add(f'<path d="M36 {top + 89}H1164" stroke="{GOLD}" stroke-width="1" opacity=".7"/>')
        return draw

    window("projects", "projects/", [(70, head, "Projects")] + [(90, row(n, d), f"{n}: {d}") for n, d in PROJECTS], 33)


os.makedirs("assets", exist_ok=True)
hero()
statement()
about_window()
research_window()
projects_window()
skills()
header("h-about", "About", NAVY, 21)
header("h-skills", "Skills", CRIMSON, 22)
header("h-research", "Research & Experience", TEAL, 23)
header("h-projects", "Projects", OCHRE, 24)
header("h-connect", "Connect", CRIMSON, 25)
