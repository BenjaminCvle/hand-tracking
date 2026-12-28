"""Hand tracking : effets video pilotes par les mains.

Modes (deux poings fermes ou touche V pour changer, 1 a 5 pour y aller directement) :
  - CADRE   : un cadre tendu entre pouces et index, avec un filtre dedans
  - ECRAN   : pareil, mais toute l'image est reduite dans le cadre
  - TOILES  : plusieurs bandes entre les mains, un filtre different dans chacune
  - DESSIN  : on dessine en l'air avec l'index sur la video assombrie, plusieurs pinceaux, couleur au choix
  - LUMIERE : chaque bout de doigt laisse une trainee lumineuse, plusieurs themes de couleurs

Gestes :
  - pouce + auriculaire qui se touchent -> filtre suivant (CADRE / ECRAN / TOILES), pinceau suivant (DESSIN),
                                           theme suivant (LUMIERE)
  - un seul poing ferme                 -> ancrer un coin du cadre (desactive : mettre ANCHORING a True pour le retrouver)
  - index des deux mains qui se touchent -> le filtre remplit toute l'image / revient dans le cadre (CADRE / ECRAN / TOILES)
  - index leve seul                     -> dessiner (DESSIN)
  - index + majeur leves                -> deplacer le curseur sans dessiner (DESSIN)
  - cornes (index + auriculaire) tenues -> demarrer / arreter l'enregistrement video
  - auriculaire leve seul, tenu         -> effacer les trainees (LUMIERE)
Clavier : V = mode, F = filtre, pinceau ou theme suivant, Maj+F = precedent, T / Maj+T = une bande de plus / de moins (TOILES),
          S = photo (apres 3 s),
          R = enregistrer une video, H = masquer l'interface, B = capturer le fond (invisibilite),
          C = effacer le dessin / les trainees, X = liberer les ancres, P = plein ecran,
          Q ou Echap = quitter
"""

import math
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"
CAPTURES = Path(__file__).parent / "captures"  # photos et videos enregistrees
WINDOW = "Hand tracking"
WINDOW_SCREEN_RATIO = 0.7  # largeur de la fenetre par rapport a l'ecran

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP, PINKY_TIP = 0, 4, 8, 9, 20
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (bout, articulation) de l'index a l'auriculaire
INDEX, MIDDLE, RING, PINKY = 0, 1, 2, 3           # leur place dans Hand.fingers
PALM = (0, 5, 9, 13, 17)  # poignet et base des doigts
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]

# Deux seuils par geste : un pour commencer, un autre pour finir. Entre les deux on garde l'etat d'avant,
# sinon le geste clignote quand la main est pile a la limite.
FINGER_UP, FINGER_DOWN = 1.15, 0.95  # distance poignet-bout / poignet-articulation : doigt leve, doigt plie
PINCH_START, PINCH_END = 0.35, 0.5   # distance pouce-auriculaire / taille de la paume
MIN_PALM = 0.05        # paume plus petite que ca (part de la hauteur d'image) = fausse main, ou quelqu'un au fond
LOST_DELAY = 0.2       # secondes pendant lesquelles on garde une main perdue de vue
SMOOTH_MIN, SMOOTH_SPEED = 1.5, 0.02  # lissage : plus petit = moins de tremblement, plus grand = moins de retard
DARK_LEVEL = 0.35      # luminosite (0 a 1) sous laquelle on eclaircit l'image donnee au detecteur
GESTURE_HOLD = 0.1     # secondes a tenir un geste rapide (pince, index joints) : ignore une image mal lue
FISTS_HOLD = 0.3       # secondes a tenir les deux poings pour changer de mode
JOIN_RATIO = 0.4       # distance entre les deux index / taille de la paume pour les dire joints
POSE_HOLD = 0.7        # secondes a tenir un signe (cornes, auriculaire) avant qu'il agisse
MAX_BANDS = 6          # nombre maxi de bandes du mode TOILES
COOLDOWN = 0.6         # secondes mini entre deux declenchements du meme geste
ANCHORING = False      # ancrer les coins du cadre avec un poing ferme ; False = le cadre suit toujours les deux mains
ANCHOR_HOLD = 0.25     # secondes de poing ferme avant d'ancrer un coin (laisse le temps de fermer le second)
GRAB_RADIUS = 0.12     # distance max (en largeur d'image) pour attraper un coin deja ancre
BACKGROUND_DELAY = 3   # secondes pour sortir du champ avant la capture du fond
CLEAR_DWELL = 1.0      # secondes a rester sur EFFACER pour vider le dessin
PHOTO_DELAY = 3        # secondes avant la prise de la photo
RECORD_FPS = 30        # cadence des videos enregistrees
TOAST_TIME = 1.6       # duree d'affichage des messages
TRAIL_DECAY = 0.93     # mode LUMIERE : part de la trainee gardee a chaque image

FONTS = Path(__file__).parent / "fonts"
UI_FONT = FONTS / "Oxanium.ttf"                # police de l'interface
UI_WEIGHT = 300                                # graisse, de 200 (tres fin) a 800 (gras)
MONO_FONT = "JetBrainsMono Nerd Font:medium"   # nom fontconfig : filtre ASCII, et secours si une police manque
TRACKING = {"ui": 0.14, "mono": 0.12}  # espace entre les lettres, en proportion de la taille
HALO_OPACITY = 0.6     # opacite du halo sombre qui garde le texte lisible sur la video
WHITE, BLACK, DARK = (255, 255, 255), (0, 0, 0), (40, 40, 40)
TIPS = (4, 8, 12, 16, 20)

STATE = {"background": None}  # image du decor sans personne, pour l'invisibilite


# --- Filtres : chacun prend une image BGR et renvoie une image BGR de meme taille ---

def f_sketch(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(255 - gray, (21, 21), 0)
    return cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)


def f_pixelate(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def f_glitch(img):
    out = img.copy()
    shift = 12
    out[:, :, 2] = np.roll(img[:, :, 2], shift, axis=1)
    out[:, :, 0] = np.roll(img[:, :, 0], -shift, axis=1)
    rng = np.random.default_rng(int(time.monotonic() * 8))
    h = img.shape[0]
    for _ in range(6):  # quelques bandes horizontales decalees
        y = int(rng.integers(0, max(1, h - 24)))
        band = int(rng.integers(4, 24))
        out[y:y + band] = np.roll(out[y:y + band], int(rng.integers(-40, 40)), axis=1)
    return out


def f_invert(img):
    return 255 - img


def f_dual_tone(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255.0
    dark, light = np.array([120, 20, 60], np.float32), np.array([60, 220, 255], np.float32)
    return (dark * (1 - gray) + light * gray).astype(np.uint8)


def f_crt(img):
    """Vieil ecran : fond bleu bruite, lignes cyan la ou l'image est claire."""
    h, w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    noise = np.random.default_rng().integers(0, 70, (h, w), dtype=np.uint8)
    out = np.dstack([70 + noise, noise // 3, noise // 2])
    lines = ((np.arange(h) // 3) % 2 == 0)[:, None] & (gray > max(60, int(gray.mean())))
    out[lines] = (200, 235, 70)
    return out


def f_invisible(img):
    """Montre le decor capture a la place de la personne, avec juste ses contours."""
    bg = STATE["background"]
    if bg is None or bg.shape != img.shape:
        out = img // 4
    else:
        out = bg.copy()
    edges = cv2.Canny(cv2.GaussianBlur(img, (7, 7), 0), 40, 110)
    out[cv2.dilate(edges, None) > 0] = (235, 235, 235)
    return out


# --- Filtres styles ---

@lru_cache(maxsize=4)
def vignette(h, w):
    """Assombrissement des bords (1 au centre, ~0.25 dans les coins)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) / math.sqrt(2)
    return (1 - 0.75 * np.clip(d, 0, 1) ** 2)[..., None].astype(np.float32)


def grain(h, w, amount):
    """Bruit (h, w, 1) entre 0 et amount, a ajouter puis recentrer."""
    small = np.random.default_rng().integers(0, amount, (h // 2 + 1, w // 2 + 1), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)[..., None]


CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
NOIR_CURVE = (255 / (1 + np.exp(-(np.arange(256) - 120) / 28))).astype(np.uint8)  # courbe en S


def f_noir(img):
    """Film noir : noir et blanc tres contraste, grain et vignette."""
    h, w = img.shape[:2]
    gray = cv2.LUT(CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), NOIR_CURVE)
    gray = cv2.subtract(cv2.add(gray, grain(h, w, 30)[..., 0]), 15)
    out = (gray[..., None] * vignette(h, w)).astype(np.uint8)
    return np.repeat(out, 3, axis=2)


ASCII_CHARS = " .:-=+*#%@"


@lru_cache(maxsize=4)
def ascii_atlas(size):
    f = font(size, "mono")
    cw, ch = math.ceil(f.getlength("M")), sum(f.getmetrics())
    atlas = np.zeros((len(ASCII_CHARS), ch, cw), np.uint8)
    for i, c in enumerate(ASCII_CHARS):
        glyph = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(glyph).text((0, 0), c, 255, font=f)
        atlas[i] = np.asarray(glyph)
    return atlas


def f_ascii(img):
    """L'image redessinee avec des caracteres, du plus sombre au plus clair."""
    h, w = img.shape[:2]
    atlas = ascii_atlas(max(8, h // 60))
    ch, cw = atlas.shape[1:]
    rows, cols = h // ch + 1, w // cw + 1
    gray = cv2.resize(CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), (cols, rows), interpolation=cv2.INTER_AREA)
    glyphs = atlas[gray.astype(np.uint16) * len(ASCII_CHARS) // 256]  # (rows, cols, ch, cw)
    out = glyphs.transpose(0, 2, 1, 3).reshape(rows * ch, cols * cw)[:h, :w]
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


@lru_cache(maxsize=4)
def halftone_pattern(h, w, cell):
    """Distance au centre de chaque cellule de la trame (0 au centre, ~1 dans les coins)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.hypot(xx % cell - cell / 2 + 0.5, yy % cell - cell / 2 + 0.5) / (cell * 0.72)


def f_halftone(img):
    """Trame d'imprimerie : points blancs plus ou moins gros sur fond noir."""
    h, w = img.shape[:2]
    cell = max(6, h // 90)
    gray = CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    small = cv2.resize(gray, (w // cell + 1, h // cell + 1), interpolation=cv2.INTER_AREA)
    level = np.repeat(np.repeat(small, cell, axis=0), cell, axis=1)[:h, :w].astype(np.float32) / 255
    dots = np.clip((level - halftone_pattern(h, w, cell)) * cell * 0.7 + 0.5, 0, 1)  # bords adoucis
    return np.repeat((12 + dots * 235).astype(np.uint8)[..., None], 3, axis=2)


def f_vhs(img):
    """Vieille cassette : couleurs qui bavent, lignes, bruit et bande de defilement."""
    h, w = img.shape[:2]
    out = img.copy()
    out[:, :, 2] = np.roll(img[:, :, 2], 6, axis=1)
    out[:, :, 0] = np.roll(img[:, :, 0], -6, axis=1)
    out = cv2.GaussianBlur(out, (9, 1), 0)
    out[::3] = out[::3] // 4 * 3
    out = cv2.subtract(cv2.add(out, np.repeat(grain(h, w, 40), 3, axis=2)), (20, 20, 20, 0))
    y, band = int(time.monotonic() * 140) % h, max(8, h // 28)
    out[y:y + band] = cv2.add(np.roll(out[y:y + band], 24, axis=1), (35, 35, 35, 0))
    return out


def f_hologram(img):
    """Projection bleutee : lignes, contours brillants, bandes qui sautent."""
    h, w = img.shape[:2]
    gray = CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    gray = cv2.add(gray, cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 130))
    flicker = 0.85 + 0.15 * math.sin(time.monotonic() * 23)
    out = (gray[..., None] * (np.float32([1.0, 0.82, 0.22]) * flicker)).astype(np.uint8)
    out[::4] = out[::4] // 3
    rng = np.random.default_rng(int(time.monotonic() * 10))
    for _ in range(3):
        y, band = int(rng.integers(0, max(1, h - 30))), int(rng.integers(6, 30))
        out[y:y + band] = np.roll(out[y:y + band], int(rng.integers(-30, 30)), axis=1)
    return out


def f_night(img):
    """Vision nocturne : vert, bruit et vignette."""
    h, w = img.shape[:2]
    gray = cv2.add(CLAHE.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), grain(h, w, 45)[..., 0])
    out = (gray[..., None] * (np.float32([0.25, 1.0, 0.3]) * vignette(h, w))).astype(np.uint8)
    out[::3] = out[::3] // 4 * 3
    return out


@lru_cache(maxsize=4)
def matrix_columns(w, cell):
    """Decalage et vitesse de chute de chaque colonne de caracteres, etales sur les pixels."""
    rng = np.random.default_rng(7)
    cols = np.arange(w) // cell
    return rng.random(w, dtype=np.float32)[cols], (0.2 + 0.5 * rng.random(w, dtype=np.float32))[cols]


def f_matrix(img):
    """Caracteres verts qui tombent en pluie."""
    h, w = img.shape[:2]
    glyphs = f_ascii(img)[..., 0]
    phase, speed = matrix_columns(w, ascii_atlas(max(8, h // 60)).shape[2])
    fall = (np.arange(h, dtype=np.float32)[:, None] / h - time.monotonic() * speed - phase) % 1.0
    level = np.minimum(glyphs * 1.6, 255) * (0.45 + 0.55 * fall ** 2)
    head = level * (0.3 + 0.7 * (fall > 0.96))  # la tete de chaque goutte est blanche
    return np.dstack([head, level, head]).astype(np.uint8)


def gris_passif(img):
    """Fond toujours actif, comme la webcam de hand-3d : gris, un peu contraste, a 45 % de luminosite."""
    gray = cv2.convertScaleAbs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), alpha=1.15, beta=-19)
    return cv2.cvtColor((gray * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)


FILTERS = [
    ("NOIR", f_noir), ("ASCII", f_ascii), ("TRAME", f_halftone),
    ("VHS", f_vhs), ("HOLOGRAMME", f_hologram), ("NUIT", f_night), ("MATRIX", f_matrix),
    ("CROQUIS", f_sketch), ("PIXELS", f_pixelate), ("GLITCH", f_glitch),
    ("INVERSE", f_invert), ("BICOLORE", f_dual_tone),
    ("CRT", f_crt), ("INVISIBLE", f_invisible),
]
MODES = ["CADRE", "ECRAN", "TOILES", "DESSIN", "LUMIERE"]

# Themes du mode LUMIERE : (nom, couleurs BGR du pouce a l'auriculaire, force du halo, luminosite du fond, fond en gris)
# couleurs None = teintes qui tournent avec le temps
TRAIL_THEMES = [
    ("MULTICOLORE", [(255, 255, 255), (255, 230, 90), (255, 110, 230), (90, 230, 255), (255, 150, 90)], 1.6, 0.45, False),
    ("NEON", [(255, 255, 0), (255, 0, 255), (60, 255, 60), (0, 240, 255), (170, 60, 255)], 2.6, 0.22, False),
    ("MONOCHROME", [(255, 255, 255)] * 5, 1.4, 0.4, True),
    ("FEU", [(150, 240, 255), (0, 220, 255), (0, 160, 255), (0, 100, 255), (30, 40, 255)], 2.0, 0.3, False),
    ("GLACE", [(255, 255, 255), (255, 240, 170), (255, 210, 100), (255, 160, 50), (255, 100, 30)], 1.8, 0.35, False),
    ("JUNGLE", [(200, 255, 220), (120, 255, 170), (60, 255, 90), (0, 220, 60), (0, 170, 110)], 1.8, 0.3, False),
    ("ARC-EN-CIEL", None, 2.0, 0.3, False),
]

# Palette du mode DESSIN : (nom, couleur BGR) ; None = gomme
PALETTE = [
    ("BLANC", (255, 255, 255)), ("ROUGE", (60, 60, 255)), ("ORANGE", (0, 150, 255)),
    ("JAUNE", (0, 235, 255)), ("VERT", (90, 220, 60)), ("BLEU", (255, 150, 40)),
    ("VIOLET", (230, 80, 200)), ("GOMME", None),
]
CLEAR_LABEL = "EFFACER"
BRUSHES = ["NEON", "TRAIT", "PLUME", "ETOILES", "MIROIR"]  # pinceaux du mode DESSIN
BOARD_DIM = 0.55       # mode DESSIN : luminosite de la video derriere le dessin


# --- Gestes ---

def dist(a, b):
    return math.dist(a, b)  # marche en 2D comme en 3D


def palm_center(pts):
    return np.mean([pts[i] for i in PALM], axis=0).astype(np.float32)


def index_gap(hands):
    """Distance entre les index des deux mains, en tailles de paume."""
    a, b = hands
    palm = (dist(a[WRIST], a[MIDDLE_MCP]) + dist(b[WRIST], b[MIDDLE_MCP])) / 2
    return dist(a[INDEX_TIP], b[INDEX_TIP]) / max(1.0, palm)


class Smoother:
    """Filtre « 1 euro » : lisse beaucoup une main lente (tremblement), tres peu une main rapide (retard)."""

    def __init__(self):
        self.pos = None

    @staticmethod
    def weight(freq, dt):
        return 1 / (1 + 1 / (2 * math.pi * freq * dt))

    def update(self, pts, now):
        if self.pos is None:
            self.pos, self.speed, self.time = pts, np.zeros_like(pts), now
            return pts
        dt = max(now - self.time, 1e-3)
        self.time = now
        self.speed += ((pts - self.pos) / dt - self.speed) * self.weight(1.0, dt)
        fast = np.linalg.norm(self.speed, axis=1, keepdims=True)  # vitesse de chaque point, en pixels par seconde
        self.pos = self.pos + (pts - self.pos) * self.weight(SMOOTH_MIN + SMOOTH_SPEED * fast, dt)
        return self.pos


class Hand:
    """Une main suivie d'une image a l'autre. hand[8] donne le point 8 (bout de l'index) en pixels."""

    def __init__(self):
        self.smoother = Smoother()
        self.pts = None             # les 21 points lisses, en pixels
        self.fingers = [False] * 4  # index, majeur, annulaire, auriculaire : True = leve
        self.pinch = False          # pouce et auriculaire se touchent

    def __getitem__(self, i):
        return self.pts[i]

    def update(self, pts, world, now):
        """pts : les 21 points en pixels ; world : les memes en 3D (metres)."""
        palm = dist(pts[WRIST], pts[MIDDLE_MCP])
        if self.pts and dist(palm_center(self), palm_center(pts)) > 2 * palm:
            self.smoother = Smoother()  # la main a saute d'un coup : on ne lisse pas le trajet
        self.seen = now
        self.pts = [(int(x), int(y)) for x, y in self.smoother.update(pts, now).round()]
        # Doigts leves : en 3D, pour que ca marche meme si la main est penchee vers la camera
        for i, (tip, joint) in enumerate(FINGERS):
            ratio = dist(world[tip], world[WRIST]) / dist(world[joint], world[WRIST])
            self.fingers[i] = ratio > (FINGER_DOWN if self.fingers[i] else FINGER_UP)
        # Pince : dans l'image, car la profondeur est trop imprecise pour dire si deux doigts se touchent
        gap = dist(pts[THUMB_TIP], pts[PINKY_TIP]) / palm
        self.pinch = gap < (PINCH_END if self.pinch else PINCH_START)

    @property
    def fist(self):
        return not any(self.fingers)


def brighten(img):
    """Eclaircit une image sombre pour aider le detecteur (l'image affichee, elle, ne change pas)."""
    level = img[::8, ::8].mean() / 255
    if level >= DARK_LEVEL:
        return img
    gamma = max(0.4, math.log(0.4) / math.log(max(level, 0.01)))
    return cv2.LUT(img, (255 * (np.arange(256) / 255) ** gamma).astype(np.uint8))


class HandTracker:
    """Detecte les mains avec MediaPipe, ecarte les fausses et retrouve chaque main d'une image a l'autre."""

    def __init__(self):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.hands = []
        self.last_ms = -1
        self.bright = False  # donner une image eclaircie au detecteur

    def detect(self, frame, now):
        """Renvoie les mains suivies (2 au maximum) pour cette image."""
        rgb = cv2.cvtColor(brighten(frame) if self.bright else frame, cv2.COLOR_BGR2RGB)
        self.last_ms = max(self.last_ms + 1, int(now * 1000))  # MediaPipe exige un temps qui augmente toujours
        result = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.last_ms)
        if not result.hand_landmarks:  # rien vu : on essaie l'autre reglage a l'image suivante
            self.bright = not self.bright
        h, w = frame.shape[:2]
        found = []
        for points, world in zip(result.hand_landmarks, result.hand_world_landmarks):
            found.append((np.float32([(p.x * w, p.y * h) for p in points]), [(p.x, p.y, p.z) for p in world]))
        return self.follow(self.real_hands(found, h), now)

    @staticmethod
    def real_hands(found, h):
        """Enleve les mains minuscules et les doublons (deux detections sur la meme main)."""
        kept = []
        for pts, world in found:
            palm = dist(pts[WRIST], pts[MIDDLE_MCP])
            double = any(dist(palm_center(pts), palm_center(other)) < palm / 2 for other, _ in kept)
            if palm > MIN_PALM * h and not double:
                kept.append((pts, world))
        return kept

    def follow(self, found, now):
        """Associe chaque main vue a la main suivie la plus proche."""
        pairs = sorted((dist(palm_center(hand), palm_center(pts)), i, j)
                       for i, hand in enumerate(self.hands) for j, (pts, _) in enumerate(found))
        match = {}  # numero de la main vue -> main suivie
        for _, i, j in pairs:
            if j not in match and self.hands[i] not in match.values():
                match[j] = self.hands[i]
        for j, (pts, world) in enumerate(found):
            if j not in match:
                match[j] = Hand()
                self.hands.append(match[j])
            match[j].update(pts, world, now)
        # une main perdue un court instant reste ou elle etait : le cadre et les traits ne sautent pas
        self.hands = [hand for hand in self.hands if now - hand.seen < LOST_DELAY]
        return self.hands

    def close(self):
        self.detector.close()


HORNS = (True, False, False, True)        # index + auriculaire
PINKY_ONLY = (False, False, False, True)


class Hold:
    """Declenche une seule fois quand un geste est tenu `delay` secondes ; il faut le relacher pour recommencer."""

    def __init__(self, delay):
        self.delay = delay
        self.since = None
        self.fired = False
        self.last = 0.0  # heure du dernier declenchement

    def update(self, on):
        now = time.monotonic()
        if not on:
            self.since, self.fired = None, False
            return False
        if self.since is None:
            self.since = now
        if self.fired or now - self.since < self.delay or now - self.last < COOLDOWN:
            return False
        self.fired, self.last = True, now
        return True


# --- Rendu : interface minimale en noir et blanc, facon annees 2000 (texte nu et fin, une etoile) ---

@lru_cache(maxsize=None)
def font(size, kind="ui"):
    """Police `kind` : ui (interface) ou mono (filtre ASCII, et secours si la police de l'interface manque)."""
    try:
        if kind == "ui":
            f = ImageFont.truetype(str(UI_FONT), size)
            f.set_variation_by_axes([UI_WEIGHT])
            return f
    except Exception:
        pass
    try:
        path = subprocess.run(["fc-match", "-f", "%{file}", MONO_FONT], capture_output=True, text=True, timeout=2).stdout
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def text_mask(label, size, kind="ui"):
    """Masque alpha (0..1) de `label`, lettres espacees, recadre sur la hauteur des capitales."""
    f = font(size, kind)
    tracking = round(size * TRACKING[kind])
    widths = [f.getlength(c) for c in label]
    width = math.ceil(sum(widths) + tracking * (len(label) - 1)) + 1
    mask = Image.new("L", (max(1, width), sum(f.getmetrics())), 0)
    draw, x = ImageDraw.Draw(mask), 0.0
    for c, cw in zip(label, widths):
        draw.text((x, 0), c, 255, font=f)
        x += cw + tracking
    top = int(f.getbbox("H")[1])
    bottom = min(mask.height, f.getmetrics()[0] + round(size * 0.12))
    return (np.asarray(mask, np.float32)[top:bottom] / 255)[..., None]


@lru_cache(maxsize=256)
def round_mask(w, h, r):
    """Masque alpha (0..1) d'un rectangle aux coins arrondis."""
    r = min(r, w // 2, h // 2)
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - 1 - r), 255, -1)
    for cx in (r, w - 1 - r):
        for cy in (r, h - 1 - r):
            cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return (mask.astype(np.float32) / 255)[..., None]


@lru_cache(maxsize=512)
def text_halo(label, size, kind="ui"):
    """Masque du halo sombre autour de `label`, et sa marge autour du texte."""
    r = max(2, round(size * 0.3))
    mask = cv2.copyMakeBorder(text_mask(label, size, kind)[..., 0], r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), r / 2) * 2.5, 0, 1)[..., None], r


def blend(img, x, y, mask, color, opacity=1.0):
    """Pose `color` sur `img` a travers `mask`, coin haut-gauche en (x, y)."""
    h, w = img.shape[:2]
    mh, mw = mask.shape[:2]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + mw), min(h, y + mh)
    if x1 >= x2 or y1 >= y2:
        return
    a = mask[y1 - y:y2 - y, x1 - x:x2 - x] * opacity
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - a) + np.float32(color) * a).astype(np.uint8)


def text_size(label, size, kind="ui"):
    h, w = text_mask(label, max(8, round(size)), kind).shape[:2]
    return w, h


def text(img, label, x, y, size, opacity=1.0, align="left", kind="ui"):
    """Ecrit `label` en blanc sur un halo sombre, le haut des capitales en y. Renvoie le x de gauche."""
    size = max(8, round(size))
    mask = text_mask(label, size, kind)
    w = mask.shape[1]
    x = int(x - w if align == "right" else x - w // 2 if align == "center" else x)
    halo, r = text_halo(label, size, kind)
    blend(img, x - r, int(y) - r, halo, BLACK, HALO_OPACITY * opacity)
    blend(img, x, int(y), mask, WHITE, opacity)
    return x


def star_points(cx, cy, r):
    """Contour d'une etoile a quatre branches."""
    k = r * 0.22
    return np.array([[cx, cy - r], [cx + k, cy - k], [cx + r, cy], [cx + k, cy + k],
                     [cx, cy + r], [cx - k, cy + k], [cx - r, cy], [cx - k, cy - k]]).round().astype(np.int32)


def sparkle(img, cx, cy, r):
    """Etoile blanche a quatre branches."""
    pts = star_points(cx, cy, r)
    cv2.polylines(img, [pts], True, DARK, 3, cv2.LINE_AA)  # lisere sombre pour rester lisible sur fond clair
    cv2.fillPoly(img, [pts], WHITE, cv2.LINE_AA)


def quad_between(hands):
    """4 coins du cadre : pouce et index de chaque main, dans l'ordre horaire depuis le haut-gauche."""
    left, right = sorted(hands, key=lambda p: p[WRIST][0])
    l_top, l_bot = sorted([left[INDEX_TIP], left[THUMB_TIP]], key=lambda p: p[1])
    r_top, r_bot = sorted([right[INDEX_TIP], right[THUMB_TIP]], key=lambda p: p[1])
    if segments_cross(l_top, r_top, l_bot, r_bot):  # mains l'une au-dessus de l'autre
        r_top, r_bot = r_bot, r_top
    return np.array([l_top, r_top, r_bot, l_bot], np.float32)


def segments_cross(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def untangle(quad):
    """Remet les coins dans un ordre ou les cotes ne se croisent pas (cadre ancre deforme)."""
    q = quad.copy()
    if segments_cross(q[0], q[1], q[2], q[3]):
        q[[1, 2]] = q[[2, 1]]
    elif segments_cross(q[1], q[2], q[3], q[0]):
        q[[0, 1]] = q[[1, 0]]
    return q


def split_quad(quad, n):
    """Decoupe le cadre en n bandes empilees de haut en bas."""
    tl, tr, br, bl = quad
    left = [tl + (bl - tl) * i / n for i in range(n + 1)]
    right = [tr + (br - tr) * i / n for i in range(n + 1)]
    return [np.array([left[i], right[i], right[i + 1], left[i + 1]], np.float32) for i in range(n)]


def paint_quad(out, frame, quad, filt, warp=False):
    """Remplit `quad` dans `out` avec `frame` filtree (reduite dans le cadre si warp)."""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [quad.astype(np.int32)], 255)  # un cadre ancre peut etre concave
    inside = filt(frame)
    if warp:
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        inside = cv2.warpPerspective(inside, cv2.getPerspectiveTransform(src, quad), (w, h))
    out[mask > 0] = inside[mask > 0]
    cv2.polylines(out, [quad.astype(np.int32)], True, WHITE, 1, cv2.LINE_AA)


def draw_corners(img, quad, s):
    """Coins de viseur, plus epais que le contour du cadre."""
    for i, corner in enumerate(quad):
        for other in (quad[i - 1], quad[(i + 1) % 4]):
            side = other - corner
            length = float(np.linalg.norm(side))
            if length > 1:
                end = corner + side / length * min(22 * s, length / 3)
                cv2.line(img, tuple(int(v) for v in corner), tuple(int(v) for v in end),
                         WHITE, max(2, round(3 * s)), cv2.LINE_AA)


def draw_hand(img, pts, s):
    for color, thickness in (((40, 40, 40), 3), (WHITE, 2)):  # lisere sombre pour rester lisible sur fond clair
        for a, b in BONES:
            cv2.line(img, pts[a], pts[b], color, thickness, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if i in TIPS:  # bouts des doigts : anneaux
            cv2.circle(img, p, round(6 * s), (40, 40, 40), -1, cv2.LINE_AA)
            cv2.circle(img, p, round(6 * s), WHITE, max(2, round(2 * s)), cv2.LINE_AA)
        else:
            cv2.circle(img, p, max(2, round(2.5 * s)), WHITE, -1, cv2.LINE_AA)


class Frame:
    """Le cadre des modes CADRE / ECRAN / TOILES.

    Sans ancre, il est tendu entre les deux mains. Fermer un seul poing ancre le coin le plus
    proche a cet endroit ; tant que le poing reste ferme, le coin le suit. Les coins non ancres
    suivent les mains ouvertes, ou restent ou ils etaient s'il n'y a plus de main pour eux.
    """

    def __init__(self):
        self.quad = None             # 4 coins, sens horaire depuis le haut-gauche ; None = pas de cadre
        self.anchored = [False] * 4
        self.grab = None             # coin tenu par un poing ferme
        self.fist_since = None       # depuis quand un poing seul est ferme
        self.blocked = False         # apres deux poings (changement de mode) : attendre que les mains se rouvrent

    def release(self):
        self.__init__()

    def update(self, hands, fists, w, h):
        """Met a jour le cadre et renvoie ses 4 coins, ou None s'il n'y a pas de cadre."""
        if not ANCHORING:
            self.quad = quad_between(hands) if len(hands) == 2 else None
            return self.quad
        closed = [palm_center(p) for p, f in zip(hands, fists) if f]
        opened = [p for p, f in zip(hands, fists) if not f]
        if not any(self.anchored):
            self.quad = quad_between(hands) if len(hands) == 2 else None
        else:
            self.follow(opened)

        if len(hands) == 2 and all(fists):
            self.blocked, self.grab, self.fist_since = True, None, None
        elif not closed:
            self.blocked, self.grab, self.fist_since = False, None, None
        elif self.grab is not None:
            if dist(closed[0], self.quad[self.grab]) < w / 4:
                self.quad[self.grab] = self.quad[self.grab] * 0.5 + closed[0] * 0.5  # lissage
            else:  # ce n'est plus la main qui tenait le coin
                self.blocked, self.grab = True, None
        elif not self.blocked:
            if self.fist_since is None:
                self.fist_since = time.monotonic()
            elif time.monotonic() - self.fist_since > ANCHOR_HOLD:
                self.take(closed[0], w, h)
        return None if self.quad is None else untangle(self.quad) if any(self.anchored) else self.quad

    def follow(self, opened):
        """Les coins libres vont sur les doigts des mains ouvertes, chacun au plus proche."""
        free = [i for i in range(4) if not self.anchored[i]]
        points = [p[INDEX_TIP] for p in opened]
        if len(free) > len(points):
            points += [p[THUMB_TIP] for p in opened]
        pairs = sorted((dist(self.quad[i], p), i, j) for i in free for j, p in enumerate(points))
        done_corners, done_points = set(), set()
        for _, i, j in pairs:
            if i not in done_corners and j not in done_points:
                self.quad[i] = points[j]
                done_corners.add(i)
                done_points.add(j)

    def take(self, center, w, h):
        """Ancre sous le poing le coin le plus proche (un coin libre si aucun coin ancre n'est a portee)."""
        self.fist_since = None
        if self.quad is None:  # pas encore de cadre : on part d'un rectangle au milieu de l'image
            self.quad = np.float32([[w * 0.25, h * 0.25], [w * 0.75, h * 0.25], [w * 0.75, h * 0.75], [w * 0.25, h * 0.75]])
        order = sorted(range(4), key=lambda i: dist(self.quad[i], center))
        corner = order[0]
        if dist(self.quad[corner], center) > GRAB_RADIUS * w:
            corner = next((i for i in order if not self.anchored[i]), None)
        if corner is None:  # tout est ancre et le poing est loin des coins
            self.blocked = True
            return
        self.anchored[corner], self.grab = True, corner
        self.quad[corner] = center

    def draw(self, img, s):
        """Pastille sur chaque coin ancre, plus grosse sur celui qui est tenu."""
        for i, corner in enumerate(self.quad):
            if self.anchored[i]:
                c = tuple(int(v) for v in corner)
                r = round((11 if i == self.grab else 7) * s)
                cv2.circle(img, c, r, (40, 40, 40), -1, cv2.LINE_AA)
                cv2.circle(img, c, r, WHITE, max(2, round(2 * s)), cv2.LINE_AA)
                cv2.circle(img, c, max(2, round(2.5 * s)), WHITE, -1, cv2.LINE_AA)


def hue_color(t):
    """Couleur BGR vive du nuancier, t de 0 (haut) a 1 (bas)."""
    hsv = np.uint8([[[int(t * 179), 255, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


@lru_cache(maxsize=4)
def spectrum_image(w, h):
    """Le nuancier : toutes les teintes de haut en bas."""
    hsv = np.full((h, w, 3), 255, np.uint8)
    hsv[..., 0] = np.linspace(0, 179, h).astype(np.uint8)[:, None]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)


class Whiteboard:
    """Mode DESSIN : un calque lumineux sur la video assombrie, trace avec le bout de l'index.

    Pinceaux : NEON (trait a coeur blanc et halo), TRAIT (net), PLUME (s'affine quand on va vite),
    ETOILES (seme des etoiles), MIROIR (trait double par symetrie gauche / droite).
    """

    def __init__(self):
        self.canvas = None   # les traits
        self.glow = None     # ce qui rayonne (NEON, ETOILES), floute a l'affichage
        self.brush = 0       # index dans BRUSHES
        self.choice = 0      # index dans PALETTE ; None = couleur prise sur le nuancier
        self.custom = WHITE  # derniere couleur prise sur le nuancier
        self.custom_at = 0.0  # sa position sur le nuancier (0 en haut, 1 en bas)
        self.prev = None     # dernier point trace
        self.before = None   # celui d'avant, pour raccorder le coeur blanc du NEON
        self.hand = None     # la main qui dessine
        self.tip = None      # position de son index
        self.width = 0.0     # epaisseur courante de la PLUME
        self.travel = 0.0    # chemin parcouru depuis la derniere etoile
        self.rng = np.random.default_rng()
        self.hover_clear = None  # depuis quand le curseur est sur EFFACER

    def clear(self):
        if self.canvas is not None:
            self.canvas[:] = 0
            self.glow[:] = 0

    def boxes(self, w, s):
        """Rectangles (x1, y1, x2, y2) de la palette, le dernier etant EFFACER."""
        n = len(PALETTE) + 1
        y1, y2, bw = int(75 * s), int(125 * s), w // n
        return [(i * bw, y1, (i + 1) * bw, y2) for i in range(n)]

    def spectrum(self, w, h, s):
        """Rectangle (x1, y1, x2, y2) de la zone sensible du nuancier, le long du bord droit."""
        m = round(16 * s)
        return w - m - round(34 * s), round(150 * s), w - m, h - round(130 * s)

    def color(self):
        return self.custom if self.choice is None else PALETTE[self.choice][1]

    def update(self, out, hands, s):
        h, w = out.shape[:2]
        if self.canvas is None or self.canvas.shape != out.shape:
            self.canvas, self.glow = np.zeros_like(out), np.zeros_like(out)
        boxes, bar = self.boxes(w, s), self.spectrum(w, h, s)

        drawing = [p for p in hands if p.fingers[INDEX]]
        hand = self.hand if self.hand in drawing else next(iter(drawing), None)  # on garde la meme main
        if hand is not self.hand:
            self.prev = self.hover_clear = None
        self.hand = hand
        if hand is not None:
            self.tip = hand[INDEX_TIP]
            if self.prev is not None and dist(self.prev, self.tip) > w / 4:  # saut : pas de trait a travers l'image
                self.prev = None
            self.step(hand, self.tip, boxes, bar, s)

        small = cv2.resize(self.glow, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3 * s), (w, h), interpolation=cv2.INTER_LINEAR)
        out[:] = cv2.add(cv2.convertScaleAbs(out, alpha=BOARD_DIM), cv2.convertScaleAbs(halo, alpha=1.8))
        out[:] = cv2.max(out, self.canvas)  # le trait eclaire la video, sans lisere sombre
        self.draw_palette(out, boxes, s)
        self.draw_spectrum(out, bar, s)
        if hand is not None:
            self.draw_cursor(out, self.tip, s)

    def draw_cursor(self, out, tip, s):
        color = self.color()
        if self.prev is None:  # stylo leve
            cv2.circle(out, tip, round(12 * s), WHITE, 1, cv2.LINE_AA)
        elif color is None:  # gomme : cercle de la taille de ce qui est efface
            cv2.circle(out, tip, int(30 * s), WHITE, 1, cv2.LINE_AA)
        else:
            cv2.circle(out, tip, round(3 * s), color, -1, cv2.LINE_AA)
            cv2.circle(out, tip, round(7 * s), WHITE, 1, cv2.LINE_AA)

    def step(self, hand, tip, boxes, bar, s):
        x1, y1, x2, y2 = bar
        if tip[0] >= x1 and y1 <= tip[1] < y2:  # curseur sur le nuancier : on prend la teinte, on ne dessine pas
            self.prev = self.hover_clear = None
            self.choice, self.custom_at = None, (tip[1] - y1) / (y2 - y1)
            self.custom = hue_color(self.custom_at)
            return
        hit = next((i for i, (x1, y1, x2, y2) in enumerate(boxes) if x1 <= tip[0] < x2 and y1 <= tip[1] < y2), None)
        if hit is not None:  # curseur sur la palette : on choisit, on ne dessine pas
            self.prev = None
            if hit < len(PALETTE):
                self.choice, self.hover_clear = hit, None
            elif self.hover_clear is None:
                self.hover_clear = time.monotonic()
            elif time.monotonic() - self.hover_clear > CLEAR_DWELL:
                self.clear()
                self.hover_clear = None
            return
        self.hover_clear = None
        if hand.fingers[MIDDLE] or hand.fingers[PINKY]:  # index + majeur (ou cornes) : stylo leve
            self.prev = None
            return
        color = self.color()
        if color is None:
            for layer in (self.canvas, self.glow):
                cv2.circle(layer, tip, int(30 * s), BLACK, -1)
        else:
            self.stroke(self.prev, tip, color, s)
        self.prev = tip

    def stroke(self, a, b, color, s):
        """Trace de `a` a `b` avec le pinceau courant ; a = None au debut d'un trait."""
        start, a = a is None, a or b
        brush = BRUSHES[self.brush]
        if brush == "NEON":
            cv2.line(self.glow, a, b, color, max(3, round(10 * s)), cv2.LINE_AA)
            cv2.line(self.canvas, a, b, color, max(2, round(5 * s)), cv2.LINE_AA)
            core = [a, b] if start or self.before is None else [self.before, a, b]  # repasse sur le raccord precedent
            cv2.polylines(self.canvas, [np.array(core, np.int32)], False, WHITE, max(1, round(2 * s)), cv2.LINE_AA)
        elif brush == "PLUME":  # fine quand on va vite, pleine quand on ralentit ; chaque trait demarre en pointe
            target = float(np.clip(16 * s - dist(a, b) * 0.6, 2 * s, 16 * s))
            self.width = 2 * s if start else self.width * 0.7 + target * 0.3
            cv2.line(self.canvas, a, b, color, max(1, round(self.width)), cv2.LINE_AA)
        elif brush == "ETOILES":
            self.travel += dist(a, b)
            if start or self.travel >= 24 * s:
                self.travel = 0.0
                r = self.rng.uniform(5, 15) * s
                x, y = b[0] + self.rng.uniform(-8, 8) * s, b[1] + self.rng.uniform(-8, 8) * s
                cv2.fillPoly(self.canvas, [star_points(x, y, r)], color, cv2.LINE_AA)
                cv2.circle(self.glow, (round(x), round(y)), max(2, round(r * 0.6)), color, -1, cv2.LINE_AA)
        else:
            width, last = max(2, round(5 * s)), self.canvas.shape[1] - 1
            cv2.line(self.canvas, a, b, color, width, cv2.LINE_AA)
            if brush == "MIROIR":
                cv2.line(self.canvas, (last - a[0], a[1]), (last - b[0], b[1]), color, width, cv2.LINE_AA)
        self.before = a

    def draw_palette(self, out, boxes, s):
        r = round(9 * s)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            c = ((x1 + x2) // 2, (y1 + y2) // 2)
            if i == len(PALETTE):
                size = 13 * s
                text(out, CLEAR_LABEL, c[0], c[1] - text_size(CLEAR_LABEL, size)[1] // 2, size, 0.8, align="center")
                continue
            color = PALETTE[i][1]
            if color is None:  # gomme : anneau barre
                d = round(r * 0.7)
                cv2.circle(out, c, r, WHITE, 1, cv2.LINE_AA)
                cv2.line(out, (c[0] - d, c[1] + d), (c[0] + d, c[1] - d), WHITE, 1, cv2.LINE_AA)
            else:
                cv2.circle(out, c, r, color, -1, cv2.LINE_AA)
            if i == self.choice:
                cv2.circle(out, c, r + round(6 * s), WHITE, 1, cv2.LINE_AA)
        if self.hover_clear is not None:  # jauge de confirmation sous EFFACER
            x1, y1, x2, y2 = boxes[-1]
            done = min(1.0, (time.monotonic() - self.hover_clear) / CLEAR_DWELL)
            half = int((x2 - x1) * 0.3 * done)
            cx, y = (x1 + x2) // 2, y2 - round(10 * s)
            cv2.line(out, (cx - half, y), (cx + half, y), WHITE, max(1, round(1.5 * s)), cv2.LINE_AA)

    def draw_spectrum(self, out, bar, s):
        """Le nuancier : un filet de teintes, bien plus fin que sa zone sensible."""
        x1, y1, x2, y2 = bar
        if y2 <= y1:
            return
        bw, cx = max(4, round(6 * s)), (x1 + x2) // 2
        a = round_mask(bw, y2 - y1, bw // 2)
        roi = out[y1:y2, cx - bw // 2:cx - bw // 2 + bw]
        roi[:] = (roi * (1 - a) + spectrum_image(bw, y2 - y1) * a).astype(np.uint8)
        if self.choice is None:  # pastille de la teinte choisie
            c = (cx, y1 + int(self.custom_at * (y2 - y1 - 1)))
            cv2.circle(out, c, round(9 * s), self.custom, -1, cv2.LINE_AA)
            cv2.circle(out, c, round(9 * s) + round(6 * s), WHITE, 1, cv2.LINE_AA)


class LightTrails:
    """Mode LUMIERE : chaque bout de doigt laisse une trainee lumineuse qui s'efface."""

    def __init__(self):
        self.canvas = None
        self.theme = 0  # index dans TRAIL_THEMES
        self.prev = {}  # main -> bouts de ses doigts a l'image precedente

    def clear(self):
        if self.canvas is not None:
            self.canvas[:] = 0

    def update(self, out, hands, s):
        h, w = out.shape[:2]
        if self.canvas is None or self.canvas.shape != out.shape:
            self.canvas = np.zeros_like(out)
        # - 1 : sinon l'arrondi bloque les pixels sombres et la trainee ne disparait jamais tout a fait
        self.canvas = cv2.subtract(cv2.convertScaleAbs(self.canvas, alpha=TRAIL_DECAY), (1, 1, 1, 0))
        _, colors, glow_strength, dim, gray = TRAIL_THEMES[self.theme]
        if colors is None:  # une teinte par doigt, qui tourne avec le temps
            colors = [hue_color((time.monotonic() * 0.25 + i / 5) % 1) for i in range(5)]

        tips = {hand: [hand[i] for i in TIPS] for hand in hands}
        for hand, hand_tips in tips.items():
            for tip, prev, color in zip(hand_tips, self.prev.get(hand, hand_tips), colors):
                if dist(tip, prev) < w / 4:  # pas de trait si la main saute d'un coup
                    cv2.line(self.canvas, prev, tip, color, max(2, round(4 * s)), cv2.LINE_AA)
        self.prev = tips

        small = cv2.resize(self.canvas, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3 * s), (w, h), interpolation=cv2.INTER_LINEAR)
        if gray:
            out[:] = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        out[:] = cv2.add(cv2.add(cv2.convertScaleAbs(out, alpha=dim), cv2.convertScaleAbs(glow, alpha=glow_strength)), self.canvas)


class App:
    def __init__(self):
        self.tracker = HandTracker()
        self.filter_idx = 0
        self.mode_idx = 0
        self.bands = 3             # nombre de bandes du mode TOILES
        self.pinch = Hold(GESTURE_HOLD)
        self.fists = Hold(FISTS_HOLD)
        self.horns = Hold(POSE_HOLD)
        self.pinky = Hold(POSE_HOLD)
        self.join = Hold(GESTURE_HOLD)
        self.joined = False        # les index des deux mains se touchent
        self.full = False          # le filtre remplit toute l'image au lieu du cadre
        self.frame = Frame()
        self.board = Whiteboard()
        self.trails = LightTrails()
        self.background_at = None  # heure prevue de la capture du fond
        self.photo_at = None       # heure prevue de la photo
        self.flash_at = 0.0        # heure de la derniere photo, pour l'eclair blanc
        self.recording = False
        self.writer = None         # cv2.VideoWriter de la video en cours
        self.record_start = 0.0
        self.record_frames = 0
        self.show_hud = True
        self.label_tip = None      # bout de l'index ou ecrire le nom du filtre (CADRE / ECRAN)
        self.toast = ("", 0.0)     # (message, heure de fin d'affichage)
        self.fps = 0.0
        self.last_frame = time.monotonic()

    def next_filter(self, step=1):
        """Filtre suivant ; en mode DESSIN le pinceau suivant, en mode LUMIERE le theme de couleurs suivant."""
        if MODES[self.mode_idx] == "LUMIERE":
            self.trails.theme = (self.trails.theme + step) % len(TRAIL_THEMES)
        elif MODES[self.mode_idx] == "DESSIN":
            self.board.brush = (self.board.brush + step) % len(BRUSHES)
        else:
            self.filter_idx = (self.filter_idx + step) % len(FILTERS)

    def change_bands(self, step=1):
        self.bands = min(MAX_BANDS, max(2, self.bands + step))
        self.notify(f"{self.bands} BANDES")

    def band_filters(self):
        """Filtres des bandes du mode TOILES, de haut en bas : le filtre courant et les suivants."""
        return [FILTERS[(self.filter_idx + i) % len(FILTERS)] for i in range(self.bands)]

    def next_mode(self):
        self.set_mode((self.mode_idx + 1) % len(MODES))

    def set_mode(self, idx):
        if 0 <= idx < len(MODES):
            self.mode_idx = idx
            self.notify(f"MODE {MODES[idx]}")

    def notify(self, message):
        self.toast = (message, time.monotonic() + TOAST_TIME)

    def capture_background(self):
        self.background_at = time.monotonic() + BACKGROUND_DELAY

    def capture_photo(self):
        self.photo_at = time.monotonic() + PHOTO_DELAY

    def clear(self):
        self.board.clear()
        self.trails.clear()

    def release_anchors(self):
        if any(self.frame.anchored):
            self.notify("ANCRES LIBEREES")
        self.frame.release()

    def toggle_hud(self):
        self.show_hud = not self.show_hud

    def toggle_recording(self):
        self.recording = not self.recording
        if not self.recording:
            self.stop_recording()

    def stop_recording(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            self.notify("VIDEO ENREGISTREE")

    def record(self, img):
        """Ajoute `img` a la video, en repetant l'image au besoin pour tenir RECORD_FPS."""
        now = time.monotonic()
        if self.writer is None:
            CAPTURES.mkdir(exist_ok=True)
            path = CAPTURES / time.strftime("video-%Y%m%d-%H%M%S.mp4")
            size = (img.shape[1], img.shape[0])
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS, size)
            self.record_start, self.record_frames = now, 0
        while self.record_frames <= (now - self.record_start) * RECORD_FPS:
            self.writer.write(img)
            self.record_frames += 1

    def save_photo(self, img):
        CAPTURES.mkdir(exist_ok=True)
        cv2.imwrite(str(CAPTURES / time.strftime("photo-%Y%m%d-%H%M%S.png")), img)
        self.flash_at = time.monotonic()
        self.notify("PHOTO ENREGISTREE")

    def close(self):
        self.stop_recording()
        self.tracker.close()

    def process(self, frame):
        """Detecte les mains dans `frame` (BGR, deja en miroir) et renvoie l'image finale."""
        return self.compose(frame, self.tracker.detect(frame, time.monotonic()))

    def compose(self, frame, hands):
        """Applique gestes et effets pour des mains deja detectees (objets Hand)."""
        s = frame.shape[0] / 720
        if self.background_at and time.monotonic() >= self.background_at:
            STATE["background"] = frame.copy()
            self.background_at = None
            self.notify("FOND CAPTURE")

        fists = [hand.fist for hand in hands]
        if self.fists.update(len(hands) == 2 and all(fists)):
            self.next_mode()
        mode = MODES[self.mode_idx]
        if self.pinch.update(any(hand.pinch and not hand.fist for hand in hands)):
            self.next_filter()
        self.hold_gestures(hands, mode)

        name, filt = FILTERS[self.filter_idx]
        # fond gris passif dans les modes a cadre ; DESSIN et LUMIERE ont deja leur propre fond
        out = frame.copy() if mode in ("DESSIN", "LUMIERE") else gris_passif(frame)
        self.label_tip = None
        if mode == "DESSIN":
            self.board.update(out, hands, s)
        elif mode == "LUMIERE":
            self.trails.update(out, hands, s)
        else:
            anchors = sum(self.frame.anchored)
            quad = self.frame.update(hands, fists, frame.shape[1], frame.shape[0])
            if sum(self.frame.anchored) > anchors:
                self.notify(f"COIN ANCRE {anchors + 1}/4")
            # index joints : tient tant qu'ils ne se sont pas nettement ecartes, pour ne pas rebasculer sur un tremblement
            near = len(hands) == 2 and not any(fists) and index_gap(hands) < JOIN_RATIO * (2 if self.joined else 1)
            self.joined = near
            if self.join.update(near):
                self.full = not self.full
                self.notify("FILTRE PLEIN ECRAN" if self.full else "FILTRE DANS LE CADRE")
            if self.full:
                h, w = frame.shape[:2]
                quad = None
                if mode == "TOILES":
                    whole = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
                    for band, (_, band_filter) in zip(split_quad(whole, self.bands), self.band_filters()):
                        paint_quad(out, frame, band, band_filter)
                else:
                    out[:] = filt(frame)
            elif quad is not None:
                if mode == "TOILES":
                    for band, (_, band_filter) in zip(split_quad(quad, self.bands), self.band_filters()):
                        paint_quad(out, frame, band, band_filter)
                else:
                    paint_quad(out, frame, quad, filt, warp=mode == "ECRAN")
                draw_corners(out, quad, s)
                self.frame.draw(out, s)
            for pts in hands:
                draw_hand(out, pts, s)
            if hands and quad is not None and mode != "TOILES":
                self.label_tip = min(hands, key=lambda p: p[WRIST][0])[INDEX_TIP]
        # photos et videos : l'image avec ses effets, sans l'interface
        if self.photo_at and time.monotonic() >= self.photo_at:
            self.photo_at = None
            self.save_photo(out)
        if self.recording:
            self.record(out)
            out = out.copy()  # l'interface ne doit pas finir dans la video

        self.fps = self.fps * 0.9 + 0.1 / max(1e-3, time.monotonic() - self.last_frame)
        self.last_frame = time.monotonic()
        if self.show_hud:
            self.draw_hud(out, mode, name, s)
        self.draw_overlays(out, s)
        return out

    def hold_gestures(self, hands, mode):
        """Signes a tenir : cornes = video, auriculaire seul = liberer / effacer."""
        poses = [tuple(hand.fingers) for hand in hands]
        if self.horns.update(HORNS in poses):
            self.toggle_recording()
        if self.pinky.update(PINKY_ONLY in poses):
            if mode == "LUMIERE":
                self.trails.clear()
                self.notify("TRAINEES EFFACEES")
            elif ANCHORING and mode != "DESSIN":  # le dessin ne s'efface que par EFFACER ou C
                self.release_anchors()

    def draw_hud(self, img, mode, filter_name, s):
        """Un coin par information : modes en haut a gauche, date / heure / FPS en haut a droite, gestes en bas a gauche."""
        h, w = img.shape[:2]
        m, small = round(20 * s), 13 * s

        # modes : le mode courant en blanc plein, precede d'une etoile
        size, gap, star = 15 * s, round(20 * s), round(6 * s)
        line = text_size(mode, size)[1]
        x = m
        for name in MODES:
            if name == mode:
                sparkle(img, x + star, m + line // 2, star)
                x += 2 * star + round(6 * s)
            text(img, name, x, m, size, 1.0 if name == mode else 0.4)
            x += text_size(name, size)[0] + gap

        band_names = [n for n, _ in self.band_filters()]
        label = None
        if mode == "TOILES":
            label = f"{self.bands} BANDES // " + " + ".join(band_names)
        elif mode in ("CADRE", "ECRAN"):
            label = f"{self.filter_idx + 1:02d}/{len(FILTERS):02d} // {filter_name}"
        elif mode == "LUMIERE":
            label = f"{self.trails.theme + 1:02d}/{len(TRAIL_THEMES):02d} // {TRAIL_THEMES[self.trails.theme][0]}"
        elif mode == "DESSIN":
            label = f"{self.board.brush + 1:02d}/{len(BRUSHES):02d} // {BRUSHES[self.board.brush]}"
        if label:
            text(img, label, m, m + line + round(14 * s), small, 0.8)

        text(img, time.strftime("%d.%m.%Y  %H:%M:%S") + f"  //  {self.fps:.0f} FPS", w - m, m, small, 0.8, align="right")

        if self.label_tip:  # nom du filtre au bout de l'index, a gauche du cadre
            tx, ty = self.label_tip
            text(img, filter_name, tx - round(16 * s), ty - text_size(filter_name, small)[1] // 2, small, align="right")

        # gestes du mode courant, en bas a gauche
        gestures = ["DEUX POINGS // MODE"]
        if mode == "DESSIN":
            gestures += ["INDEX // DESSINER", "INDEX + MAJEUR // DEPLACER", "POUCE + AURICULAIRE // PINCEAU",
                         "RESTER SUR EFFACER // TOUT EFFACER"]
        elif mode == "LUMIERE":
            gestures += ["POUCE + AURICULAIRE // COULEURS", "AURICULAIRE // EFFACER"]
        else:
            gestures += ["POUCE + INDEX DES DEUX MAINS // CADRE", "JOINDRE LES DEUX INDEX // " + ("RETOUR AU CADRE" if self.full else "PLEIN ECRAN"),
                         "POUCE + AURICULAIRE // FILTRE"]
            if ANCHORING:
                gestures += ["UN POING // ANCRER", "AURICULAIRE // LIBERER"]
        gestures.append("CORNES // VIDEO")
        step = text_size("H", small)[1] + round(9 * s)
        for i, label in enumerate(reversed(gestures)):
            text(img, label, m, h - m - step * (i + 1) + round(9 * s), small, 0.7)
        uses_background = "INVISIBLE" in (band_names if mode == "TOILES" else [filter_name] if mode in ("CADRE", "ECRAN") else [])
        if uses_background and STATE["background"] is None and not self.background_at:
            text(img, "INVISIBILITE // APPUIE SUR B PUIS SORS DU CHAMP", m, h - m - step * (len(gestures) + 2), small)

    def draw_overlays(self, img, s):
        """Ce qui reste affiche meme interface masquee : enregistrement, comptes a rebours, messages."""
        now = time.monotonic()
        h, w = img.shape[:2]
        m, small = round(20 * s), 13 * s

        if self.recording:
            t = int(now - self.record_start) if self.writer is not None else 0
            y = m + (round(26 * s) if self.show_hud else 0)  # sous la date quand l'interface est affichee
            x = text(img, f"REC {t // 60:02d}:{t % 60:02d}", w - m, y, small, align="right")
            if now % 1 < 0.6:  # point qui clignote, comme sur un camescope
                r = round(4 * s)
                cv2.circle(img, (x - round(12 * s), y + text_size("R", small)[1] // 2), r + 1, DARK, -1, cv2.LINE_AA)
                cv2.circle(img, (x - round(12 * s), y + text_size("R", small)[1] // 2), r, WHITE, -1, cv2.LINE_AA)

        if self.background_at:  # compte a rebours avant la capture du fond
            img[:] = img // 2
            text(img, "SORS DU CHAMP", w // 2, h // 2 - round(110 * s), 18 * s, align="center")
            text(img, str(math.ceil(self.background_at - now)), w // 2, h // 2 - round(70 * s), 130 * s, align="center")
        elif self.photo_at:  # compte a rebours avant la photo, sans assombrir pour pouvoir se cadrer
            text(img, f"PHOTO DANS {math.ceil(self.photo_at - now)}", w // 2, h // 2 - round(10 * s), 22 * s,
                 align="center")

        flash = 1 - (now - self.flash_at) / 0.25
        if flash > 0:  # eclair blanc au moment de la photo
            img[:] = cv2.convertScaleAbs(img, alpha=1 - 0.8 * flash, beta=255 * 0.8 * flash)

        message, until = self.toast
        if now < until:
            fade = min(1.0, (until - now) / 0.3)
            text(img, message, w // 2, h - round(120 * s), 16 * s, fade, align="center")


def screen_width():
    try:
        out = subprocess.run(["xrandr"], capture_output=True, text=True, timeout=2).stdout
        return int(re.search(r"(\d+)x\d+\s+[\d.]+\*", out).group(1))
    except Exception:
        return 1920


def letterbox(img):
    """Ajoute des bandes noires pour que l'image ait les proportions de la fenetre."""
    h, w = img.shape[:2]
    _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW)
    if win_w <= 0 or win_h <= 0:
        return img
    pad_x = max(0, round(h * win_w / win_h) - w)
    pad_y = max(0, round(w * win_h / win_w) - h)
    return cv2.copyMakeBorder(img, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def fit_window(frame, asked_w):
    """Recadre la fenetre si elle n'a pas obtenu la taille demandee.

    Sur un ecran mis a l'echelle (HiDPI), xrandr compte en pixels physiques : la taille demandee depasse
    l'ecran, le gestionnaire de fenetres la rabote et les proportions sont perdues (grosses bandes noires).
    """
    h, w = frame.shape[:2]
    for _ in range(5):  # laisse le temps a la fenetre de s'afficher
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(20)
    _, _, got_w, got_h = cv2.getWindowImageRect(WINDOW)
    if 0 < got_w < asked_w:  # rabotee : la taille obtenue donne la place disponible
        win_w = int(min(got_w, got_h * w / h) * WINDOW_SCREEN_RATIO)
        cv2.resizeWindow(WINDOW, win_w, win_w * h // w)


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:  # Qt leve une erreur une fois la derniere fenetre fermee
        return True


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # toujours l'image la plus recente (moins de retard)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 720p fluide
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Impossible d'ouvrir la webcam (/dev/video0).")

    h, w = frame.shape[:2]
    win_w = int(screen_width() * WINDOW_SCREEN_RATIO)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL)  # sans barres Qt, proportions gerees par letterbox
    cv2.resizeWindow(WINDOW, win_w, win_w * h // w)
    fit_window(frame, win_w)
    fullscreen = False

    app = App()
    while ok:
        frame = cv2.flip(frame, 1)  # effet miroir
        cv2.imshow(WINDOW, letterbox(app.process(frame)))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or window_closed():
            break
        if key == ord("f"):
            app.next_filter()
        if key == ord("F"):
            app.next_filter(-1)
        if key == ord("t"):
            app.change_bands()
        if key == ord("T"):
            app.change_bands(-1)
        if key == ord("v"):
            app.next_mode()
        if ord("1") <= key <= ord("9"):
            app.set_mode(key - ord("1"))
        if key == ord("b"):
            app.capture_background()
        if key == ord("c"):
            app.clear()
        if key == ord("x"):
            app.release_anchors()
        if key == ord("s"):
            app.capture_photo()
        if key == ord("r"):
            app.toggle_recording()
        if key == ord("h"):
            app.toggle_hud()
        if key == ord("p"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        ok, frame = cap.read()

    app.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
