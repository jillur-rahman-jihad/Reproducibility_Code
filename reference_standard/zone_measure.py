#!/usr/bin/env python3
"""
zone_measure.py - human annotators measure inhibition-zone diameters on the
disks that were marked with disk_marker.py.

Each time an annotator runs the script they enter a name (e.g. A1, Rahim),
and their measurements go into a NEW column of the same CSV:
        Diameter_mm_<name>
If that column already exists the script offers to continue it (it jumps to the
first disk that has no value yet), so a session can be stopped and resumed.

The script shows the ORIGINAL image (not the marked copy, so no drawing hides
the zone edge), zoomed on one marked disk at a time. The annotator fits a
circle to the zone edge and the diameter is converted to millimetres.

Usage
    python zone_measure.py                          # asks for the folder
    python zone_measure.py "path/to/images"
    python zone_measure.py "path/to/images" --annotator A1
    python zone_measure.py "path/to/images" --csv other.csv --ppm 8.5 --ref-size 1024

Requires Pillow:  pip install pillow

Scale
    8.5 pixels per mm for a 1024 x 1024 image (change with --ppm / --ref-size).
    For an image of another size the scale is adjusted to its width:
        ppm = 8.5 * image_width / 1024
    diameter_mm = 2 * radius_px / ppm

Fitting the circle
    Click on the zone edge      add an edge point (3 or more -> best-fit circle;
                                1-2 points -> circle around the marked disk)
    Drag anywhere               pull the circle edge to the mouse (resize)
    Drag the centre handle      move the circle
    Mouse wheel  or  + / -      fine-resize (Shift = faster)
    Arrow keys                  nudge the centre 1 px (Shift = 5 px)
    Right click / Backspace     remove the nearest / last edge point
    R                           reset this disk
    Z / X  or  Ctrl+wheel       zoom in / out
    E                           toggle contrast enhancement
Moving on
    Enter  or  S                save the diameter and go to the next disk
    N  or  Space                skip (leave blank) and go to the next disk
    B                           back to the previous disk
    Q  or  Esc                  quit (everything saved is already in the CSV)

Annotators do not see other annotators' values, so measurements stay blind.
Keep the CSV closed in Excel while measuring, or Windows will block writing.
"""

import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

try:
    from PIL import Image, ImageOps, ImageTk
except ImportError:
    sys.exit("Pillow is required. Install it with:  pip install pillow")


DEFAULT_PPM = 8.5
DEFAULT_REF_SIZE = 1024
COLUMN_PREFIX = "Diameter_mm_"
TYPE_COLOURS = {"Regular": "#22c55e", "Irregular": "#f59e0b", "Overlapping": "#ef4444"}
CIRCLE_COLOUR = "#00e5ff"
POINT_COLOUR = "#ffe600"
HANDLE_PX = 10          # screen px: grab distance for the centre handle
CLICK_SLOP = 4          # screen px: less movement than this is a click
DEFAULT_VIEW_MM = 28.0  # half-width of the zoomed view, in mm
MIN_SANE_MM, MAX_SANE_MM = 6.0, 50.0


MARKED_SUFFIX = "_marked"


def find_image(folder, image_name):
    """Find the image for a CSV row. Prefers the original; falls back to the
    marked copy made by disk_marker.py (e.g. '2.8.1. original_marked.jpg').
    Works whether you point the script at the image folder or its 'marked' folder.
    Returns (path, is_marked_copy) or (None, False)."""
    folder = Path(folder)
    p = Path(image_name)
    marked_name = f"{p.stem}{MARKED_SUFFIX}{p.suffix}"
    originals = [folder / image_name, folder.parent / image_name]
    marked = [folder / marked_name, folder / "marked" / marked_name]
    for cand in originals:
        if cand.is_file():
            return cand, False
    for cand in marked:
        if cand.is_file():
            return cand, True
    return None, False


def find_csv(folder):
    """disk_annotations.csv in the folder, or in its parent if the folder is 'marked'."""
    folder = Path(folder)
    for cand in (folder / "disk_annotations.csv", folder.parent / "disk_annotations.csv"):
        if cand.is_file():
            return cand
    return folder / "disk_annotations.csv"


def open_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)      # same orientation as disk_marker.py
    return img.convert("RGB")


# --------------------------------------------------------------------------- #
#  Circle fit (algebraic least squares, Kasa) - no numpy needed
# --------------------------------------------------------------------------- #
def _solve3(a, b):
    m = [row[:] + [v] for row, v in zip(a, b)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(3):
            if r != col:
                f = m[r][col] / m[col][col]
                for c in range(col, 4):
                    m[r][c] -= f * m[col][c]
    return [m[i][3] / m[i][i] for i in range(3)]


def fit_circle(points):
    """Best-fit circle through >= 3 points. Returns (cx, cy, r) or None."""
    n = len(points)
    if n < 3:
        return None
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = syy = sxy = sx = sy = sxz = syz = sz = 0.0
    for px, py in points:
        x, y = px - mx, py - my
        z = x * x + y * y
        sxx += x * x; syy += y * y; sxy += x * y
        sx += x; sy += y
        sxz += x * z; syz += y * z; sz += z
    sol = _solve3([[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], [-sxz, -syz, -sz])
    if sol is None:
        return None
    d, e, f = sol
    cx, cy = -d / 2, -e / 2
    r2 = cx * cx + cy * cy - f
    if r2 <= 0:
        return None
    return cx + mx, cy + my, math.sqrt(r2)


# --------------------------------------------------------------------------- #
#  CSV storage (keeps every column that is already there)
# --------------------------------------------------------------------------- #
class Store:
    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            self.fieldnames = [c for c in (reader.fieldnames or []) if c]
            self.rows = [{k: (v or "") for k, v in r.items() if k} for r in reader]
        for col in ("UID", "Image", "X_px", "Y_px"):
            if col not in self.fieldnames:
                raise ValueError(f"{self.path.name} has no '{col}' column - "
                                 "is this the file made by disk_marker.py?")

    def annotator_columns(self):
        return [c for c in self.fieldnames if c.startswith(COLUMN_PREFIX)]

    def add_column(self, name):
        if name not in self.fieldnames:
            self.fieldnames.append(name)
            for r in self.rows:
                r.setdefault(name, "")

    def save(self):
        tmp = self.path.with_name(self.path.name + ".tmp")
        while True:
            try:
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(self.rows)
                os.replace(tmp, self.path)
                return True
            except PermissionError:
                if not messagebox.askretrycancel(
                        "File in use", f"Cannot write {self.path.name}.\n"
                        "It is probably open in Excel - close it and press Retry."):
                    return False


def choose_column(root, store, preset=None):
    """Ask for the annotator name; return the column name or None."""
    existing = store.annotator_columns()
    suggestion = preset or f"A{len(existing) + 1}"
    while True:
        name = preset or simpledialog.askstring(
            "Annotator", "Annotator name or ID (letters, numbers, '-'):\n"
            + (f"\nAlready in the file: {', '.join(c[len(COLUMN_PREFIX):] for c in existing)}"
               if existing else ""),
            initialvalue=suggestion, parent=root)
        preset = None
        if name is None:
            return None
        name = re.sub(r"[^A-Za-z0-9-]+", "", name)
        if not name:
            messagebox.showwarning("Annotator", "Please enter a name or ID.", parent=root)
            continue
        col = COLUMN_PREFIX + name
        if col in store.fieldnames:
            filled = sum(1 for r in store.rows if r.get(col))
            ans = messagebox.askyesnocancel(
                "Column exists",
                f"{col} already has {filled} of {len(store.rows)} disks measured.\n\n"
                "Yes = continue this annotator's column\n"
                "No = enter a different name")
            if ans is None:
                return None
            if not ans:
                suggestion = name + "-2"
                continue
        return col


# --------------------------------------------------------------------------- #
#  Main window
# --------------------------------------------------------------------------- #
class MeasureApp:
    def __init__(self, root, store, folder, column, ppm, ref_size):
        self.root, self.store, self.folder = root, store, Path(folder)
        self.column, self.base_ppm, self.ref_size = column, ppm, ref_size
        self.rows = [r for r in store.rows if r.get("X_px") and r.get("Y_px")]

        self.img = None
        self.img_path = None
        self.is_marked = False
        self.ppm = ppm
        self.view_mm = DEFAULT_VIEW_MM
        self.enhance = False
        self.tk_img = None
        self.origin = (0.0, 0.0)
        self.scale = 1.0
        self.offset = (0, 0)

        self.points = []
        self.circle = None          # (cx, cy, r) in image pixels
        self.fitted = False
        self.drag = None
        self._resize_job = None

        root.title(f"Zone measure - {column}")
        root.geometry("1000x950")
        root.minsize(600, 600)

        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, anchor="w",
                  font=("TkDefaultFont", 11, "bold")).pack(fill="x", padx=8, pady=(6, 0))
        self.disk_info = tk.StringVar()
        ttk.Label(root, textvariable=self.disk_info, anchor="w",
                  font=("TkDefaultFont", 14, "bold")).pack(fill="x", padx=8, pady=(2, 4))

        self.canvas = tk.Canvas(root, bg="#111", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)

        self.measure = tk.StringVar()
        ttk.Label(root, textvariable=self.measure, anchor="w",
                  font=("TkDefaultFont", 13, "bold")).pack(fill="x", padx=8, pady=(6, 2))
        bar = ttk.Frame(root)
        bar.pack(fill="x", padx=8, pady=(0, 4))
        for text, cmd in (("Save & next (Enter)", self.save_next), ("Skip (N)", self.skip),
                          ("Back (B)", self.back), ("Reset (R)", self.reset)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=3)

        ttk.Label(root, anchor="w", foreground="#555", justify="left",
                  text="Click the zone edge to add points (3+ = best fit)  ·  drag = pull the "
                       "edge  ·  drag centre = move  ·  wheel or +/- = resize\n"
                       "Arrows = nudge  ·  right-click / Backspace = remove point  ·  "
                       "Z / X = zoom  ·  E = contrast\n"
                       "Enter = save & next  ·  N = skip  ·  B = back  ·  Q = quit"
                  ).pack(fill="x", padx=8, pady=(0, 6))

        c = self.canvas
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Button-3>", self._right_click)
        c.bind("<Button-2>", self._right_click)
        c.bind("<MouseWheel>", self._wheel)                       # Windows / macOS
        c.bind("<Button-4>", lambda e: self._wheel(e, +1))        # Linux
        c.bind("<Button-5>", lambda e: self._wheel(e, -1))
        c.bind("<Configure>", self._on_resize)

        keys = {
            ("<Return>", "<KP_Enter>", "s", "S"): self.save_next,
            ("n", "N", "<space>"): self.skip,
            ("b", "B"): self.back,
            ("r", "R"): self.reset,
            ("<BackSpace>",): self.remove_last_point,
            ("z", "Z"): lambda: self.zoom(0.8),
            ("x", "X"): lambda: self.zoom(1.25),
            ("e", "E"): self.toggle_enhance,
            ("q", "Q", "<Escape>"): self.quit,
            ("+", "=", "<KP_Add>"): lambda: self.change_radius(0.5),
            ("-", "_", "<KP_Subtract>"): lambda: self.change_radius(-0.5),
        }
        for seq, fn in keys.items():
            for k in seq:
                root.bind(k, lambda e, fn=fn: fn())
        for key, (dx, dy) in {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}.items():
            root.bind(f"<{key}>", lambda e, d=(dx, dy): self.nudge(*d))
            root.bind(f"<Shift-{key}>", lambda e, d=(dx, dy): self.nudge(d[0] * 5, d[1] * 5))
        root.protocol("WM_DELETE_WINDOW", self.quit)

        first_blank = next((i for i, r in enumerate(self.rows) if not r.get(column)), None)
        self.i = first_blank if first_blank is not None else 0
        root.after(100, self.load_disk)

    # ---- data ------------------------------------------------------------- #
    @property
    def row(self):
        return self.rows[self.i]

    def n_done(self):
        return sum(1 for r in self.rows if r.get(self.column))

    def load_disk(self):
        row = self.row
        path, is_marked = find_image(self.folder, row["Image"])
        if path is None:
            self.img, self.img_path, self.is_marked = None, self.folder / row["Image"], False
        elif path != self.img_path:
            self.img_path, self.is_marked = path, is_marked
            try:
                self.img = open_image(path)
                self.ppm = self.base_ppm * self.img.width / self.ref_size
            except Exception:
                self.img = None
        self.center_mark = (float(row["X_px"]), float(row["Y_px"]))
        self.points, self.circle, self.fitted, self.drag = [], None, False, None

        ztype = row.get("Type", "")
        shown = self.img_path.name if self.img_path else row["Image"]
        warn = "   (marked copy - labels may cover the edge)" if self.is_marked else ""
        self.disk_info.set(f"{row.get('Disk', '?')}   ·   {ztype}   ·   {shown}{warn}")
        self.render()

    # ---- view ------------------------------------------------------------- #
    def render(self):
        c = self.canvas
        c.delete("all")
        self._update_status()
        cw, ch = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        if self.img is None:
            c.create_text(cw / 2, ch / 2, fill="white", font=("TkDefaultFont", 14),
                          text=f"Image not found:\n{self.img_path}\n\nPress N to skip.")
            self._update_measure()
            return
        half = self.view_mm * self.ppm
        cx, cy = self.center_mark
        box = (int(round(cx - half)), int(round(cy - half)),
               int(round(cx + half)), int(round(cy + half)))
        crop = self.img.crop(box)             # areas outside the image come out black
        if self.enhance:
            crop = ImageOps.autocontrast(crop, cutoff=1)
        side = box[2] - box[0]
        self.scale = min(cw, ch) / side
        disp = max(int(side * self.scale), 1)
        self.offset = ((cw - disp) // 2, (ch - disp) // 2)
        self.origin = (box[0], box[1])
        resample = Image.NEAREST if self.scale >= 3 else Image.LANCZOS
        self.tk_img = ImageTk.PhotoImage(crop.resize((disp, disp), resample))
        c.create_image(*self.offset, anchor="nw", image=self.tk_img)
        self.draw_overlay()

    def to_canvas(self, x, y):
        return ((x - self.origin[0]) * self.scale + self.offset[0],
                (y - self.origin[1]) * self.scale + self.offset[1])

    def to_image(self, sx, sy):
        return ((sx - self.offset[0]) / self.scale + self.origin[0],
                (sy - self.offset[1]) / self.scale + self.origin[1])

    def draw_overlay(self):
        c = self.canvas
        c.delete("ov")
        if self.img is None:
            return
        mx, my = self.to_canvas(*self.center_mark)
        col = TYPE_COLOURS.get(self.row.get("Type"), "#38bdf8")
        c.create_line(mx - 7, my, mx + 7, my, fill=col, width=2, tags="ov")
        c.create_line(mx, my - 7, mx, my + 7, fill=col, width=2, tags="ov")
        if self.circle:
            x, y, r = self.circle
            sx, sy = self.to_canvas(x, y)
            sr = r * self.scale
            c.create_oval(sx - sr, sy - sr, sx + sr, sy + sr, outline=CIRCLE_COLOUR,
                          width=2, tags="ov")
            c.create_rectangle(sx - 4, sy - 4, sx + 4, sy + 4, outline=CIRCLE_COLOUR,
                               width=2, tags="ov")
        for px, py in self.points:
            sx, sy = self.to_canvas(px, py)
            c.create_oval(sx - 4, sy - 4, sx + 4, sy + 4, outline="black",
                          fill=POINT_COLOUR, tags="ov")
        self._update_measure()

    def _update_status(self):
        self.status.set(f"{self.column}   ·   disk {self.i + 1} of {len(self.rows)}   ·   "
                        f"{self.n_done()} measured   ·   {self.ppm:.3f} px/mm")

    def _update_measure(self):
        saved = self.row.get(self.column, "")
        note = f"   (saved: {saved} mm - Enter overwrites)" if saved else ""
        if self.circle:
            d_px = 2 * self.circle[2]
            how = f"fit of {len(self.points)} pts" if self.fitted else "manual"
            self.measure.set(f"Diameter: {d_px / self.ppm:.2f} mm  ({d_px:.1f} px, {how}){note}")
        else:
            self.measure.set(f"No circle yet{note}")

    def _on_resize(self, _e):
        if self._resize_job:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self.render)

    def zoom(self, factor):
        self.view_mm = min(max(self.view_mm * factor, 4.0), 80.0)
        self.render()

    def toggle_enhance(self):
        self.enhance = not self.enhance
        self.render()

    # ---- circle editing --------------------------------------------------- #
    def _refit(self):
        fit = fit_circle(self.points)
        if fit:
            self.circle, self.fitted = fit, True
        elif self.points:     # 1-2 points: circle around the marked disk
            cx, cy = self.center_mark
            r = sum(math.hypot(px - cx, py - cy) for px, py in self.points) / len(self.points)
            self.circle, self.fitted = (cx, cy, r), True
        else:
            self.circle, self.fitted = None, False

    def _press(self, e):
        if self.img is None:
            return
        self.drag = {"start": (e.x, e.y), "moved": False, "mode": "edge"}
        if self.circle:
            sx, sy = self.to_canvas(self.circle[0], self.circle[1])
            if math.hypot(e.x - sx, e.y - sy) <= HANDLE_PX:
                ix, iy = self.to_image(e.x, e.y)
                self.drag.update(mode="move", grab=(self.circle[0] - ix, self.circle[1] - iy))

    def _motion(self, e):
        if not self.drag:
            return
        sx0, sy0 = self.drag["start"]
        if not self.drag["moved"] and math.hypot(e.x - sx0, e.y - sy0) < CLICK_SLOP:
            return
        self.drag["moved"] = True
        ix, iy = self.to_image(e.x, e.y)
        if self.drag["mode"] == "move":
            gx, gy = self.drag["grab"]
            self.circle = (ix + gx, iy + gy, self.circle[2])
        else:
            cx, cy = (self.circle[0], self.circle[1]) if self.circle else self.center_mark
            self.circle = (cx, cy, max(math.hypot(ix - cx, iy - cy), 1.0))
        self.fitted = False
        self.draw_overlay()

    def _release(self, e):
        if not self.drag:
            return
        clicked = not self.drag["moved"] and self.drag["mode"] == "edge"
        self.drag = None
        if clicked:
            self.points.append(self.to_image(e.x, e.y))
            self._refit()
            self.draw_overlay()

    def _right_click(self, e):
        if not self.points:
            return
        dists = [math.hypot(e.x - sx, e.y - sy)
                 for sx, sy in (self.to_canvas(*p) for p in self.points)]
        self.points.pop(dists.index(min(dists)))
        self._refit()
        self.draw_overlay()

    def remove_last_point(self):
        if self.points:
            self.points.pop()
            self._refit()
            self.draw_overlay()

    def _wheel(self, e, direction=None):
        if direction is None:
            direction = 1 if e.delta > 0 else -1
        if e.state & 0x0004:                       # Ctrl + wheel = zoom
            self.zoom(0.8 if direction > 0 else 1.25)
            return
        step = 2.0 if e.state & 0x0001 else 0.5    # Shift = faster
        self.change_radius(direction * step)

    def change_radius(self, delta_px):
        if not self.circle:
            cx, cy = self.center_mark
            self.circle = (cx, cy, 6.0 * self.ppm / 2)   # start at the 6 mm disk edge
        x, y, r = self.circle
        self.circle, self.fitted = (x, y, max(r + delta_px, 1.0)), False
        self.draw_overlay()

    def nudge(self, dx, dy):
        if self.circle:
            x, y, r = self.circle
            self.circle, self.fitted = (x + dx, y + dy, r), False
            self.draw_overlay()

    def reset(self):
        self.points, self.circle, self.fitted = [], None, False
        self.draw_overlay()

    # ---- navigation ------------------------------------------------------- #
    def save_next(self):
        if not self.circle:
            messagebox.showinfo("No circle", "Fit a circle first, or press N to skip this disk.")
            return
        d_mm = 2 * self.circle[2] / self.ppm
        if not MIN_SANE_MM <= d_mm <= MAX_SANE_MM and not messagebox.askyesno(
                "Unusual diameter", f"{d_mm:.2f} mm is outside {MIN_SANE_MM:g}-{MAX_SANE_MM:g} mm."
                                    " Save it anyway?"):
            return
        self.row[self.column] = f"{d_mm:.2f}"
        if not self.store.save():
            messagebox.showwarning("Not saved", "The value is kept in memory and will be saved "
                                                "with the next disk or when you quit.")
        self.go(self.i + 1)

    def skip(self):
        self.go(self.i + 1)

    def back(self):
        self.go(self.i - 1)

    def go(self, new_i):
        if new_i < 0:
            return
        if new_i >= len(self.rows):
            blank = next((i for i, r in enumerate(self.rows) if not r.get(self.column)), None)
            if blank is None:
                messagebox.showinfo("Done", f"All {len(self.rows)} disks are measured in "
                                            f"{self.column}.")
            elif messagebox.askyesno("End of list",
                                     f"{len(self.rows) - self.n_done()} disk(s) are still "
                                     "blank. Go to the first one?"):
                self.i = blank
                self.load_disk()
            return
        self.i = new_i
        self.load_disk()

    def quit(self):
        self.store.save()
        self.root.destroy()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Measure zone diameters on marked disks.")
    ap.add_argument("folder", nargs="?", help="folder with the original plate images")
    ap.add_argument("--csv", help="annotation CSV (default: disk_annotations.csv in the folder)")
    ap.add_argument("--annotator", help="annotator name/ID (otherwise asked on start)")
    ap.add_argument("--ppm", type=float, default=DEFAULT_PPM,
                    help=f"pixels per mm at the reference size (default {DEFAULT_PPM})")
    ap.add_argument("--ref-size", type=int, default=DEFAULT_REF_SIZE,
                    help=f"image width the ppm refers to (default {DEFAULT_REF_SIZE})")
    args = ap.parse_args()

    root = tk.Tk()
    root.withdraw()
    folder = args.folder or filedialog.askdirectory(title="Folder with the original plate images")
    if not folder:
        return
    csv_path = Path(args.csv) if args.csv else find_csv(folder)
    if not csv_path.exists():
        picked = filedialog.askopenfilename(title="Choose the annotation CSV",
                                            filetypes=[("CSV", "*.csv")])
        if not picked:
            return
        csv_path = Path(picked)
    try:
        store = Store(csv_path)
    except Exception as exc:
        messagebox.showerror("Cannot read CSV", str(exc))
        return
    if not store.rows:
        messagebox.showerror("Empty CSV", f"No disks in {csv_path.name}. Mark some first.")
        return

    column = choose_column(root, store, args.annotator)
    if not column:
        return
    store.add_column(column)
    if not store.save():
        return
    root.deiconify()
    MeasureApp(root, store, folder, column, args.ppm, args.ref_size)
    root.mainloop()


if __name__ == "__main__":
    main()
