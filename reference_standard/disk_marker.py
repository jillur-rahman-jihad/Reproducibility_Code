#!/usr/bin/env python3
"""
disk_marker.py - mark antibiotic disks on Kirby-Bauer plate images.

Goes through every image in a folder, lets you mark each disk on it, asks for
the disk name and the zone type (Regular / Irregular / Overlapping), and keeps
all marks in ONE CSV file (like minenco.csv). Every mark is saved the moment
you make it, so you can quit at any time and carry on later.

Usage
    python disk_marker.py                      # asks for the folder
    python disk_marker.py path/to/images
    python disk_marker.py path/to/images --out my_disks.csv
    python disk_marker.py path/to/images --export-marked   # only (re)make marked copies

Requires Pillow:  pip install pillow

Controls
    Left click                 mark a disk at that point
    Left click + drag          draw a circle around the zone (centre -> edge)
    Right click on a mark      delete that mark
    U  or  Ctrl+Z              undo the last mark on this image
    Right arrow / N / Space    next image
    Left arrow  / P            previous image
    G                          go to image number ...
    Q  or  Esc                 quit (everything is already saved)

In the disk dialog
    type the name (or pick from the list), choose the type
    Alt+1 / Alt+2 / Alt+3      Regular / Irregular / Overlapping
    Enter = save, Esc = cancel

The CSV
    Columns written by this script:
        UID, Image, Disk, Type, X_px, Y_px, Radius_px, Diameter_px
    UID is "<image name without extension>_<disk>", e.g. 4.36.1_CIP.
    The same disk name twice on one image becomes 4.36.1_FOX-2, 4.36.1_FOX-3 ...
    (the Disk column stays FOX, so grouping by disk still works).
    Coordinates are in pixels of the ORIGINAL image, not the screen.
    Radius_px / Diameter_px are only filled when you drag a circle.

    You can add your own columns to the CSV later (e.g. Actual_Diameter).
    The script keeps them: it reads the header that is there and only adds
    its own columns if they are missing. Keep the file as .csv and close it
    in Excel while marking, or Windows will not let the script write to it.

Marked images
    Every time you add, delete or undo a mark, a copy of that image with the
    marks drawn on it (same colours and labels as on screen, at full
    resolution) is saved to  <image folder>/marked/<image name>_marked.<ext>
    The original images are never changed. If you delete every mark on an
    image, its marked copy is deleted too. Use --marked-dir to save the copies
    somewhere else, and --export-marked to rebuild all of them from the CSV
    without opening the window (e.g. after editing the CSV by hand).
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
    from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk
except ImportError:
    sys.exit("Pillow is required. Install it with:  pip install pillow")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
TYPES = ["Regular", "Irregular", "Overlapping"]
TYPE_COLOURS = {"Regular": "#22c55e", "Irregular": "#f59e0b", "Overlapping": "#ef4444"}
KNOWN_DISKS = ["AK", "AM10", "AMC", "CAZ", "CIP", "CN", "CPD", "CRO", "ETP",
               "F100", "FEP", "FF", "FOX", "MEM", "PEF", "SXT", "TOB", "TPZ"]
CORE_COLUMNS = ["UID", "Image", "Disk", "Type", "X_px", "Y_px", "Radius_px", "Diameter_px"]
CLICK_TOLERANCE = 5     # screen pixels: moving less than this is a click, not a drag
PICK_DISTANCE = 15      # screen pixels: how close a right click must be to a mark


def natural_key(path):
    """Sort 4.9.1 before 4.10.1."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def list_images(folder):
    return sorted((p for p in Path(folder).iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key)


def open_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)      # respect camera rotation
    return img.convert("RGB")


def _load_font(size):
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf",
                 "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)    # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def render_marked(img, rows):
    """Return a copy of img (full resolution) with the marks in rows drawn on it."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    short = min(out.size)
    line = max(2, round(short / 400))
    dot = max(4, round(short / 200))
    font = _load_font(max(14, round(short / 45)))
    for row in rows:
        try:
            x, y = float(row["X_px"]), float(row["Y_px"])
        except (KeyError, ValueError):
            continue
        colour = TYPE_COLOURS.get(row.get("Type"), "#38bdf8")
        if row.get("Radius_px"):
            try:
                r = float(row["Radius_px"])
                draw.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=line)
            except ValueError:
                pass
        draw.ellipse((x - dot, y - dot, x + dot, y + dot), fill=colour, outline="black")
        label = row["UID"].split("_", 1)[-1] if row.get("UID") else row.get("Disk", "")
        tx, ty = x + dot * 2, y - dot * 2
        x1, y1, x2, y2 = draw.textbbox((tx, ty), label, font=font, anchor="ls")
        pad = max(2, line)
        draw.rectangle((x1 - pad, y1 - pad, x2 + pad, y2 + pad), fill=colour)
        draw.text((tx, ty), label, font=font, fill="black", anchor="ls")
    return out


def marked_path(image_path, marked_dir):
    return Path(marked_dir) / f"{image_path.stem}_marked{image_path.suffix}"


def save_marked_copy(image_path, img, rows, marked_dir):
    """Write the marked copy, or remove it when the image has no marks left."""
    dest = marked_path(image_path, marked_dir)
    if not rows:
        if dest.exists():
            dest.unlink()
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    marked = render_marked(img, rows)
    if dest.suffix.lower() in (".jpg", ".jpeg"):
        marked.save(dest, quality=95)
    else:
        marked.save(dest)
    return dest


# --------------------------------------------------------------------------- #
#  CSV storage
# --------------------------------------------------------------------------- #
class AnnotationStore:
    """All marks in one CSV. Keeps any extra columns the user has added."""

    def __init__(self, path):
        self.path = Path(path)
        self.fieldnames = list(CORE_COLUMNS)
        self.rows = []
        self.unsaved = False
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    self.fieldnames = [c for c in reader.fieldnames if c]
                    for col in CORE_COLUMNS:
                        if col not in self.fieldnames:
                            self.fieldnames.append(col)
                self.rows = [{k: (v or "") for k, v in r.items() if k} for r in reader]

    def for_image(self, image_name):
        return [r for r in self.rows if r.get("Image") == image_name]

    def uids(self):
        return {r.get("UID") for r in self.rows}

    def disk_names(self):
        return {r.get("Disk") for r in self.rows if r.get("Disk")}

    def add(self, row):
        full = {k: "" for k in self.fieldnames}
        full.update(row)
        self.rows.append(full)
        self.save()

    def remove(self, row):
        self.rows = [r for r in self.rows if r is not row]
        self.save()

    def save(self):
        tmp = self.path.with_name(self.path.name + ".tmp")
        while True:
            try:
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(self.rows)
                os.replace(tmp, self.path)
                self.unsaved = False
                return True
            except PermissionError:
                if not messagebox.askretrycancel(
                        "File in use",
                        f"Cannot write {self.path.name}.\n"
                        "It is probably open in Excel - close it and press Retry."):
                    self.unsaved = True
                    messagebox.showwarning(
                        "Not saved yet",
                        "Your marks are kept in memory and will be saved with the next change "
                        "or when you quit.")
                    return False


# --------------------------------------------------------------------------- #
#  Dialog: disk name + type
# --------------------------------------------------------------------------- #
class DiskDialog(tk.Toplevel):
    def __init__(self, parent, suggestions, default_type):
        super().__init__(parent)
        self.title("Disk details")
        self.transient(parent)
        self.resizable(False, False)
        self.result = None

        ttk.Label(self, text="Disk name:").grid(row=0, column=0, sticky="w", padx=10, pady=(12, 6))
        self.name_var = tk.StringVar()
        self.combo = ttk.Combobox(self, textvariable=self.name_var, values=suggestions, width=20)
        self.combo.grid(row=0, column=1, sticky="w", padx=10, pady=(12, 6))

        ttk.Label(self, text="Type:").grid(row=1, column=0, sticky="nw", padx=10)
        self.type_var = tk.StringVar(value=default_type)
        box = ttk.Frame(self)
        box.grid(row=1, column=1, sticky="w", padx=10)
        for i, t in enumerate(TYPES, start=1):
            ttk.Radiobutton(box, text=f"{t}   (Alt+{i})", value=t,
                            variable=self.type_var).pack(anchor="w")
            self.bind(f"<Alt-Key-{i}>", lambda e, t=t: self.type_var.set(t))

        buttons = ttk.Frame(self)
        buttons.grid(row=2, column=0, columnspan=2, pady=12)
        ttk.Button(buttons, text="Save (Enter)", command=self._ok).pack(side="left", padx=6)
        ttk.Button(buttons, text="Cancel (Esc)", command=self._cancel).pack(side="left", padx=6)

        self.bind("<Return>", lambda e: self._ok())
        self.bind("<KP_Enter>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        self.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 3
        self.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        self.grab_set()
        self.combo.focus_set()
        self.wait_window(self)

    def _ok(self):
        name = re.sub(r"\s+", "", self.name_var.get()).upper()
        if not name:
            messagebox.showwarning("Missing name", "Please enter the disk name.", parent=self)
            return
        if "_" in name:
            messagebox.showwarning("Invalid name",
                                   "Please don't use '_' in the disk name (it separates "
                                   "image and disk in the UID).", parent=self)
            return
        self.result = (name, self.type_var.get())
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


# --------------------------------------------------------------------------- #
#  Main window
# --------------------------------------------------------------------------- #
class MarkerApp:
    def __init__(self, root, images, store, marked_dir):
        self.root = root
        self.images = images
        self.store = store
        self.marked_dir = Path(marked_dir)
        self.image_ok = False
        self.idx = self._first_unmarked()
        self.last_type = TYPES[0]

        self.pil_img = None        # full-resolution image
        self.tk_img = None         # what is on screen
        self.scale = 1.0
        self.offset = (0, 0)
        self.drag_start = None
        self.preview_ids = []
        self._resize_job = None

        root.title("Disk marker")
        root.geometry("1200x900")
        root.minsize(600, 500)

        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, anchor="w",
                  font=("TkDefaultFont", 11, "bold")).pack(fill="x", padx=8, pady=(6, 2))
        self.canvas = tk.Canvas(root, bg="#202020", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        ttk.Label(root, anchor="w", foreground="#555",
                  text="Click = mark disk   Drag = circle the zone   Right-click = delete   "
                       "U = undo   ←/→ = prev/next   G = go to   Q = quit      "
                       "Colours: green Regular · orange Irregular · red Overlapping"
                  ).pack(fill="x", padx=8, pady=(2, 6))

        c = self.canvas
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Button-3>", self._on_right_click)
        c.bind("<Button-2>", self._on_right_click)          # macOS trackpads
        c.bind("<Configure>", self._on_resize)
        for key in ("<Right>", "n", "N", "<space>"):
            root.bind(key, lambda e: self.go(self.idx + 1))
        for key in ("<Left>", "p", "P"):
            root.bind(key, lambda e: self.go(self.idx - 1))
        for key in ("u", "U", "<Control-z>", "<Command-z>"):
            root.bind(key, lambda e: self.undo())
        for key in ("g", "G"):
            root.bind(key, lambda e: self.jump())
        for key in ("q", "Q", "<Escape>"):
            root.bind(key, lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        root.after(100, self.load_image)

    # ---- helpers --------------------------------------------------------- #
    @property
    def image_path(self):
        return self.images[self.idx]

    def _first_unmarked(self):
        for i, p in enumerate(self.images):
            if not self.store.for_image(p.name):
                return i
        return 0

    def _to_image(self, cx, cy):
        ox, oy = self.offset
        return (cx - ox) / self.scale, (cy - oy) / self.scale

    def _to_canvas(self, ix, iy):
        ox, oy = self.offset
        return ix * self.scale + ox, iy * self.scale + oy

    def _inside_image(self, ix, iy):
        w, h = self.pil_img.size
        return 0 <= ix < w and 0 <= iy < h

    # ---- image + drawing ------------------------------------------------- #
    def load_image(self):
        try:
            self.pil_img = open_image(self.image_path)
            self.image_ok = True
        except Exception as exc:                    # unreadable file
            messagebox.showerror("Cannot open image", f"{self.image_path.name}\n\n{exc}")
            self.pil_img = Image.new("RGB", (800, 600), "#444")
            self.image_ok = False
        self.redraw()

    def _save_marked(self):
        """Refresh the marked copy of the current image after any change."""
        if not self.image_ok:
            return
        try:
            save_marked_copy(self.image_path, self.pil_img,
                             self.store.for_image(self.image_path.name), self.marked_dir)
        except Exception as exc:
            messagebox.showwarning("Marked copy not saved",
                                   f"Could not save the marked copy of {self.image_path.name}:"
                                   f"\n{exc}\n\nYour marks are still in the CSV.")

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.pil_img is None:
            return
        cw, ch = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        w, h = self.pil_img.size
        self.scale = min(cw / w, ch / h)
        dw, dh = max(int(w * self.scale), 1), max(int(h * self.scale), 1)
        self.offset = ((cw - dw) // 2, (ch - dh) // 2)
        shown = self.pil_img.resize((dw, dh), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(shown)
        c.create_image(*self.offset, anchor="nw", image=self.tk_img)

        for row in self.store.for_image(self.image_path.name):
            self._draw_mark(row)
        self._update_status()

    def _draw_mark(self, row):
        c = self.canvas
        try:
            x, y = float(row["X_px"]), float(row["Y_px"])
        except (KeyError, ValueError):
            return
        colour = TYPE_COLOURS.get(row.get("Type"), "#38bdf8")
        cx, cy = self._to_canvas(x, y)
        r_txt = row.get("Radius_px", "")
        if r_txt:
            try:
                r = float(r_txt) * self.scale
                c.create_oval(cx - r, cy - r, cx + r, cy + r, outline=colour, width=2)
            except ValueError:
                pass
        c.create_oval(cx - 4, cy - 4, cx + 4, cy + 4, fill=colour, outline="black")
        label = row["UID"].split("_", 1)[-1] if row.get("UID") else row.get("Disk", "")
        tid = c.create_text(cx + 8, cy - 8, text=label, anchor="sw", fill="black",
                            font=("TkDefaultFont", 10, "bold"))
        x1, y1, x2, y2 = c.bbox(tid)
        bg = c.create_rectangle(x1 - 3, y1 - 1, x2 + 3, y2 + 1, fill=colour, outline="")
        c.tag_lower(bg, tid)

    def _update_status(self):
        n = len(self.store.for_image(self.image_path.name))
        done = sum(1 for p in self.images if self.store.for_image(p.name))
        warn = "   (NOT SAVED - close the CSV in Excel)" if self.store.unsaved else ""
        self.status.set(f"[{self.idx + 1}/{len(self.images)}]  {self.image_path.name}   ·   "
                        f"{n} disk(s) on this image   ·   {done} image(s) marked   ·   "
                        f"saving to {self.store.path.name}{warn}")
        self.root.title(f"Disk marker - {self.image_path.name}")

    def _on_resize(self, _event):
        if self._resize_job:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self.redraw)

    # ---- mouse ------------------------------------------------------------ #
    def _on_press(self, e):
        self.drag_start = (e.x, e.y)
        self._clear_preview()

    def _on_drag(self, e):
        if not self.drag_start:
            return
        sx, sy = self.drag_start
        r = math.hypot(e.x - sx, e.y - sy)
        self._clear_preview()
        if r >= CLICK_TOLERANCE:
            self.preview_ids = [
                self.canvas.create_oval(sx - r, sy - r, sx + r, sy + r,
                                        outline="#38bdf8", width=2, dash=(4, 3)),
                self.canvas.create_line(sx, sy, e.x, e.y, fill="#38bdf8", dash=(2, 2)),
            ]

    def _on_release(self, e):
        if not self.drag_start:
            return
        sx, sy = self.drag_start
        self.drag_start = None
        r_screen = math.hypot(e.x - sx, e.y - sy)
        ix, iy = self._to_image(sx, sy)
        if not self._inside_image(ix, iy):
            self._clear_preview()
            return
        radius = r_screen / self.scale if r_screen >= CLICK_TOLERANCE else None
        if radius is None:   # show where the click landed while the dialog is open
            self.preview_ids.append(self.canvas.create_oval(
                sx - 5, sy - 5, sx + 5, sy + 5, outline="#38bdf8", width=2))
        self._ask_and_add(ix, iy, radius)
        self._clear_preview()

    def _clear_preview(self):
        for i in self.preview_ids:
            self.canvas.delete(i)
        self.preview_ids = []

    def _on_right_click(self, e):
        best, best_d = None, None
        for row in self.store.for_image(self.image_path.name):
            try:
                cx, cy = self._to_canvas(float(row["X_px"]), float(row["Y_px"]))
            except (KeyError, ValueError):
                continue
            d = math.hypot(e.x - cx, e.y - cy)
            if d <= PICK_DISTANCE and (best_d is None or d < best_d):
                best, best_d = row, d
        if best and messagebox.askyesno("Delete mark", f"Delete {best['UID']}?"):
            self.store.remove(best)
            self._save_marked()
            self.redraw()

    # ---- adding / removing ----------------------------------------------- #
    def _ask_and_add(self, ix, iy, radius):
        suggestions = sorted(set(KNOWN_DISKS) | self.store.disk_names())
        dlg = DiskDialog(self.root, suggestions, self.last_type)
        if not dlg.result:
            return
        disk, ztype = dlg.result
        self.last_type = ztype

        stem = self.image_path.stem
        uid = f"{stem}_{disk}"
        existing = self.store.uids()
        if uid in existing:
            n = 2
            while f"{uid}-{n}" in existing:
                n += 1
            if not messagebox.askyesno(
                    "Disk already marked",
                    f"{disk} is already marked on this image.\n"
                    f"Add another one as {uid}-{n}?"):
                return
            uid = f"{uid}-{n}"

        self.store.add({
            "UID": uid,
            "Image": self.image_path.name,
            "Disk": disk,
            "Type": ztype,
            "X_px": f"{ix:.1f}",
            "Y_px": f"{iy:.1f}",
            "Radius_px": f"{radius:.1f}" if radius else "",
            "Diameter_px": f"{2 * radius:.1f}" if radius else "",
        })
        self._save_marked()
        self.redraw()

    def undo(self):
        rows = self.store.for_image(self.image_path.name)
        if rows:
            self.store.remove(rows[-1])
            self._save_marked()
            self.redraw()

    # ---- navigation ------------------------------------------------------- #
    def go(self, new_idx):
        if not 0 <= new_idx < len(self.images):
            messagebox.showinfo("End of folder",
                                "This is the last image." if new_idx >= len(self.images)
                                else "This is the first image.")
            return
        self.idx = new_idx
        self.load_image()

    def jump(self):
        n = simpledialog.askinteger("Go to image", f"Image number (1-{len(self.images)}):",
                                    parent=self.root, minvalue=1, maxvalue=len(self.images))
        if n:
            self.go(n - 1)

    def quit(self):
        if self.store.unsaved and not self.store.save():
            if not messagebox.askyesno("Unsaved marks",
                                       "Some marks could not be saved. Quit anyway and lose them?"):
                return
        self.root.destroy()


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Mark antibiotic disks on plate images.")
    parser.add_argument("folder", nargs="?", help="folder with the plate images")
    parser.add_argument("--out", help="CSV file to write (default: disk_annotations.csv "
                                      "inside the image folder)")
    parser.add_argument("--marked-dir", help="where to save the marked copies "
                                             "(default: a 'marked' folder inside the image folder)")
    parser.add_argument("--export-marked", action="store_true",
                        help="only rebuild every marked copy from the CSV, without the window")
    args = parser.parse_args()

    if args.export_marked:
        if not args.folder:
            parser.error("--export-marked needs the image folder")
        export_all(args)
        return

    root = tk.Tk()
    folder = args.folder
    if not folder:
        root.withdraw()
        folder = filedialog.askdirectory(title="Choose the folder with the plate images")
        if not folder:
            return
        root.deiconify()

    images = list_images(folder)
    if not images:
        messagebox.showerror("No images", f"No images found in:\n{folder}")
        return

    out = Path(args.out) if args.out else Path(folder) / "disk_annotations.csv"
    marked_dir = Path(args.marked_dir) if args.marked_dir else Path(folder) / "marked"
    store = AnnotationStore(out)
    MarkerApp(root, images, store, marked_dir)
    root.mainloop()


def export_all(args):
    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder / "disk_annotations.csv"
    marked_dir = Path(args.marked_dir) if args.marked_dir else folder / "marked"
    if not out.exists():
        sys.exit(f"No CSV found at {out}")
    store = AnnotationStore(out)
    written = 0
    for path in list_images(folder):
        rows = store.for_image(path.name)
        try:
            if save_marked_copy(path, open_image(path), rows, marked_dir):
                written += 1
        except Exception as exc:
            print(f"skipped {path.name}: {exc}")
    print(f"{written} marked image(s) saved to {marked_dir}")


if __name__ == "__main__":
    main()
