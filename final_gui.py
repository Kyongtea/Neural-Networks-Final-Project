import math
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor

import torch

from quickdraw_models import MODELS, LiveModels

INK = "#242336"
MUTED = "#625e79"
SURFACE = "#f9f6ee"
WHITE = "#ffffff"
ACCENT = "#6b4ed9"
LILAC = "#eeeaff"
TINT = "#b5a5ff"
YELLOW = "#ffcf48"
PEACH = "#ff9983"
MINT = "#8de0b5"
BOARD_SIZE = 460


def font(size, bold=False):
    # Negative sizes keep type aligned with the canvas in pixels at different Tk scales.
    return ("Avenir Next", -size, "bold" if bold else "normal")


def rounded(canvas, x, y, w, h, color, radius=12, outline="", width=2):
    r = min(radius, w / 2, h / 2)
    right, bottom = x + w, y + h
    return canvas.create_polygon(
        x + r, y, right - r, y, right, y, right, y + r,
        right, bottom - r, right, bottom, right - r, bottom, x + r, bottom,
        x, bottom, x, bottom - r, x, y + r, x, y,
        smooth=True, fill=color, outline=outline, width=width,
    )


def draw_sun(canvas, x, y):
    for i in range(12):
        angle = i * math.pi / 6
        dx, dy = math.cos(angle), math.sin(angle)
        reach = 27 if i % 2 else 30
        canvas.create_line(x + dx * 22, y + dy * 22, x + dx * reach, y + dy * reach,
                           fill=INK, width=3, capstyle=tk.ROUND)
    canvas.create_oval(x - 18, y - 18, x + 18, y + 18, fill=YELLOW, outline=INK, width=2)
    for offset in (-6, 6):
        canvas.create_line(x + offset, y - 5, x + offset, y - 2, fill=INK, width=3, capstyle=tk.ROUND)
    canvas.create_arc(x - 8, y - 6, x + 8, y + 8, start=205, extent=130,
                      style=tk.ARC, outline=INK, width=2)


def draw_hint(parent, name, x, y):
    """Draw a small example in a 40 x 40 box, separate from the model input."""
    def line(*coords, curve=False):
        canvas.create_line(*coords, fill=INK, width=2, smooth=curve, capstyle=tk.ROUND, joinstyle=tk.ROUND)

    def shape(*coords, fill=YELLOW):
        canvas.create_polygon(*coords, outline=INK, width=2, fill=fill, joinstyle=tk.ROUND)

    def oval(x1, y1, x2, y2, fill=WHITE):
        canvas.create_oval(x1, y1, x2, y2, fill=fill, outline=INK, width=2)

    # Use local coordinates so the icons can be arranged independently of the cards.
    parent.create_text(x, y + 55, text=name, fill=INK, font=font(13))
    canvas = tk.Canvas(parent, width=42, height=42, bg=WHITE, highlightthickness=0)
    canvas.place(x=x - 20, y=y)
    if name == "Cat":
        shape(5, 23, 6, 5, 15, 12, 24, 12, 33, 4, 35, 23, 32, 30, 22, 34, 13, 33, 7, 29)
        line(14, 19, 14, 21)
        line(26, 19, 26, 21)
        line(17, 26, 20, 24, 23, 26)
        for a, b in [(1, 10), (39, 30)]:
            line(a, 22, b, 24)
            line(a, 29, b, 27)
    elif name == "Dog":
        oval(7, 7, 33, 35)
        for a, b, c in [(13, 1, 7), (27, 39, 33)]:
            shape(a, 8, c, 6, b, 19, c, 24, fill=TINT)
            line(a, 17, a, 19)
        oval(17, 23, 23, 26, INK)
        line(15, 29, 20, 32, 25, 29, curve=True)
    elif name == "Fish":
        shape(27, 21, 38, 12, 37, 30, fill=TINT)
        oval(2, 10, 30, 31, TINT)
        line(14, 11, 22, 21, 14, 30, curve=True)
        oval(8, 18, 10, 20, INK)
        oval(3, 3, 6, 6)
    elif name == "Tree":
        shape(18, 21, 22, 21, 24, 37, 16, 37)
        oval(5, 3, 35, 29, MINT)
        line(20, 31, 20, 15)
        line(14, 18, 20, 23, 26, 17)
    elif name == "House":
        shape(8, 17, 32, 17, 32, 36, 8, 36, fill=WHITE)
        shape(2, 19, 19, 3, 38, 19, fill=PEACH)
        shape(16, 36, 16, 25, 24, 25, 24, 36)
    elif name == "Bicycle":
        oval(1, 18, 16, 33)
        oval(24, 18, 39, 33)
        line(9, 26, 16, 14, 26, 14, 20, 26, 9, 26)
        line(20, 26, 14, 10)
        line(11, 10, 17, 10)
        line(32, 26, 25, 7, 30, 7)
    elif name == "Airplane":
        shape(2, 16, 38, 4, 27, 36, 17, 26, 12, 32, 12, 22, fill=TINT)
        line(12, 22, 31, 10, 17, 26)
    elif name == "Chair":
        shape(6, 4, 25, 4, 25, 17, 7, 17, fill=MINT)
        line(8, 17, 8, 36)
        line(25, 16, 25, 31)
        shape(8, 22, 25, 22, 34, 26, 15, 26, fill=MINT)
        line(15, 26, 15, 38)
        line(34, 26, 34, 37)
    elif name == "Clock":
        oval(3, 3, 37, 37)
        line(20, 9, 20, 20, 27, 24)
        oval(18, 18, 22, 22, YELLOW)
    elif name == "Umbrella":
        line(20, 2, 20, 37, 12, 37, 12, 32, curve=True)
        canvas.create_arc(2, 5, 38, 37, start=0, extent=180, fill=PEACH, outline=INK, width=2)
        line(12, 21, 13, 9, 20, 5, 27, 9, 28, 21, curve=True)


class DrawWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Doodle Oracle")
        self.root.configure(bg=SURFACE)
        self.root.resizable(False, False)
        self.model_name = tk.StringVar(value=next(iter(MODELS)))
        self.strokes = []
        self.active = None
        self.revision = 0
        self.generation = 0
        self.last_submitted = -1
        self.pending = None
        self.models = LiveModels()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.result_rows = []

        self.ui = tk.Canvas(root, width=944, height=664, bg=SURFACE, highlightthickness=0)
        self.ui.pack()
        draw_sun(self.ui, 55, 48)
        self.ui.create_line(228, 69, 278, 63, 329, 68, fill=YELLOW, width=6, smooth=True, capstyle=tk.ROUND)
        self.text(99, 46, "Doodle Oracle", 33, True)
        self.model_picker()

        self.card(24, 96, 500, 542, WHITE)
        self.text(46, 128, "Sketchpad", 21, True)
        undo = self.button(318, 110, 86, 36, self.undo, WHITE)
        undo.create_line(13, 15, 23, 15, 30, 21, 23, 26, 17, 26, smooth=True, width=2, fill=INK)
        undo.create_line(18, 10, 12, 15, 18, 20, width=2, fill=INK)
        undo.create_text(53, 18, text="Undo", font=font(14, True), fill=INK)
        clear = self.button(412, 110, 92, 36, self.clear, LILAC)
        clear.create_polygon(12, 20, 22, 10, 29, 17, 20, 26, 18, 26,
                             fill=WHITE, outline=INK, width=2)
        clear.create_line(17, 15, 24, 22, width=2, fill=INK)
        clear.create_line(18, 26, 30, 26, width=2, fill=INK)
        clear.create_text(59, 18, text="Clear", font=font(14, True), fill=INK)
        self.ui.create_line(25, 160, 523, 160, fill="#e4e2eb")
        self.board = tk.Canvas(self.ui, width=BOARD_SIZE, height=BOARD_SIZE, bg=WHITE,
                               cursor="crosshair", highlightthickness=0)
        self.board.place(x=44, y=166)
        self.board.bind("<ButtonPress-1>", self.start_stroke)
        self.board.bind("<B1-Motion>", self.extend_stroke)
        self.board.bind("<ButtonRelease-1>", self.end_stroke)
        for x in range(10, BOARD_SIZE, 22):
            for y in range(10, BOARD_SIZE, 22):
                self.board.create_oval(x - 1, y - 1, x + 1, y + 1, fill="#dfdfea", outline="")

        self.card(546, 96, 372, 282, LILAC)
        self.text(570, 130, "Live guesses", 22, True)
        self.light = self.ui.create_oval(817, 125, 827, 135, outline=INK, fill=YELLOW)
        self.state = self.text(836, 130, "Loading", 13, True)
        self.status = self.text(570, 161, "Loading model…", 14, color=MUTED)
        for i in range(3):
            y = 201 + 60 * i
            name = self.text(570, y, "", 17, True)
            score = self.text(894, y, "", 16, True, anchor="e")
            rounded(self.ui, 570, y + 17, 324, 10, "#d8d1f4")
            self.result_rows.append((name, score))

        self.card(546, 398, 372, 240, WHITE)
        self.text(570, 433, "Try drawing", 21, True)
        for i, name in enumerate(("Cat", "Dog", "Fish", "Tree", "House",
                                  "Bicycle", "Airplane", "Chair", "Clock", "Umbrella")):
            draw_hint(self.ui, name, 594 + 69 * (i % 5), 463 + 86 * (i // 5))

        for key in ("Command", "Control"):
            root.bind(f"<{key}-k>", self.clear)
            root.bind(f"<{key}-z>", self.undo)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.blank_board()
        self.show_guesses([])
        self.tick()

    def text(self, x, y, text, size, bold=False, color=INK, anchor="w"):
        return self.ui.create_text(x, y, text=text, font=font(size, bold), fill=color, anchor=anchor)

    def card(self, x, y, w, h, color):
        rounded(self.ui, x + 3, y + 4, w, h, INK, 22)
        rounded(self.ui, x, y, w, h, color, 22, INK)

    def button(self, x, y, w, h, command, color, bg=WHITE):
        button = tk.Canvas(self.ui, width=w, height=h, bg=bg, cursor="hand2",
                           takefocus=True, highlightthickness=0)
        button.place(x=x, y=y)
        box = rounded(button, 1, 1, w - 2, h - 2, color, 11, INK if bg == SURFACE else "", 1.5)
        button.bind("<Enter>", lambda e: button.itemconfigure(box, fill=YELLOW))
        button.bind("<Leave>", lambda e: button.itemconfigure(box, fill=color))
        button.bind("<FocusIn>", lambda e: button.itemconfigure(box, outline=ACCENT))
        button.bind("<FocusOut>", lambda e: button.itemconfigure(box, outline=INK if bg == SURFACE else ""))
        button.bind("<ButtonRelease-1>", lambda e: command() if 0 <= e.x < w and 0 <= e.y < h else None)
        button.bind("<Return>", lambda e: command())
        button.bind("<space>", lambda e: command())
        return button

    def model_picker(self):
        menu = tk.Menu(self.root, tearoff=False)
        for name in MODELS:
            menu.add_radiobutton(label=name, value=name, variable=self.model_name, command=self.select_model)

        def open_menu():
            menu.tk_popup(picker.winfo_rootx(), picker.winfo_rooty() + picker.winfo_height())

        picker = self.button(546, 23, 372, 50, open_menu, WHITE, SURFACE)
        picker.create_polygon(16, 21, 27, 15, 38, 21, 27, 27, fill=TINT, outline=INK, width=2)
        picker.create_line(16, 27, 27, 33, 38, 27, fill=INK, width=2)
        picker.create_line(339, 22, 345, 28, 351, 22, fill=INK, width=2)
        self.picker = picker
        self.model_label = picker.create_text(47, 25, text=self.model_name.get(), anchor="w",
                                              font=font(13, True), fill=INK)

    def blank_board(self):
        board = self.board
        # The pencil and the dot grid are only canvas decorations. Inference uses self.strokes.
        board.create_line(175, 232, 219, 200, 245, 198, 212, 242, 257, 219, 279, 224,
                          smooth=True, width=3, fill=INK, capstyle=tk.ROUND, tags="placeholder")
        board.create_polygon(218, 210, 224, 187, 267, 144, 284, 161, 241, 204,
                             fill=YELLOW, outline=INK, width=3, tags="placeholder")
        board.create_polygon(218, 210, 224, 187, 241, 204, fill="#ffe6bf", outline=INK,
                             width=3, tags="placeholder")
        board.create_polygon(218, 210, 220, 200, 228, 208, fill=INK, tags="placeholder")
        board.create_polygon(258, 153, 269, 142, 286, 159, 275, 170, fill=PEACH, outline=INK,
                             width=3, tags="placeholder")
        board.create_line(232, 194, 262, 164, fill=INK, width=2, tags="placeholder")
        for x, y, r in ((203, 167, 10), (280, 195, 6), (218, 146, 4)):
            board.create_polygon(x, y-r, x+2, y-2, x+r, y, x+2, y+2, x, y+r, x-2, y+2, x-r, y, x-2, y-2,
                                 fill=TINT, outline=INK, width=1.5, tags="placeholder")
        board.create_text(230, 268, text="Draw here", fill=INK, font=font(24, True), tags="placeholder")
        board.create_text(230, 297, text="I'll guess as you sketch.", fill=MUTED, font=font(16),
                          tags="placeholder")

    def canvas_point(self, event):
        return (min(BOARD_SIZE, max(0, event.x)), min(BOARD_SIZE, max(0, event.y)))

    def start_stroke(self, event):
        self.board.delete("placeholder")
        x, y = self.canvas_point(event)
        self.active = [(x, y)]
        self.strokes.append(self.active)
        self.board.create_oval(x - 2, y - 2, x + 2, y + 2, fill=INK, outline="",
                               tags=("ink", f"stroke_{len(self.strokes)}"))
        self.revision += 1

    def extend_stroke(self, event, minimum=2):
        if self.active is None:
            return
        point = self.canvas_point(event)
        previous = self.active[-1]
        if math.dist(previous, point) < minimum:
            return
        self.active.append(point)
        self.board.create_line(*previous, *point, fill=INK, width=4, capstyle=tk.ROUND,
                               tags=("ink", f"stroke_{len(self.strokes)}"))
        self.revision += 1

    def end_stroke(self, event):
        self.extend_stroke(event, minimum=1)
        self.active = None

    def select_model(self, event=None):
        self.picker.itemconfigure(self.model_label, text=self.model_name.get())
        self.refresh("Loading", "Switching model…")

    def undo(self, event=None):
        if self.strokes:
            self.board.delete(f"stroke_{len(self.strokes)}")
            self.strokes.pop()
            self.refresh()

    def clear(self, event=None):
        if self.strokes:
            self.board.delete("ink")
            self.strokes.clear()
            self.refresh()

    def refresh(self, state="Updating", message="Checking the sketch…"):
        # Discard results computed before a model change, undo or clear.
        self.generation += 1
        self.revision += 1
        self.active = None
        if not self.strokes:
            self.board.delete("placeholder")
            self.blank_board()
        self.show_guesses([])
        self.set_status(state, message, YELLOW)

    def set_status(self, state, message, color):
        self.ui.itemconfigure(self.light, fill=color)
        self.ui.itemconfigure(self.state, text=state)
        self.ui.itemconfigure(self.status, text=message)

    def show_guesses(self, guesses):
        self.ui.delete("score")
        for i, (label, score) in enumerate(self.result_rows):
            if i < len(guesses):
                name, confidence = guesses[i]
                self.ui.itemconfigure(label, text=name, fill=INK)
                self.ui.itemconfigure(score, text=f"{confidence:.0%}", fill=INK)
                if confidence > 0:
                    bar = rounded(self.ui, 570, 218 + 60 * i, 324 * confidence, 10,
                                  ACCENT if i == 0 else "#9787dd")
                    self.ui.addtag_withtag("score", bar)
            else:
                self.ui.itemconfigure(label, text=("Top guess", "Second guess", "Third guess")[i], fill=MUTED)
                self.ui.itemconfigure(score, text="—", fill=MUTED)

    def tick(self):
        if self.pending is not None and self.pending.done():
            try:
                result = self.pending.result()
            except Exception as error:
                if self.pending_generation == self.generation:
                    self.show_guesses([])
                    self.set_status("Error", "Model unavailable. Try another model.", PEACH)
                    print(f"Couldn’t run this model. {error}")
            else:
                if self.pending_generation == self.generation:
                    self.show_guesses(result)
                    if result:
                        self.set_status("Live", "Scores across the 10 drawing categories.", MINT)
                    else:
                        self.set_status("Ready", "Start drawing to see the top three guesses.", MINT)
            self.pending = None

        # Keep at most one request in flight. The next request sees the newest ink.
        if self.pending is None and self.last_submitted != self.revision:
            self.last_submitted = self.revision
            self.pending_generation = self.generation
            self.pending = self.worker.submit(self.models.guess, self.model_name.get(),
                                              tuple(tuple(stroke) for stroke in self.strokes))
        self.timer = self.root.after(65, self.tick)

    def close(self):
        self.root.after_cancel(self.timer)
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    torch.set_num_threads(2)
    root = tk.Tk()
    DrawWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
