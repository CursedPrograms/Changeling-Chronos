"""Inoculant for the Changelings: save a result with Inoculant's poison (an almost invisible cloak on the
faces, against face swaps and face recognition) and cure pictures as they're opened. Runs Inoculant's own
command line (github.com/CursedPrograms/Inoculant), hidden. The same file is in every Changeling; the
settings are shared between them (%APPDATA%/Changeling/inoculant.json).

    self.inoc = InoculantBridge(self.root, say)     # say(text): show a status line
    self.inoc.button(side)                          # "Inoculant: poison / cure..." opens the settings
    image = read_rgb(self.inoc.incoming(path))      # cured first when "Cure poison when I open a photo" is on
    self.inoc.write(path, lambda p: write_rgb(p, image))   # poisoned when "Save with poison" is on
"""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import tkinter as tk

try:  # the Changeling apps use CustomTkinter; the Studio is plain Tk, so the settings window works in both
    import customtkinter as ctk
except ImportError:
    ctk = None

DEFAULTS = {"poison": False, "cure": False, "strength": 4.0, "steps": 40, "texture": 0.6, "colour": 0.5,
            "robustness": 0.5, "jpeg": 75, "blur": 0.0, "shrink": 100}
SLIDERS = [  # key, label, from, to, steps, format
    ("strength", "Poison strength", 1, 16, 30, "{:.1f}"),
    ("steps", "Poison steps", 5, 200, 39, "{:.0f}"),
    ("texture", "Hide in texture", 0, 1, 20, "{:.2f}"),
    ("colour", "Colour shift", 0, 1, 20, "{:.2f}"),
    ("robustness", "Survives editing", 0, 1, 20, "{:.2f}"),
    ("jpeg", "Cure: JPEG quality", 10, 100, 90, "{:.0f}"),
    ("blur", "Cure: blur", 0, 5, 10, "{:.1f}"),
    ("shrink", "Cure: shrink to %", 10, 100, 18, "{:.0f}"),
]


def find_cli():
    """inoculant-cli's path, or None when Inoculant isn't installed."""
    exe = "inoculant-cli.exe" if os.name == "nt" else "inoculant-cli"
    spots = [os.environ.get("INOCULANT_CLI", "")]
    if os.environ.get("LOCALAPPDATA"):
        spots.append(os.path.join(os.environ["LOCALAPPDATA"], "Programs", "Inoculant", exe))
    here = os.path.dirname(os.path.abspath(__file__))
    spots += [os.path.join(here, "..", "Inoculant", exe), os.path.join(here, "..", "..", "Inoculant", "dist", "Inoculant", exe),
              r"D:\cc\Inoculant\dist\Inoculant\inoculant-cli.exe", shutil.which("inoculant-cli") or ""]
    return next((os.path.abspath(p) for p in spots if p and os.path.isfile(p)), None)


def _run(args, timeout=900):
    cli = find_cli()
    if not cli:
        raise RuntimeError("Inoculant isn't installed (github.com/CursedPrograms/Inoculant)")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    r = subprocess.run([cli, *map(str, args)], capture_output=True, text=True, timeout=timeout,
                       cwd=os.path.dirname(cli), creationflags=flags)
    if r.returncode != 0:
        raise RuntimeError(((r.stderr or r.stdout).strip().splitlines() or ["Inoculant failed"])[-1])
    return r.stdout.strip()


def _settings_file():
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "Changeling", "inoculant.json")


class InoculantBridge:
    def __init__(self, root, say):
        self.root, self._say = root, say
        self.s = dict(DEFAULTS)
        try:
            with open(_settings_file(), encoding="utf-8") as f:
                self.s.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
        except (OSError, ValueError):
            pass
        self.window = None
        # status lines from the worker thread wait here; the window's own thread shows them
        # (Tk may only be touched from the thread that runs it)
        self._pending = []
        self._lock = threading.Lock()
        self.root.after(150, self._poll)

    def say(self, text):
        with self._lock:
            self._pending.append(text)

    def _poll(self):
        with self._lock:
            pending, self._pending = self._pending, []
        for text in pending:
            self._say(text)
        try:
            self.root.after(150, self._poll)
        except Exception:  # the window has closed
            pass

    def _store(self):
        try:
            os.makedirs(os.path.dirname(_settings_file()), exist_ok=True)
            with open(_settings_file(), "w", encoding="utf-8") as f:
                json.dump(self.s, f, indent=1)
        except OSError:
            pass

    # ---- the button and its settings window ----
    def button(self, parent):
        if ctk is None:
            b = tk.Button(parent, text="Inoculant: poison / cure...", command=self.show)
            b.pack(fill="x", padx=12, pady=(8, 0))
            return b
        b = ctk.CTkButton(parent, text="Inoculant: poison / cure...", fg_color="transparent", border_width=1,
                          command=self.show)
        b.pack(fill="x", padx=12, pady=(8, 0))
        return b

    def show(self):
        if self.window is not None and self.window.winfo_exists():
            self.window.lift()
            return
        if ctk is None:
            return self._show_tk()
        top = self.window = ctk.CTkToplevel(self.root)
        top.title("Inoculant")
        top.geometry("380x560")
        ctk.CTkLabel(top, text="Inoculant", font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w", padx=16, pady=(14, 0))
        ctk.CTkLabel(top, text="An almost invisible cloak on the faces in a picture, against face swaps and face "
                               "recognition; and the antidote for pictures coming in.",
                     text_color="gray60", wraplength=340, justify="left").pack(anchor="w", padx=16)
        if not find_cli():
            ctk.CTkLabel(top, text="Inoculant isn't installed: get it from github.com/CursedPrograms/Inoculant.",
                         text_color="#ffb35c", wraplength=340, justify="left").pack(anchor="w", padx=16, pady=(6, 0))
        for key, text in [("poison", "Save with poison"), ("cure", "Cure poison when I open a photo")]:
            var = ctk.BooleanVar(value=self.s[key])
            ctk.CTkSwitch(top, text=text, variable=var,
                          command=lambda k=key, v=var: (self.s.__setitem__(k, v.get()), self._store())
                          ).pack(anchor="w", padx=16, pady=(10, 0))
        for key, label, lo, hi, n, fmt in SLIDERS:
            row = ctk.CTkFrame(top, fg_color="transparent")
            row.pack(fill="x", padx=16, pady=(8, 0))
            value = ctk.CTkLabel(row, text=fmt.format(self.s[key]), width=48, anchor="e")
            ctk.CTkLabel(row, text=label, anchor="w").pack(side="left")
            value.pack(side="right")
            s = ctk.CTkSlider(top, from_=lo, to=hi, number_of_steps=n)
            s.set(self.s[key])

            def moved(v, key=key, fmt=fmt, value=value):
                self.s[key] = int(round(v)) if key in ("steps", "jpeg", "shrink") else round(float(v), 2)
                value.configure(text=fmt.format(self.s[key]))
                self._store()
            s.configure(command=moved)
            s.pack(fill="x", padx=16)
        top.after(100, top.lift)

    def _show_tk(self):
        """The same settings window in plain Tk (the Studio), in the Changeling greys."""
        bg, fg, dim = "#242424", "#e6e6e6", "#9a9a9a"
        top = self.window = tk.Toplevel(self.root, bg=bg)
        top.title("Inoculant")
        top.geometry("380x600")
        tk.Label(top, text="Inoculant", bg=bg, fg=fg, font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 0))
        tk.Label(top, text="An almost invisible cloak on the faces in a picture, against face swaps and face "
                           "recognition; and the antidote for pictures coming in.",
                 bg=bg, fg=dim, wraplength=340, justify="left").pack(anchor="w", padx=16)
        if not find_cli():
            tk.Label(top, text="Inoculant isn't installed: get it from github.com/CursedPrograms/Inoculant.",
                     bg=bg, fg="#ffb35c", wraplength=340, justify="left").pack(anchor="w", padx=16, pady=(6, 0))
        for key, text in [("poison", "Save with poison"), ("cure", "Cure poison when I open a photo")]:
            var = tk.BooleanVar(value=self.s[key])
            tk.Checkbutton(top, text=text, variable=var, bg=bg, fg=fg, selectcolor="#2b2b2b", activebackground=bg,
                           activeforeground=fg, command=lambda k=key, v=var: (self.s.__setitem__(k, v.get()), self._store())
                           ).pack(anchor="w", padx=12, pady=(8, 0))
        for key, label, lo, hi, n, fmt in SLIDERS:
            step = (hi - lo) / n
            s = tk.Scale(top, from_=lo, to=hi, resolution=step, orient="horizontal", label=label, bg=bg, fg=fg,
                         troughcolor="#2b2b2b", highlightthickness=0, activebackground="#e0408a",
                         command=lambda v, key=key: (self.s.__setitem__(key, int(round(float(v))) if key in ("steps", "jpeg", "shrink")
                                                                          else round(float(v), 2)), self._store()))
            s.set(self.s[key])
            s.pack(fill="x", padx=16, pady=(4, 0))
        top.after(100, top.lift)

    # ---- in and out ----
    def incoming(self, path):
        """The path to read: a cured copy when "Cure poison" is on, else `path` itself."""
        if not self.s["cure"] or not path:
            return path
        fd, out = tempfile.mkstemp(suffix=".png", prefix="changeling-cured-")
        os.close(fd)
        try:
            try:
                verdict = _run(["inspect", path], timeout=300).splitlines()[-1]
            except Exception as exc:  # the inspection is advice; the cure still runs
                verdict = f"(not inspected: {exc})"
            args = ["purify", path, out, "--jpeg", self.s["jpeg"]]
            if self.s["blur"] > 0:
                args += ["--blur", self.s["blur"]]
            if self.s["shrink"] < 100:
                args += ["--resize", self.s["shrink"]]
            _run(args, timeout=300)
            self.say(f"Cured {os.path.basename(path)}. {verdict}")
            return out
        except Exception as exc:
            self.say(f"Couldn't cure it ({exc}); opened as it is.")
            return path

    def write(self, path, writer):
        """Save through writer(p) -> bool; with "Save with poison" on, the picture goes to a temporary PNG
        and Inoculant writes the protected one to `path` in the background."""
        if not self.s["poison"]:
            return writer(path)
        fd, tmp = tempfile.mkstemp(suffix=".png", prefix="changeling-clean-")
        os.close(fd)
        if not writer(tmp):
            return False
        s = dict(self.s)
        self.say("Poisoning with Inoculant... (a minute or so)")

        def work():
            try:
                report = _run(["protect", tmp, path, "--strength", s["strength"], "--steps", s["steps"],
                               "--texture", s["texture"], "--colour", s["colour"], "--robustness", s["robustness"]])
                lines = [l for l in report.splitlines() if "step(s)" in l or l.startswith("face")]
                self.say(f"Saved with poison: {os.path.basename(path)}. " + " ".join(lines))
            except Exception as exc:
                self.say(f"Inoculant failed: {exc}")
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        threading.Thread(target=work, daemon=True).start()
        return True
