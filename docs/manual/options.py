"""
Writes options.tex, the option tables of the manual, from the tools themselves.
Run it from the top folder of the repository after an option has changed:

    python docs/manual/options.py
"""
import argparse
import importlib
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYMBOLS = {"⁻¹": "$^{-1}$", "10⁻": "$10^{-}$", "²": "$^2$", "³": "$^3$", "≥": "$\\ge$", "×": "$\\times$",
           "·": "$\\cdot$", "Ω": "$\\Omega$", "α": "$\\alpha$", "γ": "$\\gamma$", "ξ": "$\\xi$", "π": "$\\pi$",
           "Å": "\\AA{}", "°": "$^\\circ$", " — ": ": ", "...": "\\dots{}"}


class Found(Exception):
    pass


def parser_of(command, target):
    """The argparse parser that a command builds, without running the command."""
    def stop(self, *_, **__):
        raise Found(self)

    module, function = target.split(":")
    original, argparse.ArgumentParser.parse_args = argparse.ArgumentParser.parse_args, stop
    argv, sys.argv = sys.argv, [command]
    try:
        getattr(importlib.import_module(module), function)()
    except Found as found:
        return found.args[0]
    finally:
        argparse.ArgumentParser.parse_args, sys.argv = original, argv
    raise RuntimeError(f"{command} has no parser")


def tex(text):
    """Plain text of a help string as LaTeX; option names are set as code."""
    text = re.sub(r"([_&%#$])", r"\\\1", text).replace("^", "\\^{}").replace("~", "\\textasciitilde{}")
    text = re.sub(r"(?<![\w-])(--\w+(?:\\_\w+)*)", r"\\texttt{\1}", text)
    for a, b in SYMBOLS.items():
        text = text.replace(a, b)
    return text


def same(a, b):
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def row(action):
    """One line of a table: option and its values, default, meaning."""
    n, metavar = action.nargs, action.metavar
    if isinstance(metavar, tuple):
        values = " ".join(metavar)
    else:
        values = " ".join([metavar or "N"] * n) if isinstance(n, int) and n else (metavar or "")
    if n in ("+", "*"):
        values += " ..."

    default = action.default
    if isinstance(default, (list, tuple)):
        default = " ".join(f"{x:g}" if isinstance(x, float) else str(x) for x in default)
    if action.required:
        shown = "\\emph{required}"
    elif default is None or default is False or default == "":
        shown = "off" if n == 0 else "--"
    else:
        shown = f"\\texttt{{{tex(str(default)).replace(chr(92) + '_', chr(92) + '_' + chr(92) + 'allowbreak ')}}}"

    text = re.sub(r"\s+", " ", action.help or "").replace("%%", "%").strip()
    noted = re.search(r"\(default:? ([^()]*)\)", text)
    if noted and shown[0] == "\\":          # the default has its own column; keep only what else is said
        words = noted[1].split(" ")
        k = next((k for k in range(len(words), 0, -1) if same(" ".join(words[:k]).rstrip(",;:°/"), str(default))), 0)
        if k:
            rest = " ".join(words[k:]).lstrip("=:,;— ")
            rest = f" ({rest})" if len(rest) > 5 else ""
            text = (text[:noted.start()].rstrip() + rest + text[noted.end():]).strip()
    text = tex(text)
    if text[-1:] not in tuple(".?!"):
        text += "."
    if action.choices and not all(str(c) in action.help for c in action.choices):
        text += " Choices: " + ", ".join(f"\\texttt{{{tex(str(c))}}}" for c in action.choices) + "."
    name = action.option_strings[0].replace("_", "\\_\\allowbreak ")
    values = f" \\textit{{{tex(values.strip())}}}" if values.strip() else ""
    return f"\\texttt{{{name}}}{values} & {shown} & {text} \\\\"


def main():
    sys.path.insert(0, str(ROOT / "src"))
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    out = ["% Written by options.py from the parsers of the tools. Do not edit by hand."]
    for command, target in sorted(scripts.items(), key=lambda s: (s[0] != "vasp-grace", s[0].replace("-", ""))):
        out.append(f"\\begin{{options}}{{{command}}}")
        out += [row(a) for a in parser_of(command, target)._actions if a.dest != "help"]
        out.append("\\end{options}")
    path = Path(__file__).with_name("options.tex")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}: {len(scripts)} commands, {sum(' & ' in l for l in out)} options")


if __name__ == "__main__":
    main()
