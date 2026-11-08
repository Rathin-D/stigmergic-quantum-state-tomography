"""Build the print concept figure. Run python paper/figures/make_fig1.py."""

import html
import os
from pathlib import Path
import re
import shutil
from string import Template
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

# EDIT HERE. The SVG source holds the panel layout.
FIGURES = Path(__file__).resolve().parent
SWARM_SLIDE = FIGURES / "assets" / "shapes.html"
SOURCE = FIGURES / "fig1.svg"
WIDTH_IN = 7.0
HEIGHT_IN = 165 / 96
PREVIEW_DPI = 300
TEXT_SIZE = "9.4px"
HEADING_SIZE = "11.7px"
SMALL_SIZE = "8.4px"
PHASE_Y = (59, 125)
GHOSTSCRIPT = "gs"
CHROME_CHANNEL = "chrome"
BUNDLED_NODE = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
NODE = shutil.which("node") or str(BUNDLED_NODE / "bin/node")
PLAYWRIGHT = os.environ.get("PLAYWRIGHT_MODULE", str(BUNDLED_NODE / "node_modules/playwright")
                            if (BUNDLED_NODE / "node_modules/playwright").exists() else "playwright")
INK = "#222222"
BLUE = "#22396A"
MID_BLUE = "#5B7BAE"
LIGHT_BLUE = "#A9BCDB"
BRICK = "#C8553D"
SAGE = "#6A994E"
RULE = "#D4D9E0"
QUANTUM_NODES = 13
NODE_RADIUS = 2.25
LOCAL_WINDOWS = ((20, 65, MID_BLUE), (58, 104, BRICK), (97, 144, SAGE))
STRETCHES = ((244, 297), (286, 339), (328, 381), (370, 423))
LABELS = {
    "alt": "Local measurement windows, shared-chain updates and diagnostic scores.",
    "aTitle": "Measurement windows",
    "bTitle": "Shared-state updates",
    "even": "Even",
    "odd": "Odd",
    "boundary": "Boundary contraction",
    "cTitle": "Reconstruction scores",
    "training": "Training windows",
    "validation": "Larger held-out windows",
    "trainLoss": "Training loss",
    "testError": "Held-out error",
}
DIAGNOSTIC_WINDOWS = ((480, 539, 62, MID_BLUE), (480, 574, 117, SAGE))

PRINT_PDF = r"""
const {chromium} = require(process.argv[1]);
const [channel, input, output, width, height] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({channel});
  try {
    const page = await browser.newPage();
    await page.setContent(require("fs").readFileSync(input, "utf8"));
    await page.pdf({path: output, width, height, printBackground: true, preferCSSPageSize: true});
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exit(1); });
"""


def slide_svg(slide, label):
    match = re.search(rf'<svg aria-label="{re.escape(label)}"[^>]*>.*?</svg>', slide, re.S)
    return ElementTree.fromstring(match.group())


def chain_positions(source, count):
    # Use the presentation's bead spacing and lens geometry as vector inputs.
    beads = [float(node.attrib["cx"]) for node in source]
    selected = [beads[round(i * (len(beads) - 1) / (count - 1))] for i in range(count)]
    return [(x - beads[0]) / (beads[-1] - beads[0]) for x in selected]


def chain_nodes(positions, left, right, y):
    beads = "".join(f'<circle cx="{left + x * (right - left):.2f}" cy="{y}" '
                    f'r="{NODE_RADIUS}" fill="{BLUE}"/>' for x in positions)
    return f'<path d="M{left} {y}H{right}" stroke="{LIGHT_BLUE}" stroke-width="1.1"/>{beads}'


def local_panels(positions, lens):
    # a. The slide's magnifiers point back to the measurement windows.
    windows, lenses = [], []
    circle, handle = list(lens)[:2]
    cx, cy = (float(circle.attrib[key]) for key in ("cx", "cy"))
    radius = circle.attrib["r"]
    path = handle.attrib["d"]
    for index, (left, right, color) in enumerate(LOCAL_WINDOWS):
        middle = (left + right) / 2
        top = 48 + index * 5
        windows.append(f'<rect x="{left}" y="{top}" width="{right-left}" height="26" rx="5" '
                       f'fill="{color}" fill-opacity="0.10" stroke="{color}" stroke-width="1"/>')
        lenses.append(f'<path d="M{middle} {top+26}V108" stroke="{color}" stroke-width="0.7" stroke-dasharray="2 2"/>'
                      f'<g transform="translate({middle} 121) scale(.17) translate({-cx} {-cy})">'
                      f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{color}" fill-opacity="0.10" '
                      f'stroke="{color}" stroke-width="7"/><path d="{path}" fill="none" stroke="{color}" '
                      'stroke-width="9" stroke-linecap="round"/></g>')
    return chain_nodes(positions, 15, 169, 64), "".join(windows), "".join(lenses)


def phase(positions, parity, y):
    # b. Alternate active stretches across two renderings of the same shared chain.
    spans = [f'<rect x="239" y="{y-10}" width="201" height="21" rx="10" fill="url(#chain-glow)" '
             f'stroke="{LIGHT_BLUE}" stroke-width="0.65"/>']
    for index, (left, right) in enumerate(STRETCHES):
        if index % 2 != parity:
            continue
        top = y - 17 if parity == 0 else y + 16
        spans.append(f'<rect x="{left}" y="{top}" width="{right-left}" height="5" rx="2.5" '
                     f'fill="{BRICK}"/>')
        middle = (left + right) / 2
        start, end = (top + 5, y - 3) if top < y else (top, y + 3)
        spans.append(f'<path d="M{middle} {start}V{end}" stroke="{BRICK}" stroke-width="0.75"/>')
    return "".join(spans) + chain_nodes(positions, 245, 434, y)


def diagnostic_windows(positions):
    rows = []
    for left, right, y, color in DIAGNOSTIC_WINDOWS:
        rows.append(f'<rect x="{left}" y="{y-9}" width="{right-left}" height="18" rx="4" '
                    f'fill="{color}" fill-opacity="0.10" stroke="{color}" stroke-width="0.85"/>')
        rows.append(chain_nodes(positions, 484, 572, y))
    return "".join(rows)


def main():
    slide = SWARM_SLIDE.read_text()
    beads = slide_svg(slide, "A chain of qubits")
    lens = slide_svg(slide, "Agents, each looking at a few neighbouring qubits")
    positions = chain_positions(beads, QUANTUM_NODES)
    local_chain, windows, lenses = local_panels(positions, lens)
    svg = Template(SOURCE.read_text()).substitute(
        {key: html.escape(text) for key, text in LABELS.items()},
        ink=INK, lightBlue=LIGHT_BLUE, rule=RULE,
        textSize=TEXT_SIZE, headingSize=HEADING_SIZE, smallSize=SMALL_SIZE,
        localChain=local_chain, localWindows=windows, localLenses=lenses,
        evenChain=phase(positions, 0, PHASE_Y[0]), oddChain=phase(positions, 1, PHASE_Y[1]),
        diagnosticWindows=diagnostic_windows(positions),
    )
    width, height = f"{WIDTH_IN}in", f"{HEIGHT_IN}in"
    page = (f'<meta charset="utf-8"><style>@page{{size:{width} {height};margin:0}}'
            f'html,body{{margin:0}}svg{{display:block;width:{width};height:{height}}}</style>{svg}')
    with TemporaryDirectory() as directory:
        output = Path(directory)
        source = output / "concept.html"
        source.write_text(page)
        pdf, png = output / "fig1.pdf", output / "fig1.png"
        subprocess.run([NODE, "-e", PRINT_PDF, PLAYWRIGHT, CHROME_CHANNEL, str(source),
                        str(pdf), width, height], check=True)
        subprocess.run([GHOSTSCRIPT, "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m",
                        f"-r{PREVIEW_DPI}", f"-sOutputFile={png}", str(pdf)], check=True)
        shutil.copyfile(pdf, FIGURES / pdf.name)
        shutil.copyfile(png, FIGURES / png.name)


if __name__ == "__main__":
    main()
