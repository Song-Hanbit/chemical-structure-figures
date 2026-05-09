---
name: chemical-structure-figures
description: Use when creating, editing, or reviewing figures, slides, diagrams, PPTX, SVG, or PNG assets that include chemical structures or molecular formula drawings. Requires finding or confirming enantiomeric SMILES first, rendering with RDKit on a transparent background, and preserving the RDKit-rendered geometry and stereochemical depiction when inserting or redrawing structures.
metadata:
  version: "0.1"
---

# Chemical Structure Figures

## Core rule

Do not draw chemical structures from memory or by visual approximation. Treat the RDKit rendering from a confirmed `enantiomeric SMILES` as the reference structure.

## Required workflow

1. Identify the exact molecule, salt/protonation state, stereochemistry, and intended label.
2. Find or confirm the `enantiomeric SMILES` before making the figure. If stereochemistry matters, do not use a non-isomeric SMILES as the drawing source.
3. Record the SMILES and its source in the working note, script input, figure metadata, or final response.
4. Render the SMILES with RDKit using a transparent background. If RDKit's drawing backend is blocked by system libraries, use the bundled fallback renderer, which still uses RDKit parsing, stereochemistry, and 2D coordinates.
5. Inspect the rendered output before insertion.
6. Prefer inserting the transparent RDKit-rendered PNG/SVG directly into the figure.
7. If the structure must be redrawn manually or converted to editable geometry, the final atom layout, bond directions, wedge/hash stereochemical marks, rotation, translation, and scale must match the RDKit rendering.
8. Before delivery, compare the final figure against the RDKit reference image.

## Rendering helper

Use the bundled script when possible:

```bash
python .agents/skills/chemical-structure-figures/scripts/render_structure.py \
  --smiles "ENANTIOMERIC_SMILES" \
  --out output.png \
  --size 1200x800
```

For SVG:

```bash
python .agents/skills/chemical-structure-figures/scripts/render_structure.py \
  --smiles "ENANTIOMERIC_SMILES" \
  --out output.svg \
  --size 1200x800
```

The script writes a transparent-background PNG or SVG and uses RDKit 2D coordinates. It first tries RDKit's native drawing backend, then automatically falls back to a lightweight renderer that uses RDKit-generated coordinates and wedge/dash bond directions. The fallback renderer requires `numpy` for coordinate/vector operations. By default, it uses `--bond-color-mode cpk`, which splits each bond at its midpoint and colors the two halves by endpoint CPK atom colors: carbon is black, and hydrogen follows the color of the atom to which it is bonded. Atom labels and formal-charge labels use the same anchor-atom color. Use `--bond-color-mode mono` only when a black-only structure is required. It must display heteroatom hydrogens in atom labels, e.g. `OH`, `HO`, `NH2`, or `H2N`, when RDKit reports them; visible atom-count numerals must be rendered as subscripts. Place hydrogen text on the side opposite the main heavy-atom bond across the horizontal 180-degree label baseline whenever the drawing geometry allows it. Formal charges must be drawn as separate nearby charge labels using circled signs, e.g. `⊕` or `⊖`; charges with magnitude above one place the magnitude before the circled sign, e.g. `2⊕`. The fallback renderer scores candidate charge-label positions around the charged atom and chooses the one that least overlaps atom labels, existing charge labels, canvas bounds, and bond segments. It also reserves a padded rounded label box around each visible atom label and clips bond endpoints to the box boundary with linear interpolation, so bonds do not intrude into text labels. A common Linux native-drawing failure is a missing `libXrender.so.1`; this does not block the fallback renderer as long as `rdkit.Chem`, `rdkit.Chem.rdDepictor`, and `numpy` are available.

Multiple bonds are rendered as a single-bond center line first, followed by auxiliary line(s):

- Kekulized/ring double bonds: add the second line toward the preserved aromatic ring centroid when available; otherwise use the ring centroid.
- Other double bonds: add the second line only on the stable default side of the center line.
- Triple bonds: draw the center line, add the double-bond-side auxiliary line, then add the remaining auxiliary line on the opposite side.
- Non-ring multiple bonds with any visually open endpoint, including cases where atom labels cut off one or both endpoints: draw equal-length parallel offset lines instead of the center-line plus auxiliary-line system. Double bonds use two equal-length offset lines and triple bonds use three equal-length offset lines. If the opposite endpoint is connected to another bond, extend each offset line to the intersection with the adjacent bond segment line and draw a join circle at each intersection to avoid visible gaps. Ring multiple bonds, including heteroatom ring bonds, must stay in the center-line plus auxiliary-line system.

Do not render multiple bonds as one thick line. Each visible line segment must be clipped against atom-label boxes, and each multiple-bond line set must first be aligned to the shared shortest visible interval. Auxiliary line segments for connected multiple bonds are then clipped inside an equilateral triangle whose base is the shared visible center bond segment, so auxiliary lines are slightly shorter than the center line. Bond strokes use butt caps; round-looking junctions are produced by adding separate circles at center-line bond junctions, not by using round caps on every line segment. When the broad end of a wedge bond is connected to another bond and is not clipped by an atom label, solve intersections between the two wedge-side lines and the adjacent bond segment lines. A wedge broad end with no visible connected segment remains the original triangle, one visible connected segment becomes a tip-and-two-intersections triangle against the adjacent segment edge line offset by half the bond width away from the wedge tip, and two or more visible connected segments become a four-point wedge polygon without a circular join marker at the broad end. Hashed wedge bonds are drawn as a set of mitered trapezoids that fill a virtual wedge instead of simple dash strokes.

For fitting chemical structures into other figures, the fallback renderer supports explicit drawing controls:

```bash
python .agents/skills/chemical-structure-figures/scripts/render_structure.py \
  --smiles "ENANTIOMERIC_SMILES" \
  --out output.png \
  --size 700x420 \
  --label-font-size 26 \
  --bond-width 2.2 \
  --structure-scale 0.82 \
  --multi-bond-spacing 3.0 \
  --bond-color-mode cpk \
  --fallback only
```

- `--label-font-size`: visible atom/substituent label font size in px.
- `--bond-width`: bond stroke width in px. Double/triple bonds are still drawn as a center line plus separate auxiliary line segment(s), not as one thick line.
- `--structure-scale`: molecule geometry scale after automatic fitting to the canvas. Use this to fit the structure inside diagrams without changing the canvas size.
- `--multi-bond-spacing`: center-line spacing for double/triple bonds as a multiple of `--bond-width`.
- `--bond-color-mode`: `cpk` splits bonds into endpoint-colored halves; `mono` renders black-only bonds and labels.

If any drawing-control option is provided while `--fallback auto` is used, the script automatically uses the fallback renderer so the requested style is actually applied. Because `--bond-color-mode cpk` is the default, ordinary `--fallback auto` renders through the fallback renderer unless `--bond-color-mode mono` is explicitly selected. Do not use `--fallback off` with drawing-control options.

The script also validates and normalizes the input:

- parses and sanitizes the input SMILES with RDKit
- writes canonical isomeric SMILES
- calculates molecular formula, exact mass, formal charge, atom counts, and chiral centers
- fails on possible but undefined chiral centers unless `--allow-undefined-stereo` is set
- optionally fails on formula or charge mismatch with `--expected-formula` and `--expected-charge`
- writes sidecar metadata as `OUT.metadata.json` by default

Example with validation:

```bash
python .agents/skills/chemical-structure-figures/scripts/render_structure.py \
  --name "EQL-7P" \
  --smiles "ENANTIOMERIC_SMILES" \
  --out EQL-7P.png \
  --expected-formula C15H15O6P \
  --expected-charge 0 \
  --source "PubChem CID 91469 modified at 7-OH"
```

Fallback controls:

```bash
# Force fallback drawing even if RDKit native drawing works
python .agents/skills/chemical-structure-figures/scripts/render_structure.py \
  --smiles "ENANTIOMERIC_SMILES" \
  --out output.svg \
  --fallback only
```

If both RDKit native drawing and fallback rendering fail, stop and report the failure rather than drawing the structure from memory.

## Figure integration rules

- For PPTX figures, insert the RDKit-rendered transparent PNG unless the user explicitly requires editable chemistry geometry.
- For SVG figures, either embed the RDKit/fallback SVG as the molecular structure group or place a transparent PNG generated from the same SMILES.
- Do not rotate individual rings, bonds, atom labels, or substituents independently after rendering.
- Whole-molecule rotation, movement, and scaling are allowed only if the molecule remains geometrically identical to the RDKit reference.
- Do not simplify away stereochemical marks.
- Do not omit hydrogens from visible heteroatom labels when they are required by the SMILES valence/protonation state.
- Do not append formal charge text directly to atom labels. Draw charge as a separate nearby `⊕`/`⊖` label, with magnitude prefix for charges of 2 or greater.
- Do not mirror the molecule unless the target enantiomer is intentionally changed and a new enantiomeric SMILES is confirmed.

## Acceptance checklist

- Confirmed `enantiomeric SMILES` is available.
- Metadata JSON exists or validation output was recorded, including canonical isomeric SMILES, molecular formula, formal charge, and chiral-center status.
- RDKit native or RDKit-coordinate fallback render was generated and inspected.
- Background is transparent when used in composite figures.
- Visible heteroatoms show required hydrogens, such as `OH`/`HO` for neutral hydroxyl groups and `NH2`/`H2N` with `2` rendered as subscript, with hydrogen text placed opposite the main heavy-atom bond where possible.
- Formal charges are visible as separate circled charge labels, such as `⊖` near a deprotonated oxygen or `2⊕` near a divalent cation.
- Bonds involving non-carbon atoms are split into endpoint CPK colors; carbon is black and hydrogen follows its bonded atom's color.
- Bond lines do not overlap visible atom labels; the fallback renderer clips them against padded rounded label boxes.
- Wedge/hash stereochemical bonds follow the connected-end rules above: wedge broad ends are extended only when connected, and hashed wedges are filled by mitered trapezoids inside a virtual wedge.
- If the structure is resized for insertion into a figure, use `--label-font-size`, `--bond-width`, `--structure-scale`, and, if needed, `--multi-bond-spacing`; do not manually distort individual atoms or bonds.
- Final figure matches the RDKit render in stereochemistry and relative geometry.
- Any manual redraw is justified by output-format requirements and was compared against the RDKit reference.
