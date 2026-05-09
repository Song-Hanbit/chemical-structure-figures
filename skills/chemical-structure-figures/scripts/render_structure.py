#!/usr/bin/env python3
"""Render a molecule from an enantiomeric SMILES using RDKit.

Outputs transparent PNG or SVG. The rendered file should be treated as the
reference geometry for proposal figures.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

Point = tuple[float, float]
RoundedRect = tuple[float, float, float, float, float]
AtomRing = tuple[int, ...]
JoinCircle = tuple[Point, float, str]
DEFAULT_STRUCTURE_SCALE = 1.0
DEFAULT_MULTI_BOND_SPACING = 2.7
BLACK_HEX = "#111111"
BLACK_RGBA = (17, 17, 17, 255)
CPK_COLORS = {
    "H": BLACK_HEX,
    "C": BLACK_HEX,
    "B": "#FFB5B5",
    "N": "#3050F8",
    "O": "#FF0D0D",
    "F": "#90E050",
    "P": "#FF8000",
    "S": "#C8B400",
    "Cl": "#1FF01F",
    "Br": "#A62929",
    "I": "#940094",
    "Na": "#AB5CF2",
    "Mg": "#8AFF00",
    "K": "#8F40D4",
    "Ca": "#3DFF00",
    "Fe": "#E06633",
    "Zn": "#7D80B0",
}


def parse_size(value: str) -> tuple[int, int]:
    if "x" not in value.lower():
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT, e.g. 1200x800")
    left, right = value.lower().split("x", 1)
    try:
        width = int(left)
        height = int(right)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("size must contain integer dimensions") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("size dimensions must be positive")
    return width, height


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive number") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive number")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render an enantiomeric SMILES with RDKit using a transparent background."
    )
    parser.add_argument("--name", default="", help="Optional molecule name for metadata")
    parser.add_argument("--smiles", required=True, help="Enantiomeric SMILES to render")
    parser.add_argument("--out", required=True, help="Output .png or .svg path")
    parser.add_argument("--size", default="1200x800", type=parse_size, help="Canvas size, WIDTHxHEIGHT")
    parser.add_argument(
        "--label-font-size",
        type=positive_float,
        default=None,
        help="Visible atom/substituent label font size in px; default is auto",
    )
    parser.add_argument(
        "--bond-width",
        type=positive_float,
        default=None,
        help="Bond stroke width in px; multiple bonds remain separated",
    )
    parser.add_argument(
        "--structure-scale",
        type=positive_float,
        default=DEFAULT_STRUCTURE_SCALE,
        help="Scale molecule geometry within the canvas after auto fitting; default is 1.0",
    )
    parser.add_argument(
        "--multi-bond-spacing",
        type=positive_float,
        default=DEFAULT_MULTI_BOND_SPACING,
        help="Center-line spacing for double/triple bonds as a multiple of --bond-width",
    )
    parser.add_argument(
        "--bond-color-mode",
        choices=["cpk", "mono"],
        default="cpk",
        help=(
            "Bond coloring mode. 'cpk' splits each bond by endpoint atom CPK colors "
            "with carbon black and hydrogen following the bonded atom; 'mono' uses black."
        ),
    )
    parser.add_argument("--legend", default="", help="Optional legend text")
    parser.add_argument("--source", action="append", default=[], help="SMILES source note or URL; repeatable")
    parser.add_argument("--expected-formula", default="", help="Fail if RDKit molecular formula differs")
    parser.add_argument("--expected-charge", type=int, default=None, help="Fail if total formal charge differs")
    parser.add_argument(
        "--allow-undefined-stereo",
        action="store_true",
        help="Allow possible but undefined chiral centers",
    )
    parser.add_argument(
        "--metadata",
        default="auto",
        help="Metadata JSON path, 'auto' for OUT.metadata.json, or 'none' to disable",
    )
    parser.add_argument("--kekulize", action="store_true", help="Kekulize before drawing")
    parser.add_argument(
        "--fallback",
        choices=["auto", "off", "only"],
        default="auto",
        help="Use built-in RDKit drawing, fallback geometry renderer, or auto fallback",
    )
    return parser


def effective_label_font_size(width: int, height: int, requested: float | None) -> float:
    if requested is not None:
        return requested
    return max(18.0, min(width, height) / 16)


def effective_bond_width(width: int, height: int, requested: float | None) -> float:
    if requested is not None:
        return requested
    return max(2.0, min(width, height) / 230)


def style_controls_requested(args) -> bool:
    return (
        args.label_font_size is not None
        or args.bond_width is not None
        or args.structure_scale != DEFAULT_STRUCTURE_SCALE
        or args.multi_bond_spacing != DEFAULT_MULTI_BOND_SPACING
        or args.bond_color_mode == "cpk"
    )


def metadata_path(out: Path, value: str) -> Path | None:
    if value == "none":
        return None
    if value == "auto":
        return out.with_suffix(out.suffix + ".metadata.json")
    return Path(value)


def molecule_metadata(mol, Chem, rdMolDescriptors, args, out: Path, width: int, height: int) -> dict:
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    exact_mass = rdMolDescriptors.CalcExactMolWt(mol)
    formal_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    drawing_labels = atom_labels_for_drawing(mol, transform_points(mol, width, height, args.legend, args.structure_scale))
    visible_labels = [
        {"atom_index": atom.GetIdx(), "label": drawing_labels[atom.GetIdx()]}
        for atom in mol.GetAtoms()
        if drawing_labels[atom.GetIdx()]
    ]
    visible_charge_labels = [
        {"atom_index": atom.GetIdx(), "label": charge_label(atom), "formal_charge": atom.GetFormalCharge()}
        for atom in mol.GetAtoms()
        if charge_label(atom)
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "name": args.name,
        "source": args.source,
        "input_smiles": args.smiles,
        "canonical_isomeric_smiles": canonical,
        "molecular_formula": formula,
        "exact_mass": exact_mass,
        "formal_charge": formal_charge,
        "chiral_centers": [
            {"atom_index": int(index), "configuration": str(configuration)}
            for index, configuration in chiral_centers
        ],
        "undefined_chiral_centers": [
            int(index)
            for index, configuration in chiral_centers
            if str(configuration) == "?"
        ],
        "atom_count": mol.GetNumAtoms(),
        "heavy_atom_count": mol.GetNumHeavyAtoms(),
        "visible_atom_labels": visible_labels,
        "visible_charge_labels": visible_charge_labels,
        "output": str(out),
        "output_format": out.suffix.lower().lstrip("."),
        "canvas_size": {"width": width, "height": height},
        "legend": args.legend,
        "render_style": {
            "label_font_size": args.label_font_size if args.label_font_size is not None else "auto",
            "effective_label_font_size": effective_label_font_size(width, height, args.label_font_size),
            "bond_width": args.bond_width if args.bond_width is not None else "auto",
            "effective_bond_width": effective_bond_width(width, height, args.bond_width),
            "structure_scale": args.structure_scale,
            "multi_bond_spacing": args.multi_bond_spacing,
            "bond_color_mode": args.bond_color_mode,
        },
        "protonation_note": (
            "Atom labels include RDKit-reported implicit hydrogens. Hydrogen text is placed on the side "
            "opposite the main heavy-atom bond across the horizontal 180-degree label baseline when possible. "
            "Atom-count numerals in visible atom labels are rendered as subscripts."
        ),
        "bond_color_note": (
            "In CPK mode, each bond is split at its midpoint and colored by the two endpoint atom colors. "
            "Carbon is black; hydrogen follows the color of the atom to which it is bonded."
        ),
        "charge_label_note": (
            "Formal charges are rendered as separate circled charge labels near the charged atom; "
            "charges with magnitude above one place the magnitude before the circled sign."
        ),
        "line_clipping_note": (
            "Bonds are clipped against padded rounded label boxes by linear interpolation. "
            "Multiple-bond line sets first use the shared shortest visible interval. "
            "Non-ring multiple bonds with any visually open endpoint, including endpoints cut off by atom labels, use "
            "equal-length parallel segments rather than a center-line plus auxiliary-line system. At connected endpoints "
            "of those open-ended multiple bonds, each offset line is extended to its intersection with the adjacent bond "
            "segment line and the intersection gets a join circle. Auxiliary multiple-bond segments for fully connected "
            "or ring multiple bonds are clipped inside an equilateral triangle "
            "whose base is the shared visible center bond segment, making auxiliary segments shorter than the center segment."
        ),
        "bond_cap_note": (
            "Bond strokes are rendered with butt caps; round-looking joins are drawn as separate circles "
            "at center-line bond junctions. Connected broad ends of wedge bonds are extended by solving "
            "intersections between the wedge sides and adjacent bond segment lines. A wedge with no visible connected "
            "segment keeps the original triangle. A wedge connected to one visible segment uses a tip-and-two-intersections "
            "triangle against the adjacent segment edge line offset by half the bond width away from the wedge tip; a wedge "
            "connected to two or more visible segments uses a four-point wedge polygon without a circular join marker at the "
            "broad end. Hashed wedge bonds are drawn as mitered trapezoids that fill a virtual wedge."
        ),
        "multiple_bond_note": (
            "Fully connected multiple bonds are rendered as a center single-bond line plus auxiliary line(s): "
            "ring double bonds prefer the preserved aromatic ring centroid when available, non-ring double bonds "
            "use a stable single-side offset, and triple bonds add the remaining opposite-side auxiliary line. "
            "When any endpoint of a non-ring multiple bond is visually disconnected from other drawn bond segments, "
            "double bonds are drawn as two equal-length offset lines and triple bonds as three equal-length offset lines. "
            "Ring multiple bonds, including heteroatom ring bonds, stay in the center-line plus auxiliary-line system."
        ),
    }


def validate_metadata(meta: dict, args) -> list[str]:
    warnings: list[str] = []
    if args.expected_formula and meta["molecular_formula"] != args.expected_formula:
        raise ValueError(
            f"formula mismatch: expected {args.expected_formula}, got {meta['molecular_formula']}"
        )
    if args.expected_charge is not None and meta["formal_charge"] != args.expected_charge:
        raise ValueError(
            f"formal charge mismatch: expected {args.expected_charge}, got {meta['formal_charge']}"
        )
    if meta["undefined_chiral_centers"] and not args.allow_undefined_stereo:
        raise ValueError(
            "undefined chiral center(s) detected at atom index "
            + ", ".join(str(i) for i in meta["undefined_chiral_centers"])
        )
    if not meta["chiral_centers"]:
        warnings.append("No chiral centers detected by RDKit.")
    return warnings


def write_metadata(path: Path | None, meta: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def atom_label(atom) -> str:
    symbol = atom.GetSymbol()
    if symbol == "C" and atom.GetFormalCharge() == 0 and atom.GetIsotope() == 0:
        return ""
    hydrogens = atom.GetTotalNumHs()
    return atom_label_with_hydrogen_order(symbol, hydrogens, h_on_left=False)


def atom_label_with_hydrogen_order(symbol: str, hydrogens: int, h_on_left: bool) -> str:
    label = symbol
    hydrogen_label = ""
    if hydrogens == 1:
        hydrogen_label = "H"
    elif hydrogens > 1:
        hydrogen_label = f"H{hydrogens}"
    if not hydrogen_label:
        return label
    if h_on_left:
        return hydrogen_label + label
    return label + hydrogen_label


def atom_label_for_drawing(mol, atom_idx: int, coords: list[Point]) -> str:
    atom = mol.GetAtomWithIdx(int(atom_idx))
    symbol = atom.GetSymbol()
    if symbol == "C" and atom.GetFormalCharge() == 0 and atom.GetIsotope() == 0:
        return ""
    hydrogens = atom.GetTotalNumHs()
    if hydrogens <= 0:
        return symbol
    atom_point = as_array(coords[atom_idx])
    neighbor_vectors = []
    for neighbor in atom.GetNeighbors():
        if neighbor.GetSymbol() == "H":
            continue
        neighbor_vectors.append(as_array(coords[neighbor.GetIdx()]) - atom_point)
    if not neighbor_vectors:
        return atom_label_with_hydrogen_order(symbol, hydrogens, h_on_left=False)
    mean_vector = np.mean(np.asarray(neighbor_vectors, dtype=float), axis=0)
    h_on_left = bool(mean_vector[0] > 0)
    return atom_label_with_hydrogen_order(symbol, hydrogens, h_on_left=h_on_left)


def atom_labels_for_drawing(mol, coords: list[Point]) -> list[str]:
    return [atom_label_for_drawing(mol, idx, coords) for idx in range(mol.GetNumAtoms())]


def label_runs(label: str) -> list[tuple[str, bool]]:
    runs: list[tuple[str, bool]] = []
    current = ""
    current_is_digit: bool | None = None
    for char in label:
        is_digit = char.isdigit()
        if current and is_digit != current_is_digit:
            runs.append((current, bool(current_is_digit)))
            current = ""
        current += char
        current_is_digit = is_digit
    if current:
        runs.append((current, bool(current_is_digit)))
    return runs


def label_has_subscript(label: str) -> bool:
    return any(char.isdigit() for char in label)


def svg_atom_label(label: str, x: float, y: float, color: str) -> str:
    if not label_has_subscript(label):
        return f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}">{html.escape(label)}</text>'
    contents = []
    for text, is_subscript in label_runs(label):
        escaped = html.escape(text)
        if is_subscript:
            contents.append(f'<tspan font-size="70%" baseline-shift="sub">{escaped}</tspan>')
        else:
            contents.append(escaped)
    return f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}">{"".join(contents)}</text>'


def png_text_size(draw, text: str, font, fallback_font_size: float) -> tuple[float, float]:
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font, anchor="lt")
        return (float(right - left), float(bottom - top))
    except (AttributeError, TypeError):
        return (
            max(fallback_font_size * 0.6, len(text) * fallback_font_size * 0.58),
            fallback_font_size * 0.9,
        )


def png_atom_label_bbox(
    draw,
    label: str,
    center: Point,
    font,
    subscript_font,
    font_size: float,
    subscript_font_size: float,
) -> tuple[float, float, float, float]:
    if not label_has_subscript(label):
        x, y = center
        try:
            return draw.textbbox((x, y), label, font=font, anchor="mm")
        except (AttributeError, TypeError):
            text_width, text_height = png_text_size(draw, label, font, font_size)
            return (
                x - text_width / 2,
                y - text_height / 2,
                x + text_width / 2,
                y + text_height / 2,
            )
    base_height = png_text_size(draw, "Hg", font, font_size)[1]
    subscript_height = png_text_size(draw, "8", subscript_font, subscript_font_size)[1]
    total_width = 0.0
    for text, is_subscript in label_runs(label):
        run_font = subscript_font if is_subscript else font
        run_size = subscript_font_size if is_subscript else font_size
        total_width += png_text_size(draw, text, run_font, run_size)[0]
    group_height = max(base_height, base_height * 0.34 + subscript_height)
    x, y = center
    return (
        x - total_width / 2,
        y - group_height / 2,
        x + total_width / 2,
        y + group_height / 2,
    )


def draw_png_atom_label(
    draw,
    center: Point,
    label: str,
    fill,
    font,
    subscript_font,
    font_size: float,
    subscript_font_size: float,
) -> None:
    if not label_has_subscript(label):
        draw.text(center, label, fill=fill, font=font, anchor="mm")
        return
    base_height = png_text_size(draw, "Hg", font, font_size)[1]
    subscript_height = png_text_size(draw, "8", subscript_font, subscript_font_size)[1]
    run_widths = []
    total_width = 0.0
    for text, is_subscript in label_runs(label):
        run_font = subscript_font if is_subscript else font
        run_size = subscript_font_size if is_subscript else font_size
        width, _ = png_text_size(draw, text, run_font, run_size)
        run_widths.append(width)
        total_width += width
    group_height = max(base_height, base_height * 0.34 + subscript_height)
    x, y = center
    cursor = x - total_width / 2
    group_top = y - group_height / 2
    subscript_top = group_top + base_height * 0.34
    for (text, is_subscript), width in zip(label_runs(label), run_widths):
        run_font = subscript_font if is_subscript else font
        top = subscript_top if is_subscript else group_top
        try:
            draw.text((cursor, top), text, fill=fill, font=run_font, anchor="lt")
        except TypeError:
            draw.text((cursor, top), text, fill=fill, font=run_font)
        cursor += width


def charge_label(atom) -> str:
    charge = atom.GetFormalCharge()
    if charge == 0:
        return ""
    sign = "⊕" if charge > 0 else "⊖"
    magnitude = abs(charge)
    if magnitude == 1:
        return sign
    return f"{magnitude}{sign}"


def hex_to_rgba(color: str) -> tuple[int, int, int, int]:
    value = color.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), 255)


def base_cpk_color(symbol: str) -> str:
    return CPK_COLORS.get(symbol, BLACK_HEX)


def atom_color_hex(mol, atom_idx: int, bonded_atom_idx: int | None = None, mode: str = "cpk") -> str:
    if mode == "mono":
        return BLACK_HEX
    atom = mol.GetAtomWithIdx(int(atom_idx))
    symbol = atom.GetSymbol()
    if symbol == "H":
        neighbor_indices: list[int] = []
        if bonded_atom_idx is not None:
            neighbor_indices.append(int(bonded_atom_idx))
        neighbor_indices.extend(
            int(neighbor.GetIdx())
            for neighbor in atom.GetNeighbors()
            if bonded_atom_idx is None or int(neighbor.GetIdx()) != int(bonded_atom_idx)
        )
        for neighbor_idx in neighbor_indices:
            neighbor_symbol = mol.GetAtomWithIdx(neighbor_idx).GetSymbol()
            if neighbor_symbol != "H":
                return base_cpk_color(neighbor_symbol)
        return BLACK_HEX
    return base_cpk_color(symbol)


def atom_color_rgba(mol, atom_idx: int, bonded_atom_idx: int | None = None, mode: str = "cpk") -> tuple[int, int, int, int]:
    return hex_to_rgba(atom_color_hex(mol, atom_idx, bonded_atom_idx, mode))


def bond_endpoint_colors(mol, bond, mode: str) -> tuple[str, str]:
    begin = int(bond.GetBeginAtomIdx())
    end = int(bond.GetEndAtomIdx())
    return (
        atom_color_hex(mol, begin, end, mode),
        atom_color_hex(mol, end, begin, mode),
    )


def as_array(point: Point) -> np.ndarray:
    return np.asarray(point, dtype=float)


def as_point(point: np.ndarray) -> Point:
    return (float(point[0]), float(point[1]))


def unit_normal(a: Point, b: Point) -> Point:
    delta = as_array(b) - as_array(a)
    length = np.linalg.norm(delta)
    if length == 0:
        return (0.0, 0.0)
    normal = np.array([-delta[1], delta[0]]) / length
    return as_point(normal)


def midpoint(a: Point, b: Point) -> Point:
    return as_point((as_array(a) + as_array(b)) / 2)


def offset_point(point: Point, normal: Point, distance: float) -> Point:
    return as_point(as_array(point) + as_array(normal) * distance)


def label_box(label: str, center: Point, font_size: float) -> RoundedRect | None:
    if not label:
        return None
    text_width = max(font_size * 0.6, len(label) * font_size * 0.58)
    text_height = font_size * 0.9
    pad_x = max(5.0, font_size * 0.18)
    pad_y = max(4.0, font_size * 0.16)
    x, y = center
    left = x - text_width / 2 - pad_x
    top = y - text_height / 2 - pad_y
    right = x + text_width / 2 + pad_x
    bottom = y + text_height / 2 + pad_y
    radius = min(right - left, bottom - top) * 0.28
    return (
        left,
        top,
        right,
        bottom,
        radius,
    )


def padded_text_box(left: float, top: float, right: float, bottom: float, font_size: float) -> RoundedRect:
    pad_x = max(5.0, font_size * 0.18)
    pad_y = max(4.0, font_size * 0.16)
    padded_left = left - pad_x
    padded_top = top - pad_y
    padded_right = right + pad_x
    padded_bottom = bottom + pad_y
    radius = min(padded_right - padded_left, padded_bottom - padded_top) * 0.28
    return (
        padded_left,
        padded_top,
        padded_right,
        padded_bottom,
        radius,
    )


def lerp(a: Point, b: Point, t: float) -> Point:
    return as_point(as_array(a) + (as_array(b) - as_array(a)) * t)


def point_in_rounded_rect(point: Point, rect: RoundedRect) -> bool:
    x, y = point
    left, top, right, bottom, radius = rect
    if x < left or x > right or y < top or y > bottom:
        return False
    if radius <= 0:
        return True
    if left + radius <= x <= right - radius:
        return True
    if top + radius <= y <= bottom - radius:
        return True
    corner_x = left + radius if x < left + radius else right - radius
    corner_y = top + radius if y < top + radius else bottom - radius
    return (x - corner_x) ** 2 + (y - corner_y) ** 2 <= radius**2


def rect_center(rect: RoundedRect) -> Point:
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


def rect_radius(rect: RoundedRect) -> float:
    return float(np.linalg.norm(np.array([rect[2] - rect[0], rect[3] - rect[1]], dtype=float)) / 2)


def rect_overlap_area(a: RoundedRect, b: RoundedRect) -> float:
    overlap_width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap_width * overlap_height


def rect_outside_canvas_penalty(rect: RoundedRect, width: int, height: int) -> float:
    outside = (
        max(0.0, -rect[0])
        + max(0.0, -rect[1])
        + max(0.0, rect[2] - width)
        + max(0.0, rect[3] - height)
    )
    return outside * 2000


def point_segment_distance(point: Point, a: Point, b: Point) -> float:
    point_array = as_array(point)
    a_array = as_array(a)
    b_array = as_array(b)
    segment = b_array - a_array
    length_squared = float(np.dot(segment, segment))
    if length_squared == 0:
        return float(np.linalg.norm(point_array - a_array))
    t = float(np.clip(np.dot(point_array - a_array, segment) / length_squared, 0.0, 1.0))
    projection = a_array + segment * t
    return float(np.linalg.norm(point_array - projection))


def clip_inside_to_boundary(inside: Point, outside: Point, rect: RoundedRect) -> Point:
    if point_in_rounded_rect(outside, rect):
        return inside
    low = 0.0
    high = 1.0
    for _ in range(36):
        mid = (low + high) / 2
        point = lerp(inside, outside, mid)
        if point_in_rounded_rect(point, rect):
            low = mid
        else:
            high = mid
    return lerp(inside, outside, high)


def clip_endpoint_from_label(a: Point, b: Point, rect: RoundedRect | None, at_start: bool) -> Point:
    if rect is None:
        return a if at_start else b
    if at_start:
        if point_in_rounded_rect(a, rect):
            return clip_inside_to_boundary(a, b, rect)
        return a
    if point_in_rounded_rect(b, rect):
        return clip_inside_to_boundary(b, a, rect)
    return b


def clip_bond_to_label_boxes(
    a: Point, b: Point, start_box: RoundedRect | None, end_box: RoundedRect | None
) -> tuple[Point, Point]:
    return (
        clip_endpoint_from_label(a, b, start_box, at_start=True),
        clip_endpoint_from_label(a, b, end_box, at_start=False),
    )


def transform_points(mol, width: int, height: int, legend: str, structure_scale: float) -> list[Point]:
    conf = mol.GetConformer()
    raw = np.asarray(
        [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())],
        dtype=float,
    )
    min_xy = raw.min(axis=0)
    max_xy = raw.max(axis=0)
    span = np.maximum(max_xy - min_xy, 0.1)
    bottom_pad = 70 if legend else 28
    pad = 36
    scale = min((width - 2 * pad) / span[0], (height - pad - bottom_pad) / span[1])
    scale *= structure_scale
    offset_x = (width - span[0] * scale) / 2 - min_xy[0] * scale
    offset_y = (height - bottom_pad - span[1] * scale) / 2 + max_xy[1] * scale
    transformed = np.column_stack((raw[:, 0] * scale + offset_x, offset_y - raw[:, 1] * scale))
    return [as_point(point) for point in transformed]


def is_aromatic_atom_ring(mol, ring: AtomRing) -> bool:
    for idx, atom_idx in enumerate(ring):
        next_atom_idx = ring[(idx + 1) % len(ring)]
        bond = mol.GetBondBetweenAtoms(int(atom_idx), int(next_atom_idx))
        if bond is None or not bond.GetIsAromatic():
            return False
    return True


def aromatic_atom_rings(mol) -> list[AtomRing]:
    return [
        tuple(int(atom_idx) for atom_idx in ring)
        for ring in mol.GetRingInfo().AtomRings()
        if is_aromatic_atom_ring(mol, tuple(int(atom_idx) for atom_idx in ring))
    ]


def prepare_fallback_mol(mol, Chem, rdDepictor, force_kekulize: bool):
    aromatic_rings = aromatic_atom_rings(mol)
    draw_mol = Chem.Mol(mol)
    if force_kekulize or any(b.GetIsAromatic() for b in draw_mol.GetBonds()):
        try:
            Chem.Kekulize(draw_mol, clearAromaticFlags=True)
        except Exception:
            draw_mol = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(draw_mol)
    Chem.WedgeMolBonds(draw_mol, draw_mol.GetConformer())
    return draw_mol, aromatic_rings


def bond_order(bond) -> int:
    value = float(bond.GetBondTypeAsDouble())
    if value >= 2.9:
        return 3
    if value >= 1.9:
        return 2
    return 1


def default_double_offset_sign(bond) -> float:
    if bond.GetBeginAtomIdx() <= bond.GetEndAtomIdx():
        return 1.0
    return -1.0


def ring_is_preserved_aromatic(ring: AtomRing, aromatic_rings: list[AtomRing]) -> bool:
    ring_atoms = frozenset(ring)
    return any(ring_atoms == frozenset(aromatic_ring) for aromatic_ring in aromatic_rings)


def ring_centroid_for_bond(mol, bond, coords: list[Point], aromatic_rings: list[AtomRing]) -> Point | None:
    begin = bond.GetBeginAtomIdx()
    end = bond.GetEndAtomIdx()
    atom_rings = [
        tuple(ring)
        for ring in mol.GetRingInfo().AtomRings()
        if begin in ring and end in ring
    ]
    if not atom_rings:
        return None
    candidate_rings = [
        ring
        for ring in atom_rings
        if ring_is_preserved_aromatic(tuple(int(atom_idx) for atom_idx in ring), aromatic_rings)
    ]
    if not candidate_rings:
        candidate_rings = atom_rings

    a = coords[begin]
    b = coords[end]
    normal = as_array(unit_normal(a, b))
    center = midpoint(a, b)

    def ring_score(ring: tuple[int, ...]) -> tuple[int, float]:
        centroid = np.mean(np.asarray([coords[idx] for idx in ring], dtype=float), axis=0)
        side_strength = abs(float(np.dot(normal, centroid - as_array(center))))
        return (len(ring), -side_strength)

    selected = min(candidate_rings, key=ring_score)
    return as_point(np.mean(np.asarray([coords[idx] for idx in selected], dtype=float), axis=0))


def double_auxiliary_offset(
    mol,
    bond,
    coords: list[Point],
    width: float,
    multi_bond_spacing: float,
    aromatic_rings: list[AtomRing],
) -> float:
    gap = width * multi_bond_spacing
    begin = bond.GetBeginAtomIdx()
    end = bond.GetEndAtomIdx()
    a = coords[begin]
    b = coords[end]
    normal = as_array(unit_normal(a, b))
    center = midpoint(a, b)
    centroid = ring_centroid_for_bond(mol, bond, coords, aromatic_rings)
    if centroid is not None:
        toward_centroid = as_array(centroid) - as_array(center)
        return gap if float(np.dot(normal, toward_centroid)) >= 0 else -gap
    return gap * default_double_offset_sign(bond)


def bond_offsets(
    mol,
    bond,
    coords: list[Point],
    width: float,
    multi_bond_spacing: float,
    aromatic_rings: list[AtomRing],
    isolated_multiple: bool = False,
) -> list[float]:
    order = bond_order(bond)
    gap = width * multi_bond_spacing
    if isolated_multiple:
        if order == 2:
            return [-gap / 2, gap / 2]
        if order == 3:
            return [-gap, 0.0, gap]
    if order == 2:
        return [0.0, double_auxiliary_offset(mol, bond, coords, width, multi_bond_spacing, aromatic_rings)]
    if order == 3:
        sign = 1.0 if double_auxiliary_offset(mol, bond, coords, width, multi_bond_spacing, aromatic_rings) >= 0 else -1.0
        return [0.0, sign * gap, -sign * gap]
    return [0.0]


def is_isolated_multiple_bond(bond, degrees: list[int]) -> bool:
    if bond_order(bond) <= 1:
        return False
    return degrees[bond.GetBeginAtomIdx()] == 1 and degrees[bond.GetEndAtomIdx()] == 1


def endpoint_is_visually_open(atom_idx: int, degrees: list[int], boxes: list[RoundedRect | None]) -> bool:
    return degrees[atom_idx] <= 1 or boxes[atom_idx] is not None


def has_visually_open_multiple_bond_end(
    bond,
    degrees: list[int],
    boxes: list[RoundedRect | None],
) -> bool:
    if bond_order(bond) <= 1:
        return False
    if bond.IsInRing():
        return False
    return endpoint_is_visually_open(bond.GetBeginAtomIdx(), degrees, boxes) or endpoint_is_visually_open(
        bond.GetEndAtomIdx(), degrees, boxes
    )


def segment_parameter(a: Point, b: Point, point: Point) -> float:
    base = as_array(b) - as_array(a)
    length_squared = float(np.dot(base, base))
    if length_squared == 0:
        return 0.0
    return float(np.dot(as_array(point) - as_array(a), base) / length_squared)


def point_on_offset_segment(a: Point, b: Point, normal: Point, offset: float, t: float) -> Point:
    base_point = as_array(a) + (as_array(b) - as_array(a)) * t
    return as_point(base_point + as_array(normal) * offset)


def clipped_parallel_segments(
    a: Point,
    b: Point,
    offsets: list[float],
    start_box: RoundedRect | None,
    end_box: RoundedRect | None,
    shorten_auxiliary: bool = True,
) -> list[tuple[Point, Point]]:
    normal = unit_normal(a, b)
    clipped: list[tuple[float, float]] = []
    raw_segments: list[tuple[Point, Point]] = []

    for offset in offsets:
        offset_a = offset_point(a, normal, offset)
        offset_b = offset_point(b, normal, offset)
        line_a, line_b = clip_bond_to_label_boxes(offset_a, offset_b, start_box, end_box)
        start_t = max(0.0, min(1.0, segment_parameter(a, b, line_a)))
        end_t = max(0.0, min(1.0, segment_parameter(a, b, line_b)))
        if end_t < start_t:
            start_t, end_t = end_t, start_t
        clipped.append((start_t, end_t))
        raw_segments.append((line_a, line_b))

    if len(offsets) <= 1:
        return raw_segments

    center_index = min(range(len(offsets)), key=lambda idx: abs(offsets[idx]))
    center_start, center_end = clipped[center_index]
    shared_start = max(start_t for start_t, _ in clipped)
    shared_end = min(end_t for _, end_t in clipped)
    if shared_end > shared_start:
        center_start, center_end = shared_start, shared_end
    base_length = float(np.linalg.norm(as_array(b) - as_array(a)))
    if base_length == 0:
        return raw_segments

    segments: list[tuple[Point, Point]] = []
    for idx, offset in enumerate(offsets):
        if idx == center_index or not shorten_auxiliary:
            start_t, end_t = center_start, center_end
        else:
            # Treat the shared visible center line as the base of an equilateral
            # triangle. A parallel auxiliary line at distance d from the base is
            # shorter by d / sqrt(3) from each end.
            delta_t = abs(offset) / (np.sqrt(3.0) * base_length)
            triangle_start = center_start + delta_t
            triangle_end = center_end - delta_t
            start_t = max(clipped[idx][0], triangle_start)
            end_t = min(clipped[idx][1], triangle_end)
            if end_t <= start_t:
                midpoint_t = (center_start + center_end) / 2
                start_t = midpoint_t
                end_t = midpoint_t
        segments.append(
            (
                point_on_offset_segment(a, b, normal, offset, start_t),
                point_on_offset_segment(a, b, normal, offset, end_t),
            )
        )
    return segments


def connected_endpoint_intersection(
    line_a: Point,
    line_b: Point,
    endpoint: Point,
    connected_segments: list[tuple[Point, Point]],
    max_extension: float,
    at_start: bool,
) -> Point | None:
    candidates: list[tuple[float, Point]] = []
    for segment_start, segment_end in connected_segments:
        result = line_intersection(line_a, line_b, segment_start, segment_end)
        if result is None:
            continue
        point, t, u = result
        if at_start and t > 0.35:
            continue
        if not at_start and t < 0.65:
            continue
        if u < -1e-6 or u > 1.0 + 1e-6:
            continue
        extension = float(np.linalg.norm(as_array(point) - as_array(endpoint)))
        if extension > max_extension:
            continue
        candidates.append((extension, point))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def extend_offset_segments_to_connected_ends(
    segments: list[tuple[Point, Point]],
    offsets: list[float],
    width: float,
    connect_start: bool,
    connect_end: bool,
    connected_start_segments: list[tuple[Point, Point]],
    connected_end_segments: list[tuple[Point, Point]],
    start_color: str,
    end_color: str,
) -> tuple[list[tuple[Point, Point]], list[JoinCircle]]:
    if len(segments) <= 1:
        return segments, []
    max_offset = max((abs(offset) for offset in offsets), default=0.0)
    max_extension = max(max_offset * 3.0, width * 3.0, 8.0)
    extended: list[tuple[Point, Point]] = []
    join_circles: list[JoinCircle] = []
    for line_a, line_b in segments:
        new_a = line_a
        new_b = line_b
        if connect_start and connected_start_segments:
            intersection = connected_endpoint_intersection(
                line_a,
                line_b,
                line_a,
                connected_start_segments,
                max_extension,
                at_start=True,
            )
            if intersection is not None:
                new_a = intersection
                join_circles.append((intersection, width / 2, start_color))
        if connect_end and connected_end_segments:
            intersection = connected_endpoint_intersection(
                line_a,
                line_b,
                line_b,
                connected_end_segments,
                max_extension,
                at_start=False,
            )
            if intersection is not None:
                new_b = intersection
                join_circles.append((intersection, width / 2, end_color))
        extended.append((new_a, new_b))
    return extended, join_circles


def atom_bond_degrees(mol) -> list[int]:
    degrees = [0 for _ in range(mol.GetNumAtoms())]
    for bond in mol.GetBonds():
        degrees[bond.GetBeginAtomIdx()] += 1
        degrees[bond.GetEndAtomIdx()] += 1
    return degrees


def unique_join_circles(circles: list[JoinCircle]) -> list[JoinCircle]:
    unique: dict[tuple[int, int, int, str], JoinCircle] = {}
    for point, radius, color in circles:
        key = (round(point[0] * 10), round(point[1] * 10), round(radius * 10), color)
        unique[key] = (point, radius, color)
    return list(unique.values())


def without_suppressed_join_circles(circles: list[JoinCircle], suppressed_points: list[Point]) -> list[JoinCircle]:
    if not suppressed_points:
        return circles
    filtered: list[JoinCircle] = []
    for point, radius, color in circles:
        if any(np.linalg.norm(as_array(point) - as_array(suppressed)) <= max(0.8, radius) for suppressed in suppressed_points):
            continue
        filtered.append((point, radius, color))
    return filtered


def bond_segments_for_scoring(mol, coords: list[Point]) -> list[tuple[int, int, Point, Point]]:
    return [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), coords[bond.GetBeginAtomIdx()], coords[bond.GetEndAtomIdx()])
        for bond in mol.GetBonds()
    ]


def charge_candidate_centers(atom_point: Point, font_size: float) -> list[Point]:
    radii = [font_size * 0.62, font_size * 0.85, font_size * 1.08]
    directions = [
        np.array([1.0, -1.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, -1.0]),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        np.array([-1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([-1.0, 1.0]),
    ]
    origin = as_array(atom_point)
    candidates: list[Point] = []
    for radius in radii:
        for direction in directions:
            unit = direction / np.linalg.norm(direction)
            candidates.append(as_point(origin + unit * radius))
    return candidates


def charge_position_score(
    atom_idx: int,
    box: RoundedRect,
    width: int,
    height: int,
    occupied_boxes: list[RoundedRect],
    bond_segments: list[tuple[int, int, Point, Point]],
    bond_width: float,
) -> float:
    score = rect_outside_canvas_penalty(box, width, height)
    center = rect_center(box)
    radius = rect_radius(box)
    for occupied in occupied_boxes:
        overlap = rect_overlap_area(box, occupied)
        if overlap:
            score += 100000 + overlap * 500
        else:
            distance = np.linalg.norm(as_array(center) - as_array(rect_center(occupied)))
            score += max(0.0, radius + rect_radius(occupied) + 3.0 - distance) * 120
    for begin, end, a, b in bond_segments:
        distance = point_segment_distance(center, a, b)
        threshold = radius + bond_width * 2.0
        if begin == atom_idx or end == atom_idx:
            threshold *= 0.75
        if distance < threshold:
            score += (threshold - distance) * 240
    return score


def place_charge_labels(
    mol,
    coords: list[Point],
    atom_boxes: list[RoundedRect | None],
    width: int,
    height: int,
    charge_font_size: float,
    bond_width: float,
    box_for_label,
) -> list[dict]:
    occupied_boxes = [box for box in atom_boxes if box is not None]
    bond_segments = bond_segments_for_scoring(mol, coords)
    placements: list[dict] = []
    for atom in mol.GetAtoms():
        label = charge_label(atom)
        if not label:
            continue
        atom_idx = atom.GetIdx()
        best_center: Point | None = None
        best_box: RoundedRect | None = None
        best_score = float("inf")
        for center in charge_candidate_centers(coords[atom_idx], charge_font_size):
            box = box_for_label(label, center)
            score = charge_position_score(atom_idx, box, width, height, occupied_boxes, bond_segments, bond_width)
            if score < best_score:
                best_center = center
                best_box = box
                best_score = score
        if best_center is None or best_box is None:
            continue
        placements.append(
            {
                "atom_index": atom_idx,
                "label": label,
                "center": best_center,
                "box": best_box,
            }
        )
        occupied_boxes.append(best_box)
    return placements


def append_svg_line(parts: list[str], a: Point, b: Point, width: float, color: str) -> None:
    parts.append(
        f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" '
        f'x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" stroke-linecap="butt"/>'
    )


def append_svg_split_line(
    parts: list[str],
    a: Point,
    b: Point,
    width: float,
    start_color: str,
    end_color: str,
) -> None:
    if start_color == end_color:
        append_svg_line(parts, a, b, width, start_color)
        return
    center = midpoint(a, b)
    append_svg_line(parts, a, center, width, start_color)
    append_svg_line(parts, center, b, width, end_color)


def draw_png_split_line(
    draw,
    a: Point,
    b: Point,
    width: int,
    start_color: tuple[int, int, int, int],
    end_color: tuple[int, int, int, int],
) -> None:
    if start_color == end_color:
        draw.line([a, b], fill=start_color, width=width)
        return
    center = midpoint(a, b)
    draw.line([a, center], fill=start_color, width=width)
    draw.line([center, b], fill=end_color, width=width)


def cross_2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def line_intersection(
    a1: Point,
    a2: Point,
    b1: Point,
    b2: Point,
) -> tuple[Point, float, float] | None:
    p = as_array(a1)
    r = as_array(a2) - p
    q = as_array(b1)
    s = as_array(b2) - q
    denominator = cross_2d(r, s)
    if abs(denominator) < 1e-9:
        return None
    t = cross_2d(q - p, s) / denominator
    u = cross_2d(q - p, r) / denominator
    return as_point(p + r * t), t, u


def wedge_side_intersection(
    tip: Point,
    side_point: Point,
    connected_segments: list[tuple[Point, Point]],
    max_extension: float,
) -> Point:
    candidates: list[tuple[float, Point]] = []
    for segment_start, segment_end in connected_segments:
        result = line_intersection(tip, side_point, segment_start, segment_end)
        if result is None:
            continue
        point, t, u = result
        if t <= 0.0 or u < -1e-6 or u > 1.0 + 1e-6:
            continue
        extension = float(np.linalg.norm(as_array(point) - as_array(side_point)))
        if extension > max_extension:
            continue
        candidates.append((abs(t - 1.0) + extension / max(max_extension, 1.0), point))
    if not candidates:
        return side_point
    return min(candidates, key=lambda item: item[0])[1]


def wedge_side_intersection_with_segment(
    tip: Point,
    side_point: Point,
    connected_segment: tuple[Point, Point],
    max_extension: float,
) -> Point:
    result = line_intersection(tip, side_point, connected_segment[0], connected_segment[1])
    if result is None:
        return side_point
    point, t, _u = result
    if t <= 0.0:
        return side_point
    extension = float(np.linalg.norm(as_array(point) - as_array(side_point)))
    if extension > max_extension:
        return side_point
    return point


def offset_segment_away_from_point(
    segment: tuple[Point, Point],
    point: Point,
    distance: float,
) -> tuple[Point, Point]:
    if distance <= 0:
        return segment
    start, end = segment
    normal = unit_normal(start, end)
    positive = (offset_point(start, normal, distance), offset_point(end, normal, distance))
    negative = (offset_point(start, normal, -distance), offset_point(end, normal, -distance))
    if point_segment_distance(point, positive[0], positive[1]) >= point_segment_distance(point, negative[0], negative[1]):
        return positive
    return negative


def wedge_polygon_points(
    tip: Point,
    broad_center: Point,
    normal: Point,
    wedge: float,
    connected_segments: list[tuple[Point, Point]],
    extend_broad_end: bool,
    connected_segment_edge_offset: float = 0.0,
) -> list[Point]:
    side_a = offset_point(broad_center, normal, wedge)
    side_b = offset_point(broad_center, normal, -wedge)
    if not extend_broad_end or not connected_segments:
        return [tip, side_a, side_b]
    max_extension = max(wedge * 3.0, 8.0)
    if len(connected_segments) == 1:
        connected_segment = offset_segment_away_from_point(
            connected_segments[0],
            tip,
            connected_segment_edge_offset,
        )
        extended_a = wedge_side_intersection_with_segment(tip, side_a, connected_segment, max_extension)
        extended_b = wedge_side_intersection_with_segment(tip, side_b, connected_segment, max_extension)
        return [tip, extended_a, extended_b]
    extended_a = wedge_side_intersection(tip, side_a, connected_segments, max_extension)
    extended_b = wedge_side_intersection(tip, side_b, connected_segments, max_extension)
    return [tip, extended_a, broad_center, extended_b]


def svg_points(points: list[Point]) -> str:
    return " ".join(f"{point[0]:.2f},{point[1]:.2f}" for point in points)


def append_svg_polygon(parts: list[str], points: list[Point], color: str) -> None:
    parts.append(f'<polygon points="{svg_points(points)}" fill="{color}" stroke="none"/>')


def virtual_wedge_cross_section(
    tip: Point,
    broad_center: Point,
    normal: Point,
    broad_half_width: float,
    t: float,
) -> tuple[Point, Point]:
    center = lerp(tip, broad_center, t)
    half_width = broad_half_width * t
    return (
        offset_point(center, normal, half_width),
        offset_point(center, normal, -half_width),
    )


def hash_trapezoid_points(
    tip: Point,
    broad_center: Point,
    normal: Point,
    broad_half_width: float,
    t0: float,
    t1: float,
) -> list[Point]:
    left0, right0 = virtual_wedge_cross_section(tip, broad_center, normal, broad_half_width, t0)
    left1, right1 = virtual_wedge_cross_section(tip, broad_center, normal, broad_half_width, t1)
    return [left0, left1, right1, right0]


def hash_trapezoid_segments(
    tip: Point,
    broad_center: Point,
    normal: Point,
    broad_half_width: float,
    bond_width: float,
    start_color: str,
    end_color: str,
) -> list[tuple[list[Point], str]]:
    length = float(np.linalg.norm(as_array(broad_center) - as_array(tip)))
    if length == 0:
        return []
    steps = 7
    band_width_t = max(2.0, bond_width * 1.5) / length
    bands: list[tuple[list[Point], str]] = []
    for i in range(steps):
        center_t = (i + 1) / (steps + 1)
        t0 = max(0.0, center_t - band_width_t / 2)
        t1 = min(1.0, center_t + band_width_t / 2)
        if t1 <= t0:
            continue
        ranges: list[tuple[float, float, str]]
        if start_color == end_color:
            ranges = [(t0, t1, start_color)]
        elif t1 <= 0.5:
            ranges = [(t0, t1, start_color)]
        elif t0 >= 0.5:
            ranges = [(t0, t1, end_color)]
        else:
            ranges = [(t0, 0.5, start_color), (0.5, t1, end_color)]
        for range_start, range_end, color in ranges:
            if range_end <= range_start:
                continue
            bands.append(
                (
                    hash_trapezoid_points(
                        tip,
                        broad_center,
                        normal,
                        broad_half_width,
                        range_start,
                        range_end,
                    ),
                    color,
                )
            )
    return bands


def connected_center_segments(
    mol,
    current_bond,
    atom_idx: int,
    coords: list[Point],
    boxes: list[RoundedRect | None],
) -> list[tuple[Point, Point]]:
    segments: list[tuple[Point, Point]] = []
    atom = mol.GetAtomWithIdx(int(atom_idx))
    for other_bond in atom.GetBonds():
        if other_bond.GetIdx() == current_bond.GetIdx():
            continue
        begin = other_bond.GetBeginAtomIdx()
        end = other_bond.GetEndAtomIdx()
        other_idx = end if begin == atom_idx else begin
        line_start, line_end = clip_bond_to_label_boxes(
            coords[atom_idx],
            coords[other_idx],
            boxes[atom_idx],
            boxes[other_idx],
        )
        segments.append((line_start, line_end))
    return segments


def draw_bond_svg(
    parts: list[str],
    a: Point,
    b: Point,
    direction: str,
    width: float,
    offsets: list[float],
    start_color: str,
    end_color: str,
    shorten_auxiliary: bool,
    start_join: bool,
    end_join: bool,
    connected_start_segments: list[tuple[Point, Point]] | None = None,
    connected_end_segments: list[tuple[Point, Point]] | None = None,
    start_box: RoundedRect | None = None,
    end_box: RoundedRect | None = None,
) -> list[JoinCircle]:
    join_circles: list[JoinCircle] = []
    clipped_a, clipped_b = clip_bond_to_label_boxes(a, b, start_box, end_box)
    if direction == "BEGINWEDGE":
        normal = unit_normal(clipped_a, clipped_b)
        wedge = width * 2.7
        polygon = wedge_polygon_points(
            clipped_a,
            clipped_b,
            normal,
            wedge,
            connected_end_segments or [],
            end_join and end_box is None,
            width / 2,
        )
        if start_color == end_color:
            append_svg_polygon(parts, polygon, start_color)
        else:
            center = midpoint(clipped_a, clipped_b)
            mid_p1 = offset_point(center, normal, wedge / 2)
            mid_p2 = offset_point(center, normal, -wedge / 2)
            append_svg_polygon(parts, [clipped_a, mid_p1, mid_p2], start_color)
            append_svg_polygon(parts, [mid_p1, *polygon[1:], mid_p2], end_color)
        return join_circles
    if direction == "BEGINDASH":
        normal = unit_normal(clipped_a, clipped_b)
        broad_half_width = width * 2.7
        for polygon, color in hash_trapezoid_segments(
            clipped_a,
            clipped_b,
            normal,
            broad_half_width,
            width,
            start_color,
            end_color,
        ):
            append_svg_polygon(parts, polygon, color)
        return join_circles

    line_segments = clipped_parallel_segments(a, b, offsets, start_box, end_box, shorten_auxiliary=shorten_auxiliary)
    extended_join_circles: list[JoinCircle] = []
    if len(offsets) > 1 and not shorten_auxiliary:
        line_segments, extended_join_circles = extend_offset_segments_to_connected_ends(
            line_segments,
            offsets,
            width,
            start_join and start_box is None,
            end_join and end_box is None,
            connected_start_segments or [],
            connected_end_segments or [],
            start_color,
            end_color,
        )
        join_circles.extend(extended_join_circles)

    for offset, (line_a, line_b) in zip(offsets, line_segments):
        append_svg_split_line(parts, line_a, line_b, width, start_color, end_color)
        if offset == 0.0 and not extended_join_circles:
            if start_join and start_box is None:
                join_circles.append((line_a, width / 2, start_color))
            if end_join and end_box is None:
                join_circles.append((line_b, width / 2, end_color))
    return join_circles


def fallback_svg(
    mol,
    aromatic_rings: list[AtomRing],
    width: int,
    height: int,
    legend: str,
    label_font_size: float | None,
    bond_width: float | None,
    structure_scale: float,
    multi_bond_spacing: float,
    bond_color_mode: str,
) -> str:
    coords = transform_points(mol, width, height, legend, structure_scale)
    labels = atom_labels_for_drawing(mol, coords)
    stroke_width = effective_bond_width(width, height, bond_width)
    font_size = effective_label_font_size(width, height, label_font_size)
    charge_font_size = max(12.0, font_size * 0.64)
    boxes = [label_box(label, coords[idx], font_size) for idx, label in enumerate(labels)]
    degrees = atom_bond_degrees(mol)
    charge_placements = place_charge_labels(
        mol,
        coords,
        boxes,
        width,
        height,
        charge_font_size,
        stroke_width,
        lambda label, center: label_box(label, center, charge_font_size),
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<g font-family="Arial, Helvetica, sans-serif" fill="{BLACK_HEX}" stroke="{BLACK_HEX}">',
    ]
    join_circles: list[JoinCircle] = []
    suppressed_join_points: list[Point] = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        a = coords[begin]
        b = coords[end]
        direction = str(bond.GetBondDir())
        if direction == "BEGINWEDGE" and boxes[end] is None:
            suppressed_join_points.append(b)
        start_color, end_color = bond_endpoint_colors(mol, bond, bond_color_mode)
        open_end_multiple = has_visually_open_multiple_bond_end(bond, degrees, boxes)
        join_circles.extend(
            draw_bond_svg(
                parts,
                a,
                b,
                direction,
                stroke_width,
                bond_offsets(
                    mol,
                    bond,
                    coords,
                    stroke_width,
                    multi_bond_spacing,
                    aromatic_rings,
                    open_end_multiple,
                ),
                start_color,
                end_color,
                not open_end_multiple,
                degrees[begin] > 1,
                degrees[end] > 1,
                connected_center_segments(mol, bond, begin, coords, boxes),
                connected_center_segments(mol, bond, end, coords, boxes),
                boxes[begin],
                boxes[end],
            )
        )

    for point, radius, color in unique_join_circles(without_suppressed_join_circles(join_circles, suppressed_join_points)):
        parts.append(
            f'<circle cx="{point[0]:.2f}" cy="{point[1]:.2f}" r="{radius:.2f}" fill="{color}" stroke="none"/>'
        )

    parts.append(f'<g stroke="none" font-size="{font_size:.1f}" text-anchor="middle" dominant-baseline="central">')
    for idx, label in enumerate(labels):
        if not label:
            continue
        x, y = coords[idx]
        color = atom_color_hex(mol, idx, mode=bond_color_mode)
        parts.append(svg_atom_label(label, x, y, color))
    parts.append("</g>")
    if charge_placements:
        parts.append(
            f'<g stroke="none" font-size="{charge_font_size:.1f}" text-anchor="middle" dominant-baseline="central">'
        )
        for placement in charge_placements:
            x, y = placement["center"]
            color = atom_color_hex(mol, int(placement["atom_index"]), mode=bond_color_mode)
            parts.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}">{html.escape(placement["label"])}</text>')
        parts.append("</g>")
    if legend:
        parts.append(
            f'<text x="{width / 2:.2f}" y="{height - 24:.2f}" stroke="none" '
            f'font-size="{max(16, font_size * 0.8):.1f}" text-anchor="middle">{html.escape(legend)}</text>'
        )
    parts.append("</g></svg>")
    return "\n".join(parts)


def draw_bond_png(
    draw,
    a: Point,
    b: Point,
    direction: str,
    width: float,
    offsets: list[float],
    start_color: str,
    end_color: str,
    shorten_auxiliary: bool,
    start_join: bool,
    end_join: bool,
    connected_start_segments: list[tuple[Point, Point]] | None = None,
    connected_end_segments: list[tuple[Point, Point]] | None = None,
    start_box: RoundedRect | None = None,
    end_box: RoundedRect | None = None,
) -> list[JoinCircle]:
    join_circles: list[JoinCircle] = []
    line_width = max(1, int(round(width)))
    start_rgba = hex_to_rgba(start_color)
    end_rgba = hex_to_rgba(end_color)
    clipped_a, clipped_b = clip_bond_to_label_boxes(a, b, start_box, end_box)
    if direction == "BEGINWEDGE":
        normal = unit_normal(clipped_a, clipped_b)
        wedge = width * 2.7
        polygon = wedge_polygon_points(
            clipped_a,
            clipped_b,
            normal,
            wedge,
            connected_end_segments or [],
            end_join and end_box is None,
            width / 2,
        )
        if start_color == end_color:
            draw.polygon(polygon, fill=start_rgba)
        else:
            center = midpoint(clipped_a, clipped_b)
            mid_p1 = offset_point(center, normal, wedge / 2)
            mid_p2 = offset_point(center, normal, -wedge / 2)
            draw.polygon([clipped_a, mid_p1, mid_p2], fill=start_rgba)
            draw.polygon([mid_p1, *polygon[1:], mid_p2], fill=end_rgba)
        return join_circles
    if direction == "BEGINDASH":
        normal = unit_normal(clipped_a, clipped_b)
        broad_half_width = width * 2.7
        for polygon, color in hash_trapezoid_segments(
            clipped_a,
            clipped_b,
            normal,
            broad_half_width,
            width,
            start_color,
            end_color,
        ):
            draw.polygon(polygon, fill=hex_to_rgba(color))
        return join_circles

    line_segments = clipped_parallel_segments(a, b, offsets, start_box, end_box, shorten_auxiliary=shorten_auxiliary)
    extended_join_circles: list[JoinCircle] = []
    if len(offsets) > 1 and not shorten_auxiliary:
        line_segments, extended_join_circles = extend_offset_segments_to_connected_ends(
            line_segments,
            offsets,
            width,
            start_join and start_box is None,
            end_join and end_box is None,
            connected_start_segments or [],
            connected_end_segments or [],
            start_color,
            end_color,
        )
        join_circles.extend(extended_join_circles)

    for offset, (line_a, line_b) in zip(offsets, line_segments):
        draw_png_split_line(draw, line_a, line_b, line_width, start_rgba, end_rgba)
        if offset == 0.0 and not extended_join_circles:
            if start_join and start_box is None:
                join_circles.append((line_a, width / 2, start_color))
            if end_join and end_box is None:
                join_circles.append((line_b, width / 2, end_color))
    return join_circles


def fallback_png(
    mol,
    aromatic_rings: list[AtomRing],
    width: int,
    height: int,
    legend: str,
    out: Path,
    label_font_size: float | None,
    bond_width: float | None,
    structure_scale: float,
    multi_bond_spacing: float,
    bond_color_mode: str,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    coords = transform_points(mol, width, height, legend, structure_scale)
    labels = atom_labels_for_drawing(mol, coords)
    boxes: list[RoundedRect | None] = []
    degrees = atom_bond_degrees(mol)
    image = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    stroke_width = effective_bond_width(width, height, bond_width)
    font_size = int(round(effective_label_font_size(width, height, label_font_size)))
    subscript_font_size = max(8, int(round(font_size * 0.70)))
    charge_font_size = max(12, int(round(font_size * 0.64)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    try:
        subscript_font = ImageFont.truetype("DejaVuSans.ttf", subscript_font_size)
    except OSError:
        subscript_font = ImageFont.load_default()
    try:
        charge_font = ImageFont.truetype("DejaVuSans.ttf", charge_font_size)
    except OSError:
        charge_font = ImageFont.load_default()
    try:
        legend_font = ImageFont.truetype("DejaVuSans.ttf", max(16, int(font_size * 0.8)))
    except OSError:
        legend_font = ImageFont.load_default()
    for idx, label in enumerate(labels):
        if not label:
            boxes.append(None)
            continue
        x, y = coords[idx]
        left, top, right, bottom = png_atom_label_bbox(
            draw,
            label,
            (x, y),
            font,
            subscript_font,
            font_size,
            subscript_font_size,
        )
        boxes.append(padded_text_box(left, top, right, bottom, font_size))

    def png_charge_box(label: str, center: Point) -> RoundedRect:
        x, y = center
        try:
            left, top, right, bottom = draw.textbbox((x, y), label, font=charge_font, anchor="mm")
        except AttributeError:
            text_width = max(charge_font_size * 0.6, len(label) * charge_font_size * 0.58)
            text_height = charge_font_size * 0.9
            left, top, right, bottom = (
                x - text_width / 2,
                y - text_height / 2,
                x + text_width / 2,
                y + text_height / 2,
            )
        return padded_text_box(left, top, right, bottom, charge_font_size)

    charge_placements = place_charge_labels(
        mol,
        coords,
        boxes,
        width,
        height,
        charge_font_size,
        stroke_width,
        png_charge_box,
    )

    join_circles: list[JoinCircle] = []
    suppressed_join_points: list[Point] = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        a = coords[begin]
        b = coords[end]
        direction = str(bond.GetBondDir())
        if direction == "BEGINWEDGE" and boxes[end] is None:
            suppressed_join_points.append(b)
        start_color, end_color = bond_endpoint_colors(mol, bond, bond_color_mode)
        open_end_multiple = has_visually_open_multiple_bond_end(bond, degrees, boxes)
        join_circles.extend(
            draw_bond_png(
                draw,
                a,
                b,
                direction,
                stroke_width,
                bond_offsets(
                    mol,
                    bond,
                    coords,
                    stroke_width,
                    multi_bond_spacing,
                    aromatic_rings,
                    open_end_multiple,
                ),
                start_color,
                end_color,
                not open_end_multiple,
                degrees[begin] > 1,
                degrees[end] > 1,
                connected_center_segments(mol, bond, begin, coords, boxes),
                connected_center_segments(mol, bond, end, coords, boxes),
                boxes[begin],
                boxes[end],
            )
        )

    for point, radius, color in unique_join_circles(without_suppressed_join_circles(join_circles, suppressed_join_points)):
        x, y = point
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=hex_to_rgba(color))

    for idx, label in enumerate(labels):
        if not label:
            continue
        x, y = coords[idx]
        color = atom_color_rgba(mol, idx, mode=bond_color_mode)
        draw_png_atom_label(
            draw,
            (x, y),
            label,
            color,
            font,
            subscript_font,
            font_size,
            subscript_font_size,
        )

    for placement in charge_placements:
        x, y = placement["center"]
        color = atom_color_rgba(mol, int(placement["atom_index"]), mode=bond_color_mode)
        draw.text((x, y), placement["label"], fill=color, font=charge_font, anchor="mm")

    if legend:
        draw.text((width / 2, height - 24), legend, fill=BLACK_RGBA, font=legend_font, anchor="mm")
    image.save(out)


def render_with_rdkit_draw(mol, out: Path, width: int, height: int, legend: str):
    from rdkit.Chem.Draw import rdMolDraw2D

    suffix = out.suffix.lower()
    if suffix == ".svg":
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    elif suffix == ".png":
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    else:
        raise ValueError("Output extension must be .png or .svg")

    options = drawer.drawOptions()
    options.clearBackground = False
    options.addStereoAnnotation = True

    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, legend=legend)
    drawer.FinishDrawing()

    data = drawer.GetDrawingText()
    if suffix == ".svg":
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        out.write_text(data, encoding="utf-8")
    else:
        if isinstance(data, str):
            data = data.encode("latin1")
        out.write_bytes(data)


def render_with_fallback(mol, Chem, rdDepictor, out: Path, width: int, height: int, legend: str, args) -> None:
    draw_mol, aromatic_rings = prepare_fallback_mol(mol, Chem, rdDepictor, args.kekulize)
    suffix = out.suffix.lower()
    if suffix == ".svg":
        out.write_text(
            fallback_svg(
                draw_mol,
                aromatic_rings,
                width,
                height,
                legend,
                args.label_font_size,
                args.bond_width,
                args.structure_scale,
                args.multi_bond_spacing,
                args.bond_color_mode,
            ),
            encoding="utf-8",
        )
    elif suffix == ".png":
        fallback_png(
            draw_mol,
            aromatic_rings,
            width,
            height,
            legend,
            out,
            args.label_font_size,
            args.bond_width,
            args.structure_scale,
            args.multi_bond_spacing,
            args.bond_color_mode,
        )
    else:
        raise ValueError("Output extension must be .png or .svg")


def main() -> int:
    args = build_parser().parse_args()
    out = Path(args.out)
    width, height = args.size
    suffix = out.suffix.lower()
    if suffix not in {".png", ".svg"}:
        print("Output extension must be .png or .svg", file=sys.stderr)
        return 2
    if args.fallback == "off" and style_controls_requested(args):
        print(
            "Style controls and CPK bond coloring require the RDKit-coordinate fallback renderer; "
            "remove --fallback off, use --fallback only, or set --bond-color-mode mono.",
            file=sys.stderr,
        )
        return 2

    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem import rdMolDescriptors
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"RDKit is required for chemical-structure rendering: {exc}", file=sys.stderr)
        return 2

    mol = Chem.MolFromSmiles(args.smiles)
    if mol is None:
        print("RDKit could not parse --smiles. Confirm the enantiomeric SMILES.", file=sys.stderr)
        return 2

    if args.kekulize:
        mol = Chem.Mol(mol)
        try:
            Chem.Kekulize(mol)
        except Exception as exc:
            print(f"Kekulization failed: {exc}", file=sys.stderr)
            return 2

    rdDepictor.Compute2DCoords(mol)
    try:
        meta = molecule_metadata(mol, Chem, rdMolDescriptors, args, out, width, height)
        meta["validation_warnings"] = validate_metadata(meta, args)
    except Exception as exc:
        print(f"SMILES validation failed: {exc}", file=sys.stderr)
        return 2

    out.parent.mkdir(parents=True, exist_ok=True)
    render_engine = ""
    fallback_reason = ""
    try:
        force_fallback_for_style = args.fallback == "auto" and style_controls_requested(args)
        if args.fallback == "only" or force_fallback_for_style:
            render_with_fallback(mol, Chem, rdDepictor, out, width, height, args.legend, args)
            render_engine = "fallback-rdkit-coordinate"
            if force_fallback_for_style:
                fallback_reason = "style controls or CPK bond coloring requested"
        else:
            render_with_rdkit_draw(mol, out, width, height, args.legend)
            render_engine = "rdkit-native"
    except Exception as exc:
        if args.fallback == "off":
            print(f"RDKit drawing failed and fallback is off: {exc}", file=sys.stderr)
            return 2
        try:
            render_with_fallback(mol, Chem, rdDepictor, out, width, height, args.legend, args)
            render_engine = "fallback-rdkit-coordinate"
            fallback_reason = str(exc)
            print(f"Used fallback RDKit-coordinate renderer because RDKit drawing failed: {exc}", file=sys.stderr)
        except Exception as fallback_exc:
            print(f"RDKit drawing failed: {exc}", file=sys.stderr)
            print(f"Fallback renderer also failed: {fallback_exc}", file=sys.stderr)
            return 2

    meta["render_engine"] = render_engine
    meta["fallback_reason"] = fallback_reason
    write_metadata(metadata_path(out, args.metadata), meta)
    print(f"canonical_isomeric_smiles={meta['canonical_isomeric_smiles']}", file=sys.stderr)
    print(f"molecular_formula={meta['molecular_formula']} formal_charge={meta['formal_charge']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
