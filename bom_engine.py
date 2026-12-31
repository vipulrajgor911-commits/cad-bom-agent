import io
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openpyxl.styles import Font, PatternFill
from pydantic import BaseModel

# OpenCascade (OCP) imports — guarded so Streamlit Cloud can still boot for XML BOMs
try:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_ChildIterator, TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    OCP_AVAILABLE = True
    OCP_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:
    Bnd_Box = None  # type: ignore[assignment]
    BRepBndLib = None  # type: ignore[assignment]
    IFSelect_RetDone = None  # type: ignore[assignment]
    STEPCAFControl_Reader = None  # type: ignore[assignment]
    TDataStd_Name = None  # type: ignore[assignment]
    TDF_ChildIterator = None  # type: ignore[assignment]
    TDF_Label = None  # type: ignore[assignment]
    TDocStd_Document = None  # type: ignore[assignment]
    XCAFDoc_DocumentTool = None  # type: ignore[assignment]
    OCP_AVAILABLE = False
    OCP_IMPORT_ERROR = exc

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TEMPLATE_VERSION = "UNIVERSAL-BOM-V1.0-19COL"

UNIVERSAL_BOM_COLUMNS = [
    "item_no",
    "level",
    "parent_part_number",
    "part_number",
    "revision",
    "drawing_number",
    "part_name",
    "description",
    "item_type",
    "procurement_type",
    "uom",
    "qty_per_parent",
    "scrap_pct",
    "total_qty",
    "material_spec",
    "dimensions_mm",
    "unit_weight_g",
    "total_weight_g",
    "ref_designator_supplier_notes",
]

SUPPLIER_ALIAS_KEYS = (
    "supplier",
    "vendor",
    "lieferant",
    "manufacturer",
    "mfg",
    "mpn",
    "user_supplier",
    "user_vendor",
    "user_lieferant",
    "user_manufacturer",
)


class UniversalBOMRow(BaseModel):
    item_no: str
    level: int = 0
    parent_part_number: str = ""
    part_number: str
    revision: str = "-"
    drawing_number: Optional[str] = None
    part_name: str
    description: str = ""
    item_type: str = "Purchased"
    procurement_type: str = "BUY"
    uom: str = "EA"
    qty_per_parent: float = 1.0
    scrap_pct: float = 0.0
    total_qty: float = 1.0
    material_spec: str = "Unspecified"
    dimensions_mm: Optional[str] = None
    unit_weight_g: Optional[float] = None
    total_weight_g: Optional[float] = None
    supplier_name: Optional[str] = None
    unit_cost: Optional[float] = None
    ref_designator_supplier_notes: Optional[str] = None


class MultiLevelBOMOutput(BaseModel):
    top_assembly_name: str
    bom_rows: List[UniversalBOMRow]


def _extract_supplier_from_row(row_data: dict) -> Optional[str]:
    for key, val in row_data.items():
        if not isinstance(val, str):
            continue
        cleaned = val.strip()
        if not cleaned:
            continue
        norm_key = key.strip().lower()
        if norm_key in SUPPLIER_ALIAS_KEYS or any(
            alias in norm_key for alias in ("supplier", "vendor", "lieferant", "mfg", "mpn")
        ):
            return cleaned
    return None


def parse_epdm_xml(xml_path: str) -> dict:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bom_node = root.find(".//bom")
    if bom_node is None:
        return {}

    col_map = {}
    for col in bom_node.findall("./bomheader/bomcol"):
        col_no = col.attrib.get("col_no")
        if col_no is not None:
            col_map[col_no] = col.attrib.get("name", f"col_{col_no}")

    xml_parts = {}
    for row in bom_node.findall("./bomrow"):
        raw_path = row.attrib.get("path", "")
        base_name = os.path.splitext(os.path.basename(raw_path))[0].strip().lower()

        try:
            row_no = int(row.attrib.get("row_no", "-1"))
        except ValueError:
            row_no = -1

        row_data: Dict[str, Any] = {
            "row_no": row_no,
            "document_id": row.attrib.get("document_id"),
            "original_path": raw_path,
            "is_subassembly": raw_path.lower().endswith(".sldasm"),
        }
        for cell in row.findall("./bomcell"):
            col_no = cell.attrib.get("col_no")
            if col_no is None:
                continue
            col_name = col_map.get(col_no, f"col_{col_no}")
            row_data[col_name] = cell.attrib.get("value", "").strip()

        extracted_supplier = _extract_supplier_from_row(row_data)
        if extracted_supplier:
            row_data["supplier_name"] = extracted_supplier

        if base_name:
            xml_parts[base_name] = row_data
    return xml_parts


def parse_step_hierarchy(step_path: str, xml_lookup: dict) -> tuple[list, list[str]]:
    if not OCP_AVAILABLE:
        raise RuntimeError(
            "STEP/STP parsing is unavailable in this environment because OpenCascade (OCP) "
            f"could not be imported ({OCP_IMPORT_ERROR}). Upload an .xml BOM file here, "
            "or parse STEP files locally/in a container with libGL.so.1."
        )

    warnings: list[str] = []
    doc = TDocStd_Document("MDTV-XCAF")
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)

    read_status = reader.ReadFile(step_path)
    if read_status != IFSelect_RetDone:
        raise RuntimeError(f"STEP ReadFile failed with status {read_status} for '{step_path}'.")

    if not reader.Transfer(doc):
        raise RuntimeError(f"STEP Transfer failed for '{step_path}'.")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def get_label_name(label: TDF_Label) -> str:
        name_attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), name_attr):
            name = name_attr.Get().ToExtString().strip()
            if name:
                return name
        return "Unnamed"

    def get_bbox_str(label: TDF_Label, part_name: str) -> str:
        shape = shape_tool.GetShape_s(label)
        if shape.IsNull():
            warnings.append(f"Null shape for STEP component '{part_name}'.")
            return "N/A"
        bbox = Bnd_Box()
        BRepBndLib.Add_s(shape, bbox)
        if bbox.IsVoid():
            warnings.append(f"Void bounding box for STEP component '{part_name}'.")
            return "N/A"
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
        return f"{xmax - xmin:.1f} x {ymax - ymin:.1f} x {zmax - zmin:.1f}"

    def build_node(label: TDF_Label, level: int = 0) -> dict:
        if shape_tool.IsReference_s(label):
            ref_label = TDF_Label()
            shape_tool.GetReferredShape_s(label, ref_label)
            return build_node(ref_label, level)

        raw_name = get_label_name(label)
        clean_key = raw_name.lower()
        is_assy = shape_tool.IsAssembly_s(label)

        node = {
            "step_name": raw_name,
            "level": level,
            "is_assembly": is_assy,
            "bbox_mm": get_bbox_str(label, raw_name) if not is_assy else "Sub-Assembly",
            "xml_metadata": xml_lookup.get(clean_key, {}),
            "children": [],
        }

        if is_assy:
            child_instances = []
            it = TDF_ChildIterator(label, False)
            while it.More():
                child_label = it.Value()
                if shape_tool.IsComponent_s(child_label):
                    child_instances.append(build_node(child_label, level + 1))
                it.Next()

            grouped_children = {}
            for child in child_instances:
                c_key = child["step_name"].lower()
                if c_key not in grouped_children:
                    child["step_qty_in_parent"] = 1
                    grouped_children[c_key] = child
                else:
                    grouped_children[c_key]["step_qty_in_parent"] += 1

            node["children"] = list(grouped_children.values())

        return node

    root_nodes = []
    root_it = TDF_ChildIterator(shape_tool.Label(), False)
    while root_it.More():
        lbl = root_it.Value()
        if shape_tool.IsFree_s(lbl) and (
            shape_tool.IsAssembly_s(lbl) or shape_tool.IsSimpleShape_s(lbl)
        ):
            root_nodes.append(build_node(lbl, level=0))
        root_it.Next()

    return root_nodes, warnings


def _item_sort_key(item_no: str) -> tuple:
    parts = []
    for seg in str(item_no).split("."):
        try:
            parts.append((0, int(seg)))
        except ValueError:
            parts.append((1, seg))
    return tuple(parts)


def _sanitize_supplier_value(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    cleaned = val.strip()
    lowered = cleaned.lower()
    if not cleaned or lowered.startswith(("xml only mode", "step only mode", "step + xml")):
        return None
    return cleaned


def reconcile_universal_bom(
    bom: MultiLevelBOMOutput,
    include_scrap_in_rollup: bool = False,
) -> MultiLevelBOMOutput:
    """Deterministically reconcile hierarchy depth, total_qty, total_weight_g, and supplier/cost fields."""
    rows = [r.model_copy() for r in bom.bom_rows]
    rows.sort(key=lambda r: _item_sort_key(r.item_no))

    item_to_total: Dict[str, float] = {}
    item_to_part_no: Dict[str, str] = {}

    for r in rows:
        segments = str(r.item_no).split(".")
        r.level = max(0, len(segments) - 1)

        parent_total = 1.0
        if len(segments) > 1:
            parent_item = ".".join(segments[:-1])
            parent_total = item_to_total.get(parent_item, 1.0)
            if not r.parent_part_number and parent_item in item_to_part_no:
                r.parent_part_number = item_to_part_no[parent_item]
        elif not r.parent_part_number:
            r.parent_part_number = bom.top_assembly_name

        base_qty = max(0.0, float(r.qty_per_parent))
        scrap_factor = (
            1.0 + max(0.0, float(r.scrap_pct)) / 100.0
            if include_scrap_in_rollup
            else 1.0
        )
        r.total_qty = round(base_qty * parent_total * scrap_factor, 4)

        if r.unit_weight_g is not None:
            r.total_weight_g = round(float(r.unit_weight_g) * r.total_qty, 2)
        else:
            r.total_weight_g = None

        r.supplier_name = _sanitize_supplier_value(r.supplier_name)
        if r.unit_cost is not None:
            r.unit_cost = round(max(0.0, float(r.unit_cost)), 2)

        item_to_total[r.item_no] = r.total_qty
        item_to_part_no[r.item_no] = r.part_number

    return MultiLevelBOMOutput(top_assembly_name=bom.top_assembly_name, bom_rows=rows)


def generate_indented_bom(
    step_path: Optional[str] = None,
    xml_path: Optional[str] = None,
    model_name: Optional[str] = None,
    include_scrap_in_rollup: bool = False,
) -> tuple[MultiLevelBOMOutput, dict]:
    if not step_path and not xml_path:
        raise ValueError("At least one file (.step/.stp or .xml) must be provided.")

    xml_lookup = parse_epdm_xml(xml_path) if xml_path else {}
    step_warnings: list[str] = []
    assembly_tree: list = []

    if step_path:
        assembly_tree, step_warnings = parse_step_hierarchy(step_path, xml_lookup)

    if step_path and xml_path:
        mode = "STEP + XML Combined"
        payload = {
            "mode": mode,
            "step_hierarchy": assembly_tree,
            "step_warnings": step_warnings,
        }
    elif step_path:
        mode = "STEP Only"
        payload = {
            "mode": mode,
            "step_hierarchy": assembly_tree,
            "step_warnings": step_warnings,
        }
    else:
        mode = "XML Only"
        payload = {"mode": mode, "xml_rows": list(xml_lookup.values())}

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    system_instruction = f"""
    You are a Senior Manufacturing, PLM & CAD Data Engineer.
    Produce a universal Multi-Level BOM adhering strictly to these 19 canonical columns:
    {", ".join(UNIVERSAL_BOM_COLUMNS)}
    Also populate `supplier_name` and `unit_cost` when present in the source data.

    Rules:
    1. Exclude the root top-level assembly from `bom_rows` and set `top_assembly_name`.
    2. Use dotted `item_no` (`1`, `2`, `2.1`, `2.1.1`) and matching `level` (`0` = direct child of top assembly, `1` = sub-assembly child, etc.).
    3. Set `parent_part_number` to the immediate parent's `part_number` (or `top_assembly_name` for level 0).
    4. Normalize `item_type` to one of: Assembly, Sub-Assembly, Manufactured, Purchased, Fastener, Raw Material, Consumable, PCB/Electronic.
    5. Normalize `procurement_type` to one of: MAKE, BUY, SUBCONTRACT, PHANTOM.
    6. Normalize `uom` to one of: EA, MM, M, KG, G, L, SET, ROLL.
    7. Map XML/PDM aliases cleanly (Artikelnummer/PartNo -> part_number, Bezeichnung1 -> part_name, Menge -> qty_per_parent, USER_Material -> material_spec, USER_Gewicht -> unit_weight_g, Rev/Revision -> revision, Lieferant/Supplier/Vendor/MPN -> supplier_name).
    8. Never put ingestion mode labels ("XML Only mode", "STEP Only", CAD configuration names, or diagnostics) into `supplier_name`. Use `null` if no supplier/vendor is explicitly stated. Keep `ref_designator_supplier_notes` strictly for reference designators or concise engineering notes.
    """

    active_model = model_name or DEFAULT_GEMINI_MODEL
    response = client.models.generate_content(
        model=active_model,
        contents=json.dumps(payload, indent=2),
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=MultiLevelBOMOutput,
            temperature=0.1,
        ),
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response while generating the BOM.")

    raw_bom = MultiLevelBOMOutput.model_validate_json(response.text)

    # Preserve XML-extracted supplier names when the model leaves them blank
    if xml_lookup:
        for row in raw_bom.bom_rows:
            if not _sanitize_supplier_value(row.supplier_name):
                lookup = xml_lookup.get(row.part_name.strip().lower()) or xml_lookup.get(
                    row.part_number.strip().lower()
                )
                if lookup and lookup.get("supplier_name"):
                    row.supplier_name = lookup["supplier_name"]

    bom_output = reconcile_universal_bom(
        raw_bom, include_scrap_in_rollup=include_scrap_in_rollup
    )
    return bom_output, payload


def build_bom_tree(bom: MultiLevelBOMOutput) -> List[Dict[str, Any]]:
    nodes_by_item: Dict[str, Dict[str, Any]] = {}
    roots: List[Dict[str, Any]] = []

    for r in bom.bom_rows:
        nodes_by_item[r.item_no] = {"row": r, "children": []}

    for r in bom.bom_rows:
        node = nodes_by_item[r.item_no]
        segments = str(r.item_no).split(".")
        parent_item = ".".join(segments[:-1]) if len(segments) > 1 else ""
        if parent_item and parent_item in nodes_by_item:
            nodes_by_item[parent_item]["children"].append(node)
        else:
            roots.append(node)

    return roots


def bom_to_dataframe(
    bom: MultiLevelBOMOutput,
    view_mode: str = "Multi-Level",
    indent_display: bool = True,
) -> pd.DataFrame:
    extra_cols = ["supplier_name", "unit_cost"]
    all_cols = UNIVERSAL_BOM_COLUMNS + extra_cols
    if not bom.bom_rows:
        return pd.DataFrame(columns=all_cols)

    if view_mode == "Single-Level":
        rows = [r.model_dump() for r in bom.bom_rows if r.level == 0]
        return pd.DataFrame(rows, columns=all_cols)

    if view_mode == "Flattened":
        grouped: Dict[str, Dict[str, Any]] = {}
        for r in bom.bom_rows:
            if r.item_type.strip().lower() in ("assembly", "sub-assembly"):
                continue
            key = r.part_number.strip().lower()
            if key not in grouped:
                grouped[key] = {
                    "item_no": str(len(grouped) + 1),
                    "level": 0,
                    "parent_part_number": bom.top_assembly_name,
                    "part_number": r.part_number,
                    "revision": r.revision,
                    "drawing_number": r.drawing_number,
                    "part_name": r.part_name,
                    "description": r.description,
                    "item_type": r.item_type,
                    "procurement_type": r.procurement_type,
                    "uom": r.uom,
                    "qty_per_parent": r.total_qty,
                    "scrap_pct": r.scrap_pct,
                    "total_qty": r.total_qty,
                    "material_spec": r.material_spec,
                    "dimensions_mm": r.dimensions_mm,
                    "unit_weight_g": r.unit_weight_g,
                    "total_weight_g": round((r.unit_weight_g or 0.0) * r.total_qty, 2)
                    if r.unit_weight_g is not None
                    else None,
                    "supplier_name": r.supplier_name,
                    "unit_cost": r.unit_cost,
                    "ref_designator_supplier_notes": r.ref_designator_supplier_notes,
                }
            else:
                g = grouped[key]
                g["total_qty"] = round(g["total_qty"] + r.total_qty, 4)
                g["qty_per_parent"] = g["total_qty"]
                if g["unit_weight_g"] is not None:
                    g["total_weight_g"] = round(g["unit_weight_g"] * g["total_qty"], 2)
                if not g.get("supplier_name") and r.supplier_name:
                    g["supplier_name"] = r.supplier_name
                if g.get("unit_cost") is None and r.unit_cost is not None:
                    g["unit_cost"] = r.unit_cost
                if r.ref_designator_supplier_notes:
                    existing = g.get("ref_designator_supplier_notes") or ""
                    if r.ref_designator_supplier_notes not in existing:
                        g["ref_designator_supplier_notes"] = (
                            f"{existing} | {r.ref_designator_supplier_notes}".strip(" |")
                        )
        return pd.DataFrame(list(grouped.values()), columns=all_cols)

    rows = []
    for r in bom.bom_rows:
        row_dict = r.model_dump()
        if indent_display and r.level > 0:
            prefix = "    " * r.level + "↳ "
            row_dict["part_name"] = f"{prefix}{r.part_name}"
        rows.append(row_dict)
    return pd.DataFrame(rows, columns=all_cols)


def bom_to_excel_bytes(bom: MultiLevelBOMOutput, source_mode: str = "N/A") -> bytes:
    buffer = io.BytesIO()
    bold_font = Font(bold=True)
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F3A5F", end_color="1F3A5F", fill_type="solid")
    subassy_fill = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        sheets = [
            ("Multi-Level", "Universal_Multi_Level", True),
            ("Single-Level", "Single_Level", False),
            ("Flattened", "Flattened_Rollup", False),
        ]

        for mode, sheet_name, indent_flag in sheets:
            full_df = bom_to_dataframe(bom, view_mode=mode, indent_display=indent_flag)
            df = full_df[UNIVERSAL_BOM_COLUMNS]
            df.to_excel(writer, index=False, sheet_name=sheet_name, startrow=3)
            ws = writer.sheets[sheet_name]

            ws["A1"] = f"Assembly: {bom.top_assembly_name}"
            ws["C1"] = f"Source: {source_mode}"
            ws["F1"] = f"Template: {TEMPLATE_VERSION}"
            ws["I1"] = f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}"
            ws["A1"].font = bold_font

            for col_idx in range(1, len(UNIVERSAL_BOM_COLUMNS) + 1):
                hcell = ws.cell(row=4, column=col_idx)
                hcell.font = header_font
                hcell.fill = header_fill

            if mode == "Multi-Level":
                for idx, r in enumerate(bom.bom_rows, start=5):
                    if r.item_type.strip().lower() in ("assembly", "sub-assembly"):
                        for col_idx in range(1, len(UNIVERSAL_BOM_COLUMNS) + 1):
                            cell = ws.cell(row=idx, column=col_idx)
                            cell.font = bold_font
                            cell.fill = subassy_fill

        legend_rows = [
            {"Field": "template_version", "Allowed Values / Rule": TEMPLATE_VERSION},
            {"Field": "column_count", "Allowed Values / Rule": "19 fixed canonical columns"},
            {
                "Field": "item_type",
                "Allowed Values / Rule": "Assembly, Sub-Assembly, Manufactured, Purchased, Fastener, Raw Material, Consumable, PCB/Electronic",
            },
            {
                "Field": "procurement_type",
                "Allowed Values / Rule": "MAKE, BUY, SUBCONTRACT, PHANTOM",
            },
            {
                "Field": "uom",
                "Allowed Values / Rule": "EA, MM, M, KG, G, L, SET, ROLL",
            },
        ]
        pd.DataFrame(legend_rows).to_excel(writer, index=False, sheet_name="Template_Legend")

    return buffer.getvalue()


def add_row_to_bom(
    bom: MultiLevelBOMOutput,
    part_name: str,
    qty_per_parent: float = 1.0,
    part_number: Optional[str] = None,
    parent_item_no: Optional[str] = None,
    revision: str = "-",
    drawing_number: Optional[str] = None,
    description: str = "",
    item_type: str = "Purchased",
    procurement_type: str = "BUY",
    uom: str = "EA",
    scrap_pct: float = 0.0,
    material_spec: str = "Unspecified",
    dimensions_mm: Optional[str] = None,
    unit_weight_g: Optional[float] = None,
    supplier_name: Optional[str] = None,
    unit_cost: Optional[float] = None,
    notes: str = "Added via BOM Agent",
    include_scrap_in_rollup: bool = False,
) -> tuple[MultiLevelBOMOutput, str]:
    rows = [r.model_copy() for r in bom.bom_rows]

    if parent_item_no:
        parent_row = next((r for r in rows if r.item_no == str(parent_item_no)), None)
        if not parent_row:
            raise ValueError(f"Parent item_no '{parent_item_no}' not found in BOM.")
        prefix = f"{parent_item_no}."
        sibling_nums = []
        for r in rows:
            if r.item_no.startswith(prefix):
                rest = r.item_no[len(prefix) :]
                if "." not in rest and rest.isdigit():
                    sibling_nums.append(int(rest))
        next_idx = max(sibling_nums, default=0) + 1
        new_item_no = f"{parent_item_no}.{next_idx}"
        parent_pn = parent_row.part_number
        new_level = parent_row.level + 1
    else:
        top_nums = [int(r.item_no) for r in rows if "." not in r.item_no and r.item_no.isdigit()]
        next_idx = max(top_nums, default=0) + 1
        new_item_no = str(next_idx)
        parent_pn = bom.top_assembly_name
        new_level = 0

    resolved_pn = (part_number or "").strip() or f"CUSTOM-{new_item_no.replace('.', '-')}"

    new_row = UniversalBOMRow(
        item_no=new_item_no,
        level=new_level,
        parent_part_number=parent_pn,
        part_number=resolved_pn,
        revision=revision,
        drawing_number=drawing_number,
        part_name=part_name.strip(),
        description=description.strip() or part_name.strip(),
        item_type=item_type,
        procurement_type=procurement_type,
        uom=uom,
        qty_per_parent=float(qty_per_parent),
        scrap_pct=float(scrap_pct),
        total_qty=float(qty_per_parent),
        material_spec=material_spec,
        dimensions_mm=dimensions_mm,
        unit_weight_g=unit_weight_g,
        supplier_name=_sanitize_supplier_value(supplier_name),
        unit_cost=unit_cost,
        ref_designator_supplier_notes=notes,
    )
    rows.append(new_row)
    updated = reconcile_universal_bom(
        MultiLevelBOMOutput(top_assembly_name=bom.top_assembly_name, bom_rows=rows),
        include_scrap_in_rollup=include_scrap_in_rollup,
    )
    return updated, f"Added Item {new_item_no}: '{new_row.part_name}' (PN: {resolved_pn}, Qty: {qty_per_parent} {uom})."


def update_row_in_bom(
    bom: MultiLevelBOMOutput,
    item_no: str,
    updates: Dict[str, Any],
    include_scrap_in_rollup: bool = False,
) -> tuple[MultiLevelBOMOutput, str]:
    rows = [r.model_copy() for r in bom.bom_rows]
    target = next((r for r in rows if r.item_no == str(item_no)), None)
    if not target:
        raise ValueError(f"Item '{item_no}' not found in BOM.")

    allowed_fields = {
        "part_number",
        "revision",
        "drawing_number",
        "part_name",
        "description",
        "item_type",
        "procurement_type",
        "uom",
        "qty_per_parent",
        "scrap_pct",
        "material_spec",
        "dimensions_mm",
        "unit_weight_g",
        "supplier_name",
        "unit_cost",
        "ref_designator_supplier_notes",
    }
    applied = []
    for k, v in updates.items():
        if k in allowed_fields and v is not None:
            if k == "supplier_name":
                v = _sanitize_supplier_value(str(v))
            setattr(target, k, v)
            applied.append(f"{k}={v}")

    if not applied:
        return bom, f"No valid fields changed for Item {item_no}."

    updated = reconcile_universal_bom(
        MultiLevelBOMOutput(top_assembly_name=bom.top_assembly_name, bom_rows=rows),
        include_scrap_in_rollup=include_scrap_in_rollup,
    )
    return updated, f"Updated Item {item_no} ({target.part_name}): {', '.join(applied)}."


def remove_row_from_bom(
    bom: MultiLevelBOMOutput,
    item_no: str,
    include_scrap_in_rollup: bool = False,
) -> tuple[MultiLevelBOMOutput, str]:
    target_str = str(item_no)
    kept = [
        r.model_copy()
        for r in bom.bom_rows
        if r.item_no != target_str and not r.item_no.startswith(f"{target_str}.")
    ]
    removed_count = len(bom.bom_rows) - len(kept)
    if removed_count == 0:
        raise ValueError(f"Item '{item_no}' not found in BOM.")

    updated = reconcile_universal_bom(
        MultiLevelBOMOutput(top_assembly_name=bom.top_assembly_name, bom_rows=kept),
        include_scrap_in_rollup=include_scrap_in_rollup,
    )
    return updated, f"Removed Item {target_str} ({removed_count} row(s) removed)."


def build_zoho_crm_payload(
    bom: MultiLevelBOMOutput,
    subform_api_name: str = "BOM_Line_Items",
    assembly_field_api_name: str = "Name",
) -> dict:
    """Build a ready-to-POST Zoho CRM v7 record payload with subform line items."""
    line_items = []
    for r in bom.bom_rows:
        line_items.append(
            {
                "Item_No": r.item_no,
                "Level": r.level,
                "Parent_Part_Number": r.parent_part_number,
                "Part_Number": r.part_number,
                "Revision": r.revision,
                "Drawing_Number": r.drawing_number or "",
                "Part_Name": r.part_name,
                "Description": r.description,
                "Item_Type": r.item_type,
                "Procurement_Type": r.procurement_type,
                "UOM": r.uom,
                "Qty_Per_Parent": r.qty_per_parent,
                "Scrap_Pct": r.scrap_pct,
                "Total_Qty": r.total_qty,
                "Material_Spec": r.material_spec,
                "Dimensions_MM": r.dimensions_mm or "",
                "Unit_Weight_G": r.unit_weight_g,
                "Total_Weight_G": r.total_weight_g,
                "Supplier_Name": r.supplier_name or "",
                "Unit_Cost": r.unit_cost,
                "Notes": r.ref_designator_supplier_notes or "",
            }
        )
    return {
        "data": [
            {
                assembly_field_api_name: bom.top_assembly_name,
                "Total_Line_Items": len(bom.bom_rows),
                subform_api_name: line_items,
            }
        ]
    }


def push_bom_to_zoho_crm(
    bom: MultiLevelBOMOutput,
    access_token: str,
    api_domain: str = "https://www.zohoapis.in",
    module_api_name: str = "BOMs",
    subform_api_name: str = "BOM_Line_Items",
) -> dict:
    """Execute live POST to Zoho CRM custom module."""
    if not access_token:
        raise ValueError("Zoho CRM Access Token is required.")

    url = f"{api_domain.rstrip('/')}/crm/v7/{module_api_name}"
    headers = {
        "Authorization": f"Zoho-oauthtoken {access_token.strip()}",
        "Content-Type": "application/json",
    }
    payload = build_zoho_crm_payload(bom, subform_api_name=subform_api_name)
    resp = requests.post(url, headers=headers, json=payload, timeout=20)
    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {"raw": resp.text}
    if resp.status_code not in (200, 201, 202):
        raise RuntimeError(f"Zoho CRM API Error ({resp.status_code}): {data}")
    return data
