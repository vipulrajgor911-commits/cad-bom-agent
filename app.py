import json
import os
import tempfile
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from bom_engine import (
    DEFAULT_GEMINI_MODEL,
    OCP_AVAILABLE,
    TEMPLATE_VERSION,
    UNIVERSAL_BOM_COLUMNS,
    add_row_to_bom,
    bom_to_dataframe,
    bom_to_excel_bytes,
    build_bom_tree,
    build_zoho_crm_payload,
    generate_indented_bom,
    push_bom_to_zoho_crm,
    remove_row_from_bom,
    update_row_in_bom,
)

load_dotenv()

st.set_page_config(page_title="Universal CAD-to-BOM AI Agent", layout="wide")


def _get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip()


gemini_api_key = _get_secret_or_env("GEMINI_API_KEY", "")
if gemini_api_key:
    os.environ["GEMINI_API_KEY"] = gemini_api_key

model_name = (
    _get_secret_or_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL
)

# --- Session State ---
if "bom_data" not in st.session_state:
    st.session_state.bom_data = None
if "bom_history" not in st.session_state:
    st.session_state.bom_history = []
if "source_mode" not in st.session_state:
    st.session_state.source_mode = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Sidebar ---
with st.sidebar:
    st.header("Agent Setup")
    agent_name = st.text_input("Agent Name", value="Forge").strip() or "Forge"

    response_style = st.selectbox(
        "Agent Verbosity",
        options=["Concise (1-3 lines)", "Bullets only", "Detailed"],
        index=0,
    )

    include_scrap = st.checkbox(
        "Include scrap_pct in total_qty rollup",
        value=False,
        help="Enable for MBOM/Costing rollups; keep off for strict EBOM counts.",
    )

    if not gemini_api_key:
        st.warning("`GEMINI_API_KEY` is not set in Streamlit Secrets or environment.")

    st.divider()
    st.header("Upload CAD / BOM File(s)")
    if not OCP_AVAILABLE:
        st.caption(
            "STEP/STP parsing is disabled in this cloud environment; XML BOM mode is active."
        )

    allowed_types = ["step", "stp", "xml"] if OCP_AVAILABLE else ["xml"]
    uploader_label = (
        "Drop .step, .stp, or .xml files here"
        if OCP_AVAILABLE
        else "Drop .xml BOM file here"
    )
    raw_upload = st.file_uploader(
        uploader_label,
        type=allowed_types,
        accept_multiple_files=OCP_AVAILABLE,
    )
    if raw_upload is None:
        uploaded_files = []
    elif isinstance(raw_upload, list):
        uploaded_files = raw_upload
    else:
        uploaded_files = [raw_upload]

    step_file = (
        next(
            (f for f in uploaded_files if f.name.lower().endswith((".step", ".stp"))),
            None,
        )
        if OCP_AVAILABLE
        else None
    )
    xml_file = next(
        (f for f in uploaded_files if f.name.lower().endswith(".xml")),
        None,
    )

    if step_file and xml_file:
        st.success(
            f"Mode: **STEP + XML Combined**\n- `{step_file.name}`\n- `{xml_file.name}`"
        )
    elif step_file:
        st.info(f"Mode: **STEP Only**\n- `{step_file.name}`")
    elif xml_file:
        st.info(f"Mode: **XML Only**\n- `{xml_file.name}`")

    has_valid_file = bool(step_file or xml_file)
    process_btn = st.button(
        "Generate Universal BOM",
        type="primary",
        disabled=not (has_valid_file and bool(gemini_api_key)),
        use_container_width=True,
    )

    st.divider()
    with st.expander("Zoho CRM Connection (Optional)", expanded=False):
        zoho_domain = st.selectbox(
            "Zoho API Domain",
            options=[
                "https://www.zohoapis.in",
                "https://www.zohoapis.com",
                "https://www.zohoapis.eu",
                "https://www.zohoapis.com.au",
            ],
            index=0,
        )
        zoho_module = st.text_input("Custom Module API Name", value="BOMs")
        zoho_subform = st.text_input("Subform API Name", value="BOM_Line_Items")
        zoho_token = st.text_input(
            "Zoho OAuth Access Token",
            value=_get_secret_or_env("ZOHO_CRM_ACCESS_TOKEN", ""),
            type="password",
            help="Paste an active Zoho CRM OAuth token with ZohoCRM.modules.ALL scope.",
        )

st.title(f"{agent_name} — Universal CAD-to-BOM AI Agent")
st.caption(
    f"Template: `{TEMPLATE_VERSION}` · Multi-Level, Single-Level & Flattened BOMs with live agent editing and Zoho CRM sync."
)


def _render_bom_tree(nodes: list[dict]) -> None:
    for node in nodes:
        r = node["row"]
        children = node["children"]
        label = (
            f"{r.item_no} · **{r.part_name}** (`{r.part_number}`) — "
            f"{r.item_type} | {r.procurement_type} | x{r.qty_per_parent} {r.uom} "
            f"(Total: {r.total_qty} {r.uom})"
        )
        if children:
            with st.expander(label, expanded=True):
                _render_bom_tree(children)
        else:
            st.markdown(f"- {label}")


def _clean_supplier_text(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    cleaned = str(val).strip()
    lowered = cleaned.lower()
    if not cleaned or lowered.startswith(("xml only mode", "step only mode", "step + xml")):
        return "—"
    return cleaned


def _to_compact_bom_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "ITEM NUMBER",
        "ITEM NAME",
        "DESCRIPTION",
        "QUANTITY",
        "UNITS",
        "CATEGORY",
        "ASSEMBLY PHASE",
        "SOURCE / SUPPLIER",
        "UNIT COST",
        "TOTAL PART COST",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    def _phase(lvl: object) -> str:
        try:
            n = int(lvl)
            return "Top Level" if n == 0 else f"Level {n}"
        except (TypeError, ValueError):
            return "—"

    qty_series = pd.to_numeric(df.get("total_qty"), errors="coerce")
    unit_cost_series = pd.to_numeric(
        df.get("unit_cost", pd.Series([None] * len(df), index=df.index)),
        errors="coerce",
    )

    unit_cost_display = []
    total_cost_display = []
    for q, uc in zip(qty_series, unit_cost_series):
        if pd.notna(uc):
            unit_cost_display.append(f"{float(uc):.2f}")
            if pd.notna(q):
                total_cost_display.append(f"{float(q) * float(uc):.2f}")
            else:
                total_cost_display.append("—")
        else:
            unit_cost_display.append("—")
            total_cost_display.append("—")

    supplier_src = (
        df["supplier_name"]
        if "supplier_name" in df.columns
        else pd.Series([None] * len(df), index=df.index)
    )

    return pd.DataFrame(
        {
            "ITEM NUMBER": df.get("item_no", ""),
            "ITEM NAME": df.get("part_name", ""),
            "DESCRIPTION": df.get("description", ""),
            "QUANTITY": qty_series,
            "UNITS": df.get("uom", ""),
            "CATEGORY": df.get("item_type", ""),
            "ASSEMBLY PHASE": df.get("level", pd.Series([""] * len(df))).apply(_phase),
            "SOURCE / SUPPLIER": supplier_src.apply(_clean_supplier_text),
            "UNIT COST": unit_cost_display,
            "TOTAL PART COST": total_cost_display,
        }
    )


# --- Backend Processing ---
if process_btn and has_valid_file:
    with st.spinner(f"Analyzing file(s) with {model_name}..."):
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                step_path = None
                if step_file:
                    step_path = os.path.join(tmpdir, os.path.basename(step_file.name))
                    with open(step_path, "wb") as f:
                        f.write(step_file.getbuffer())

                xml_path = None
                if xml_file:
                    xml_path = os.path.join(tmpdir, os.path.basename(xml_file.name))
                    with open(xml_path, "wb") as f:
                        f.write(xml_file.getbuffer())

                bom_output, payload = generate_indented_bom(
                    step_path=step_path,
                    xml_path=xml_path,
                    model_name=model_name,
                    include_scrap_in_rollup=include_scrap,
                )
                st.session_state.bom_data = bom_output
                st.session_state.bom_history = []
                st.session_state.source_mode = payload.get("mode")
                st.session_state.chat_history = []
        except Exception as e:
            st.error(f"Error processing file: {e}")


# --- Agent Tool Definitions (Live Mutation of Active BOM) ---
def _build_agent_tools(mutated_flag: dict):
    def add_bom_item(
        part_name: str,
        qty_per_parent: float = 1.0,
        part_number: str = "",
        parent_item_no: str = "",
        revision: str = "-",
        drawing_number: str = "",
        description: str = "",
        item_type: str = "Purchased",
        procurement_type: str = "BUY",
        uom: str = "EA",
        material_spec: str = "Unspecified",
        dimensions_mm: str = "",
        unit_weight_g: Optional[float] = None,
        supplier_name: str = "",
        unit_cost: Optional[float] = None,
        notes: str = "Added via BOM Agent",
    ) -> str:
        """Add a new component or sub-assembly to the live BOM and recalculate rollups."""
        st.session_state.bom_history.append(st.session_state.bom_data.model_copy(deep=True))
        updated, msg = add_row_to_bom(
            st.session_state.bom_data,
            part_name=part_name,
            qty_per_parent=qty_per_parent,
            part_number=part_number or None,
            parent_item_no=parent_item_no or None,
            revision=revision,
            drawing_number=drawing_number or None,
            description=description,
            item_type=item_type,
            procurement_type=procurement_type,
            uom=uom,
            material_spec=material_spec,
            dimensions_mm=dimensions_mm or None,
            unit_weight_g=unit_weight_g,
            supplier_name=supplier_name or None,
            unit_cost=unit_cost,
            notes=notes,
            include_scrap_in_rollup=include_scrap,
        )
        st.session_state.bom_data = updated
        mutated_flag["changed"] = True
        return msg

    def update_bom_item(
        item_no: str,
        part_name: Optional[str] = None,
        part_number: Optional[str] = None,
        qty_per_parent: Optional[float] = None,
        material_spec: Optional[str] = None,
        unit_weight_g: Optional[float] = None,
        supplier_name: Optional[str] = None,
        unit_cost: Optional[float] = None,
        procurement_type: Optional[str] = None,
        item_type: Optional[str] = None,
        revision: Optional[str] = None,
        dimensions_mm: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> str:
        """Update fields of an existing BOM line item identified by item_no (e.g. '1', '2.1')."""
        st.session_state.bom_history.append(st.session_state.bom_data.model_copy(deep=True))
        updates = {
            "part_name": part_name,
            "part_number": part_number,
            "qty_per_parent": qty_per_parent,
            "material_spec": material_spec,
            "unit_weight_g": unit_weight_g,
            "supplier_name": supplier_name,
            "unit_cost": unit_cost,
            "procurement_type": procurement_type,
            "item_type": item_type,
            "revision": revision,
            "dimensions_mm": dimensions_mm,
            "ref_designator_supplier_notes": notes,
        }
        updated, msg = update_row_in_bom(
            st.session_state.bom_data,
            item_no=item_no,
            updates=updates,
            include_scrap_in_rollup=include_scrap,
        )
        st.session_state.bom_data = updated
        mutated_flag["changed"] = True
        return msg

    def remove_bom_item(item_no: str) -> str:
        """Remove a BOM line item (and any nested children) by item_no."""
        st.session_state.bom_history.append(st.session_state.bom_data.model_copy(deep=True))
        updated, msg = remove_row_from_bom(
            st.session_state.bom_data,
            item_no=item_no,
            include_scrap_in_rollup=include_scrap,
        )
        st.session_state.bom_data = updated
        mutated_flag["changed"] = True
        return msg

    def push_to_zoho_crm() -> str:
        """Push the current live BOM directly into Zoho CRM using configured sidebar credentials."""
        if not zoho_token:
            return (
                "Zoho OAuth Access Token is missing in the sidebar. "
                "Open 'Zoho CRM Connection' in the sidebar, paste an access token, or download the Zoho JSON payload."
            )
        res = push_bom_to_zoho_crm(
            st.session_state.bom_data,
            access_token=zoho_token,
            api_domain=zoho_domain,
            module_api_name=zoho_module,
            subform_api_name=zoho_subform,
        )
        return f"Successfully pushed '{st.session_state.bom_data.top_assembly_name}' to Zoho CRM ({zoho_module}): {json.dumps(res)}"

    return [add_bom_item, update_bom_item, remove_bom_item, push_to_zoho_crm]


# --- Main Workspace ---
if st.session_state.bom_data:
    bom = st.session_state.bom_data

    col1, col2, col3, col4, col5 = st.columns([2.6, 1.1, 0.9, 1.2, 1.2])
    with col1:
        st.subheader(f"Assembly: {bom.top_assembly_name}")
    with col2:
        st.metric("Source Mode", st.session_state.source_mode or "N/A")
    with col3:
        st.metric("Line Items", len(bom.bom_rows))
    with col4:
        excel_bytes = bom_to_excel_bytes(
            bom, source_mode=st.session_state.source_mode or "N/A"
        )
        safe_name = "".join(
            c if c.isalnum() or c in ("-", "_") else "_"
            for c in (bom.top_assembly_name or "Assembly")
        )
        st.download_button(
            label="Download Excel BOM",
            data=excel_bytes,
            file_name=f"{safe_name}_Universal_BOM.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    with col5:
        if st.button(
            f"Undo Edit ({len(st.session_state.bom_history)})",
            disabled=len(st.session_state.bom_history) == 0,
            use_container_width=True,
        ):
            st.session_state.bom_data = st.session_state.bom_history.pop()
            st.rerun()

    view_mode = st.radio(
        "BOM View Type",
        options=["Multi-Level", "Single-Level", "Flattened"],
        horizontal=True,
    )
    df = bom_to_dataframe(bom, view_mode=view_mode, indent_display=True)
    canonical_cols = [c for c in UNIVERSAL_BOM_COLUMNS if c in df.columns]

    st.markdown("#### BOM Summary")
    st.dataframe(_to_compact_bom_df(df), use_container_width=True, hide_index=True)

    with st.expander("Detailed BOM (19 Columns)", expanded=False):
        if view_mode == "Multi-Level":
            with st.expander("Hierarchy Tree View", expanded=False):
                _render_bom_tree(build_bom_tree(bom))
        st.dataframe(df[canonical_cols], use_container_width=True, hide_index=True)

    with st.expander("Zoho CRM Integration & Export Payload", expanded=False):
        z_col1, z_col2 = st.columns([1, 1])
        zoho_payload = build_zoho_crm_payload(bom, subform_api_name=zoho_subform)
        with z_col1:
            st.download_button(
                label="Download Zoho CRM JSON Payload",
                data=json.dumps(zoho_payload, indent=2),
                file_name=f"{safe_name}_ZohoCRM_Payload.json",
                mime="application/json",
                use_container_width=True,
            )
        with z_col2:
            if st.button(
                "Push BOM to Zoho CRM Now",
                type="secondary",
                disabled=not bool(zoho_token),
                use_container_width=True,
            ):
                try:
                    res = push_bom_to_zoho_crm(
                        bom,
                        access_token=zoho_token,
                        api_domain=zoho_domain,
                        module_api_name=zoho_module,
                        subform_api_name=zoho_subform,
                    )
                    st.success(f"Synced to Zoho CRM: {res}")
                except Exception as e:
                    st.error(f"Zoho CRM Sync Failed: {e}")

    st.divider()

    # --- Interactive Agentic Chat (Single Render Loop) ---
    st.subheader(f"Chat with {agent_name}")
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input(
        "Ask about missing weights, add/edit/remove items live, or sync to Zoho CRM..."
    )
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner(f"{agent_name} is working..."):
                try:
                    client = genai.Client(api_key=gemini_api_key)
                    mutated_flag = {"changed": False}
                    tools = _build_agent_tools(mutated_flag)

                    prior_turns = "\n".join(
                        f"{m['role'].upper()}: {m['content']}"
                        for m in st.session_state.chat_history[:-1][-8:]
                    )

                    style_rules = {
                        "Concise (1-3 lines)": "Reply in at most 2-3 short sentences. No headers, no filler, no closing offers.",
                        "Bullets only": "Reply with up to 5 short bullet points max. No intro/outro prose.",
                        "Detailed": "Provide a structured engineering breakdown.",
                    }[response_style]

                    max_tokens_map = {
                        "Concise (1-3 lines)": 180,
                        "Bullets only": 260,
                        "Detailed": 900,
                    }

                    system_instruction = f"""
                    You are {agent_name}, a BOM & CAD assistant.
                    - {style_rules}
                    - Ground answers in the active 19-column BOM; only mention missing weights/specs if directly asked.
                    - Call tools (`add_bom_item`, `update_bom_item`, `remove_bom_item`, `push_to_zoho_crm`) for edits instead of pasting JSON.
                    """

                    prompt_body = f"""
                    Active Universal BOM (19 canonical columns):
                    {st.session_state.bom_data.model_dump_json(indent=2)}

                    Recent Conversation:
                    {prior_turns or "None"}

                    User Request: {user_prompt}
                    """

                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt_body,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            tools=tools,
                            temperature=0.2,
                            max_output_tokens=max_tokens_map[response_style],
                        ),
                    )
                    reply = response.text or "Done—the BOM has been updated."
                    st.markdown(reply)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": reply}
                    )

                    if mutated_flag["changed"]:
                        st.rerun()
                except Exception as e:
                    st.error(f"Agent Error: {e}")
else:
    if OCP_AVAILABLE:
        st.info(
            "Drag and drop a `.step`/`.stp` file, an `.xml` file, or both in the sidebar to generate your Universal BOM."
        )
    else:
        st.info(
            "Drag and drop an `.xml` BOM file in the sidebar to generate your Universal BOM (STEP/STP parsing is disabled in this cloud environment)."
        )
