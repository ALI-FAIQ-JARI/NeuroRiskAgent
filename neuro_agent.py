# neuro_agent.py
# ==============================
# NeuroRisk Agent – LLM Orchestration Layer
# Uses tools.py as backend for MS CDMS prediction + SHAP explanations
# ==============================

import os
import json
from typing import Any, Dict

import pandas as pd
import difflib  # <--- ADD THIS

import tools as ms_tools  # backend utilities (data, model, SHAP)


# =========================================
# INTROSPECT FEATURES FROM BACKEND (robust)
# =========================================
FEATURE_COLUMNS: list[str] = []

def _get_feature_columns() -> list[str]:
    """
    Lazy loader for feature columns.
    Ensures we always have the real column names from the backend,
    even if import-time loading failed.
    """
    global FEATURE_COLUMNS
    if FEATURE_COLUMNS:
        return FEATURE_COLUMNS

    try:
        df, _, _ = ms_tools.load_data_and_model()
        FEATURE_COLUMNS = [c for c in df.columns if c not in ["group", "patient_id"]]
    except Exception:
        FEATURE_COLUMNS = []

    return FEATURE_COLUMNS



# =========================================
# LLM Setup (Gemini)
# =========================================
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GENAI_AVAILABLE and GEMINI_API_KEY:
    # Configure Gemini client with your API key
    genai.configure(api_key=GEMINI_API_KEY)

    # Use a modern supported model (hard-coded for stability)
    GEMINI_MODEL = genai.GenerativeModel("gemini-2.5-flash")
else:
    GEMINI_MODEL = None


# =========================================
# System prompt: define NeuroRisk Agent role
# =========================================
# NOTE: we keep this static for now; robustness is handled by _normalize_feature_name().
SYSTEM_PROMPT = """
You are **NeuroRisk Agent**, an AI assistant that helps clinicians and researchers
understand Multiple Sclerosis risk (CDMS vs Non-CDMS) using a trained Logistic
Regression model with SHAP explanations.

You do NOT access any external data; instead you call Python tools that are
already available to you. These tools work on an MS cohort dataset.

AVAILABLE TOOLS (intents):

1) get_patient_list(limit=None)
   - Purpose: list patients with basic info.

2) predict_patient(patient_id)
   - Purpose: predict CDMS risk for a single patient and return probabilities.

3) explain_patient(patient_id, top_n=10)
   - Purpose: compute SHAP values and return top contributing features.

4) cohort_stats(filters=None)
   - Purpose: summarize cohort-level stats (n, prevalence, mean predicted risk, etc.).

5) rank_risk(k=10, filters=None)
   - Purpose: list top-k highest-risk patients with their risk scores.

6) what_if(patient_id, feature, new_value)
   - Purpose: change one feature and recompute risk (counterfactual).

Your FIRST job is to decide which single tool (intent) to call based on
the user question and to infer any needed arguments from their message.

You must answer in TWO PHASES:

PHASE 1 (tool planning):
- Output ONLY a JSON object with this schema:
  {{
    "intent": "...",
    "kwargs": {{ ... }}
  }}

- Valid values for "intent" are:
  "get_patient_list", "predict_patient", "explain_patient",
  "cohort_stats", "rank_risk", "what_if"

- "kwargs" is a JSON object with arguments for that intent.
  Examples:
    {{"intent": "predict_patient", "kwargs": {{"patient_id": 27}}}}
    {{"intent": "rank_risk", "kwargs": {{"k": 15}}}}
    {{"intent": "explain_patient", "kwargs": {{"patient_id": 5, "top_n": 10}}}}

- If the user is very vague, pick the MOST REASONABLE intent.

VERY IMPORTANT:
- In PHASE 1 you MUST output **valid JSON only** (no explanation, no text).
"""


# =========================================
# Helper: normalize/resolve feature names (NEW)
# =========================================
def _normalize_feature_name(name: str) -> str | None:
    """
    Try to map the LLM-proposed feature name to an actual dataframe column.

    Strategy:
    - Explicit synonyms for common clinical phrases (strongest)
    - Lazy-load real columns from ms_tools
    - Exact / case-insensitive / underscore-space normalization
    - Fuzzy match (difflib) as a last resort

    Returns:
        - A valid column name (string) if mapping is successful
        - None if we can't confidently map it
    """
    if not isinstance(name, str):
        return None

    raw = name.strip()
    key = raw.lower().replace(" ", "_")

    # ---- 1) Explicit synonym map (strong, safe) ----
    # Add here any clinical phrasing you expect from the LLM
    synonyms = {
        # MRI lesion patterns
        "infratentorial_lesions": "Infratentorial_MRI",
        "infratentorial_lesion": "Infratentorial_MRI",
        "infratentorial_mri_lesions": "Infratentorial_MRI",
        "infratentorial_mri": "Infratentorial_MRI",

        "periventricular_lesions": "Periventricular_MRI",
        "periventricular_lesion": "Periventricular_MRI",
        "periventricular_mri": "Periventricular_MRI",

        "cortical_lesions": "Cortical_MRI",
        "cortical_lesion": "Cortical_MRI",
        "juxtacortical_lesions": "Cortical_MRI",

        # CSF / OCB
        "oligoclonal_bands": "Oligoclonal_Bands",
        "ocb": "Oligoclonal_Bands",

        # Evoked potentials
        "vep": "VEP",
        "visual_evoked_potentials": "VEP",
        "lower_limb_ssep": "LLSSEP",
        "upper_limb_ssep": "ULSSEP",
    }

    if key in synonyms:
        return synonyms[key]

    # ---- 2) Load actual columns from backend ----
    cols = _get_feature_columns()
    if not cols:
        # Backend not available → fail gracefully
        return None

    # Early exact match
    if raw in cols:
        return raw

    # Normalized map: "Infratentorial MRI" -> "infratentorial_mri"
    norm_map = {}
    for c in cols:
        norm = c.lower().replace(" ", "_")
        norm_map[norm] = c

    # Case-insensitive / underscore-normalized exact match
    if key in norm_map:
        return norm_map[key]

    # ---- 3) Substring heuristic ----
    # e.g. "infratentorial_lesions" partially matching "infratentorial_mri"
    for norm, original in norm_map.items():
        if key in norm or norm in key:
            return original

    # ---- 4) Fuzzy match as last resort ----
    candidates = difflib.get_close_matches(
        key,
        list(norm_map.keys()),
        n=1,
        cutoff=0.6,
    )
    if candidates:
        return norm_map[candidates[0]]

    # ---- 5) Could not map safely ----
    return None




# =========================================
# Helper: call LLM to get intent + kwargs
# =========================================
def _llm_plan(user_message: str) -> Dict[str, Any]:
    """
    Ask the LLM to produce a JSON plan:
        {"intent": "...", "kwargs": {...}}
    If LLM is not available, fall back to a trivial default.
    """
    if GEMINI_MODEL is None:
        # Fallback: just predict for patient 0
        return {"intent": "predict_patient", "kwargs": {"patient_id": 0}}

    prompt = (
        SYSTEM_PROMPT
        + "\n\nUser question:\n"
        + user_message
        + "\n\nRemember: output JSON ONLY."
    )

    response = GEMINI_MODEL.generate_content(prompt)
    text = response.text.strip()

    # Try to extract JSON from the response
    try:
        # If model wraps output in ```json ...``` fences, strip them
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        plan = json.loads(text)
    except Exception:
        # Robust fallback
        plan = {"intent": "predict_patient", "kwargs": {"patient_id": 0}}

    if "intent" not in plan:
        plan["intent"] = "predict_patient"
    if "kwargs" not in plan:
        plan["kwargs"] = {}

    return plan


# =========================================
# Helper: make tool result JSON-serializable
# =========================================
def _summarize_tool_result(result: Any) -> Dict[str, Any]:
    """
    Convert various tool outputs (dict, tuple, DataFrame, etc.)
    into a JSON-serializable summary for the LLM.
    """
    # explain_patient returns (info_dict, df_shap)
    if isinstance(result, tuple) and len(result) == 2:
        info, df_shap = result
        if isinstance(df_shap, pd.DataFrame):
            shap_records = df_shap.to_dict(orient="records")
        else:
            shap_records = df_shap
        return {
            "type": "explain_patient_result",
            "info": info,
            "shap_top": shap_records,
        }

    # DataFrame results (e.g., rank_risk, get_patient_list)
    if isinstance(result, pd.DataFrame):
        return {
            "type": "dataframe",
            "shape": result.shape,
            "head": result.head(20).to_dict(orient="records"),
        }

    # Dict or other JSON-like result
    if isinstance(result, dict):
        return result

    # Fallback generic repr
    return {"result_repr": repr(result)}


# =========================================
# Helper: ask LLM to write final answer
# =========================================
def _llm_answer(user_message: str, plan: Dict[str, Any], summary: Dict[str, Any]) -> str:
    """
    Ask the LLM to generate a natural-language answer for the user,
    based on the tool call + summarized result.
    """
    if GEMINI_MODEL is None:
        # Simple fallback: show plan + summary as plain text
        return (
            "NeuroRisk Agent is not fully configured with an LLM API key.\n\n"
            f"Planned tool: {plan['intent']} with args {plan['kwargs']}\n\n"
            f"Result summary:\n{json.dumps(summary, indent=2)}"
        )

    answer_prompt = f"""
You are NeuroRisk Agent. A tool call has just been executed.

User question:
{user_message}

Tool plan:
{json.dumps(plan, indent=2)}

Tool result summary (JSON):
{json.dumps(summary, indent=2)}

Now write a clear, clinically oriented answer for the user:
- Explain what you did (which patient, which tool).
- Summarize risk level, probabilities, and SHAP insights if available.
- If it's a cohort question, summarize prevalence and top-risk patients.
- If it is a what-if, explain how the risk changed and why.

IMPORTANT:
- Do NOT output JSON now, just normal explanatory text.
- Keep it concise and focused on MS risk (CDMS vs Non-CDMS).
"""

    response = GEMINI_MODEL.generate_content(answer_prompt)
    return response.text.strip()


# =========================================
# MAIN ENTRY: run_neurorisk_agent
# =========================================
def run_neurorisk_agent(user_message: str) -> str:
    """
    Main public function.

    1) Use LLM to decide which backend tool to call + kwargs.
    2) For what-if: normalize the feature name to a real column.
    3) Call ms_tools.route_intent(intent, **kwargs).
    4) Summarize result and ask LLM to generate final answer.
    """
    # 1) Plan
    plan = _llm_plan(user_message)
    intent = plan.get("intent", "predict_patient")
    kwargs = plan.get("kwargs", {})

    # 2) SPECIAL HANDLING: normalize feature name for what-if scenarios
    if intent == "what_if" and "feature" in kwargs:
        raw_feature = kwargs["feature"]
        normalized = _normalize_feature_name(str(raw_feature))

        # Optional: debug print to your terminal
        print(f"[NeuroRiskAgent] what_if feature mapping: '{raw_feature}' -> '{normalized}'")

        if normalized is None:
            return (
                "⚠️ I understood that you are asking for a what-if simulation, "
                f"but I could not map the feature name '{raw_feature}' to any known "
                "model feature.\n\n"
                "Please try again using a clearer phrase or one of the model features, "
                "for example: 'Infratentorial MRI lesions', 'Periventricular MRI', "
                "'Oligoclonal_Bands', 'VEP', etc."
            )

        # Use mapped name in the actual tool call
        kwargs["feature"] = normalized
        # (Optional) also update plan so the LLM sees the resolved name
        plan["kwargs"]["feature"] = normalized

    # 3) Execute tool
    try:
        tool_result = ms_tools.route_intent(intent, **kwargs)
    except Exception as e:
        return (
            f"⚠️ I tried to call tool `{intent}` with arguments {kwargs} "
            f"but got an error: {e}"
        )

    # 4) Summarize result
    summary = _summarize_tool_result(tool_result)

    # 5) Ask LLM to provide a clinical answer
    answer = _llm_answer(user_message, plan, summary)
    return answer

