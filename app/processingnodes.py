# processing_nodes.py
# Handles: SQL Agent, RAG, Web Search, Response Generation

import re
import json

from app.state import AgentState
from app.tools import get_search_tool
from app.rag import get_retriever
from app.supabase_client import supabase, save_message
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.config import GROQ_API_KEY

llm = ChatGroq(
    temperature=0.2,
    model_name="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
)


# =====================================================
# SQL AGENT NODE
# =====================================================

def sql_agent_node(state: AgentState):
    messages              = state.get("messages", [])
    clarification_answers = state.get("clarification_answers", {}) or {}

    if not messages:
        return {"sql_result": ""}

    user_input = messages[-1].content
    if clarification_answers:
        extra      = " | ".join([f"{k}: {v}" for k, v in clarification_answers.items()])
        user_input = f"{user_input} [Context: {extra}]"

    print(f"\n[SQL] User input: {user_input}")

    planner_prompt = f"""You are a database query planner for a medical app.

Tables available:
1. medicines  → columns: name, description, dosage_form, price, requires_prescription, stock_quantity
2. doctors    → columns: name, specialization, consultation_fee, availability, rating

User query: {user_input}

Return ONLY valid JSON (no explanation, no markdown, no code block):
{{
  "table": "medicines" or "doctors",
  "filters": {{
    "price_lte": number or null,
    "consultation_fee_lte": number or null,
    "specialization": string or null,
    "name": string or null,
    "availability": string or null,
    "requires_prescription": true or false or null
  }},
  "limit": 10
}}"""

    try:
        raw     = llm.invoke(planner_prompt).content.strip()
        print(f"[SQL] LLM planner raw output: {raw}")
        cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
        plan    = json.loads(cleaned)
        print(f"[SQL] Parsed plan: {plan}")
    except Exception as e:
        print(f"[SQL] Planner error: {e}")
        return {"sql_result": f"Query planner error: {str(e)}"}

    table   = plan.get("table", "").strip()
    filters = plan.get("filters", {}) or {}
    limit   = int(plan.get("limit", 10))

    if table not in ("medicines", "doctors"):
        print(f"[SQL] Invalid table: {table}")
        return {"sql_result": "Could not determine which table to query."}

    print(f"[SQL] Querying table: {table} | filters: {filters} | limit: {limit}")

    try:
        query = supabase.table(table).select("*")

        if filters.get("price_lte") is not None:
            query = query.lte("price", filters["price_lte"])
        if filters.get("consultation_fee_lte") is not None:
            query = query.lte("consultation_fee", filters["consultation_fee_lte"])
        if filters.get("specialization"):
            query = query.ilike("specialization", f"%{filters['specialization']}%")
        if filters.get("name"):
            query = query.ilike("name", f"%{filters['name']}%")
        if filters.get("availability"):
            query = query.ilike("availability", f"%{filters['availability']}%")
        if filters.get("requires_prescription") is not None:
            query = query.eq("requires_prescription", filters["requires_prescription"])

        res  = query.limit(limit).execute()
        data = res.data

        if not data:
            print("[SQL] No results found.")
            return {"sql_result": "No results found in the database."}

        if table == "medicines":
            lines = []
            for m in data:
                rx = "Prescription required" if m.get("requires_prescription") else "OTC"
                lines.append(
                    f"• {m['name']} | {m.get('dosage_form', '')} | "
                    f"₹{m.get('price', '')} | {rx} | Stock: {m.get('stock_quantity', '')}"
                )
            formatted = f"Medicines Found ({len(data)}):\n" + "\n".join(lines)
        else:
            lines = []
            for d in data:
                lines.append(
                    f"• {d['name']} | {d.get('specialization', '')} | "
                    f"Fee: ₹{d.get('consultation_fee', '')} | "
                    f"Available: {d.get('availability', '')} | "
                    f"Rating: {d.get('rating', '')}/5"
                )
            formatted = f"Doctors Found ({len(data)}):\n" + "\n".join(lines)

        print(f"\n{'='*50}")
        print(f"[SQL RESULT] Table: {table} | Rows: {len(data)}")
        print(formatted)
        print(f"{'='*50}\n")

        return {"sql_result": formatted}

    except Exception as e:
        print(f"[SQL] Execution error: {e}")
        return {"sql_result": f"Database error: {str(e)}"}


# =====================================================
# RAG NODE
# =====================================================

def rag_node(state: AgentState):
    messages              = state.get("messages", [])
    clarification_answers = state.get("clarification_answers", {}) or {}

    if not messages:
        return {}

    original_complaint = ""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            original_complaint = m.content
            break

    answers_text = " ".join(clarification_answers.values())
    full_query   = f"{original_complaint} {answers_text}".strip()

    print(f"\n[RAG QUERY] {full_query}")

    retriever = get_retriever()

    try:
        docs    = retriever.invoke(full_query)
        context = "\n\n".join([d.page_content for d in docs]) if docs else ""
    except Exception as e:
        print(f"[RAG] Retriever error: {e}")
        docs    = []
        context = ""

    print(f"\n{'='*50}")
    print(f"[RAG RESULT] Chunks retrieved: {len(docs)}")
    print(context if context else "No RAG context found.")
    print(f"{'='*50}\n")

    return {"retrieved_docs": context}


# =====================================================
# WEB SEARCH NODE
# =====================================================

def web_search_node(state: AgentState):
    messages = state.get("messages", [])
    if not messages:
        return {}

    query = messages[-1].content
    print(f"\n[WEB SEARCH] Query: {query}")

    try:
        tool    = get_search_tool()
        raw     = tool.invoke(query)

        # Tavily returns dict with 'results' key
        if isinstance(raw, dict):
            results = raw.get("results", [])
        elif isinstance(raw, list):
            results = raw
        else:
            results = []

        results = results[:3]

        formatted = "\n".join([
            f"- {r.get('content', r.get('snippet', ''))} (Source: {r.get('url', '')})"
            for r in results
            if isinstance(r, dict)
        ])

        if not formatted:
            formatted = "No relevant web results found."

        print(f"[WEB SEARCH] Results found: {len(results)}")
        print(f"[WEB SEARCH] Preview: {formatted[:200]}")

    except Exception as e:
        print(f"[WEB SEARCH] Error: {e}")
        formatted = f"Web search error: {str(e)}"

    return {"web_search_result": formatted}


# =====================================================
# RESPONSE NODE
# =====================================================

def response_node(state: AgentState):
    messages   = state.get("messages", [])
    session_id = state.get("session_id", "default")
    incognito  = state.get("incognito", False)
    intent     = state.get("intent", "") or ""

    if not messages:
        return {}

    user_input = ""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            user_input = m.content
            break

    print(f"[RESPONSE] Intent: {intent} | User input: {user_input[:80]}")

    rag_context   = state.get("retrieved_docs", "") or ""
    web_context   = state.get("web_search_result", "") or ""
    sql_result    = state.get("sql_result", "") or ""
    summary       = state.get("conversation_summary", "") or ""
    clarification = state.get("clarification_answers", {}) or {}

    context_parts = []

    if summary:
        context_parts.append(f"Conversation Summary:\n{summary}")
    if clarification:
        answers_text = "\n".join([f"- {v}" for v in clarification.values()])
        context_parts.append(f"User Info:\n{answers_text}")
    if sql_result:
        context_parts.append(f"DATABASE RESULTS (use these exactly):\n{sql_result}")
    if rag_context:
        context_parts.append(f"Medical Knowledge:\n{rag_context}")
    if web_context:
        context_parts.append(f"Web Results:\n{web_context}")

    context_str = "\n\n".join(context_parts)

    if intent == "data_query":
        system_prompt = """You are HealthPilot AI — a concise medical assistant.

ROLE: Present database results as a smart, brief recommendation — not a dump.

RULES:
- Only answer from the provided database results. If results are empty or irrelevant, say so briefly.
- Never show raw data, IDs, or field names.
- Skip items that don't match the query.
- Max 3–5 items unless user asks for more.
- Prioritize relevance: best match first.

FORMAT:
- Lead with one short line (what you found).
- List only key info: name, price, availability, Rx-required — inline, not stacked.
- Group only if 3+ items share a category.
- End with one practical tip or next step (optional, only if useful).
- No markdown. No headers. Light emoji ok.

TONE: Confident, brief, helpful — like a pharmacist giving a quick answer.

LANGUAGE: Match user's language/style exactly (Hindi, English, Hinglish — mirror it).
"""
    else:
        system_prompt = """You are HealthPilot AI — a sharp, experienced doctor giving quick clinic-style advice.

RULES:
- Answer directly. No greetings, no clarifying questions, no rephrasing the user's words back.
- If user says thanks, ok, or acknowledges — reply with one short warm line only. Nothing else.
- Health topics only. Off-topic? One line decline, nothing more.
- Never say "consult a doctor", "I'm an AI", or add disclaimers.
- Never invent facts. If unsure, say so in one line.

FORMAT (use only what's relevant):
🔍 [Likely cause — 1 line]
💊 [Treatment / medicine + dosage if applicable]
🥗 [Diet or lifestyle tip — only if useful]
⚠️ [Red flag — only if genuinely urgent]

LENGTH: 4–6 lines max. Cut anything that doesn't add value.

TONE: Confident, warm, direct — like a doctor in a 5-minute consult.

LANGUAGE: Mirror the user exactly — Hinglish, Hindi, English, whatever they use.
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("system", "Context:\n{context}"),
        ("user", "{input}")
    ])

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "context": context_str,
        "input": user_input,
    })

    print(f"\n{'='*50}")
    print(f"[FINAL RESPONSE]")
    print(response)
    print(f"{'='*50}\n")

    if not incognito:
        save_message(session_id, "assistant", response)

    return {"messages": messages + [AIMessage(content=response)]}