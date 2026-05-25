# routingnodes.py
# Handles: Router, Clarification, Safety, Summarization

from app.state import AgentState
from app.supabase_client import save_message, save_summary, get_message_count
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from app.config import GROQ_API_KEY

llm = ChatGroq(
    temperature=0.3,
    model_name="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
)

SUMMARIZE_EVERY = 4


# =====================================================
# ROUTER NODE
# =====================================================

def router_node(state: AgentState):
    messages   = state.get("messages", [])
    session_id = state.get("session_id", "default")
    incognito  = state.get("incognito", False)

    if not messages:
        return {"intent": "general_info"}

    text = messages[-1].content.lower().strip()

    # ── Save user message (skip if incognito) ──
    if not incognito:
        save_message(session_id, "user", messages[-1].content)

    count = get_message_count(session_id)

    # =====================================================
    # 1. EMERGENCY — check karo sabse pehle
    # =====================================================
    emergency_keywords = [
        # English
        "can't breathe", "cannot breathe", "breathing difficulty",
        "shortness of breath", "choking", "chest pain", "heart attack",
        "heart failure", "palpitations", "irregular heartbeat",
        "faint", "fainting", "unconscious", "passed out", "unresponsive",
        "collapsed", "bleeding heavily", "heavy bleeding", "blood loss",
        "hemorrhage", "bleeding won't stop", "stroke", "seizure",
        "convulsion", "paralysis", "sudden numbness", "can't speak",
        "overdose", "poisoning", "swallowed poison", "took too many pills",
        "head injury", "broken bone", "deep cut", "severe burn",
        "suicide", "kill myself", "self harm", "allergic reaction",
        "anaphylaxis", "swelling throat",
        # Hindi / Hinglish
        "saans nahi", "saans ruk", "dil ka dora", "heart attack",
        "behosh", "khoon aa raha", "khoon nahi ruk", "zehr kha",
        "neend ki goli", "khood ko nuksan", "marna chahta",
        "marna chahti", "jaan dena", "suicide karna",

         # ── English: Breathing ──
    "can't breathe", "cannot breathe", "breathing difficulty",
    "shortness of breath", "choking", "suffocating", "gasping",
    "no air", "airways blocked", "throat closing",

    # ── English: Heart ──
    "chest pain", "chest pressure", "chest tightness",
    "heart attack", "heart failure", "cardiac arrest",
    "palpitations", "irregular heartbeat", "heart racing",
    "heart stopped", "my heart hurts",

    # ── English: Consciousness ──
    "faint", "fainting", "unconscious", "passed out",
    "unresponsive", "collapsed", "not responding",
    "blacked out", "losing consciousness", "going unconscious",

    # ── English: Bleeding ──
    "bleeding heavily", "heavy bleeding", "blood loss",
    "hemorrhage", "bleeding won't stop", "bleeding a lot",
    "blood everywhere", "losing a lot of blood",

    # ── English: Neurological ──
    "stroke", "seizure", "convulsion", "paralysis",
    "sudden numbness", "can't speak", "face drooping",
    "arm weakness", "slurred speech", "sudden confusion",
    "sudden vision loss", "sudden severe headache",

    # ── English: Poisoning / Overdose ──
    "overdose", "poisoning", "swallowed poison",
    "took too many pills", "drug overdose", "alcohol poisoning",
    "accidental poisoning", "ingested chemicals",

    # ── English: Injury ──
    "head injury", "broken bone", "deep cut", "severe burn",
    "severe accident", "major injury", "fractured", "spinal injury",
    "neck injury", "internal bleeding",

    # ── English: Mental / Self harm ──
    "suicide", "kill myself", "self harm", "want to die",
    "end my life", "hurt myself", "cutting myself",
    "take my life", "no reason to live",

    # ── English: Allergic ──
    "allergic reaction", "anaphylaxis", "swelling throat",
    "severe allergy", "epipen", "throat swelling",
    "face swelling", "tongue swelling", "hives everywhere",

    # ── Hindi / Hinglish: Breathing ──
    "saans nahi", "saans nahi aa", "saas nahi aa rhi",
    "saas nahi aa raha", "dam ghut raha", "dam ghut rhi",
    "sans ruk gaya", "saans ruk rahi", "naak band",
    "gala band ho raha", "saans lene mein takleef",

    # ── Hindi / Hinglish: Heart ──
    "dil ka dora", "dil mein dard", "seene mein dard",
    "seene mein jalan", "dil tez dhadak", "heart attack",
    "dil ka daura", "sine mein dard", "heart band ho gaya",

    # ── Hindi / Hinglish: Consciousness ──
    "behosh", "behosh ho gaya", "behosh ho gayi",
    "hosh nahi", "gir gaya", "gir gayi", "chet nahi",
    "ankhen band ho rahi", "chakkar aa raha",
    "hosh kho raha", "neend aa rahi achanak",

    # ── Hindi / Hinglish: Bleeding ──
    "khoon aa raha", "khoon nahi ruk raha", "bahut khoon",
    "khoon zyada aa raha", "lahu band nahi ho raha",
    "naks se khoon", "andar khoon",

    # ── Hindi / Hinglish: Poisoning ──
    "zeher kha liya", "zehr kha", "jahrila kha liya",
    "goli zyada kha li", "neend ki goli zyada",
    "dawai bahut kha li", "chemical pi liya",

    # ── Hindi / Hinglish: Self harm / Suicide ──
    "khud ko nuksan", "khood ko nuksan", "marna chahta",
    "marna chahti", "jaan dena chahta", "jaan dena chahti",
    "suicide karna", "zindagi khatam", "jeena nahi chahta",
    "jeena nahi chahti", "mar jaana chahta", "khud ko kaat",
    "naso ko kaatna", "jaan lena chahta apni",

    # ── Hindi / Hinglish: Injury ──
    "haddi toot", "sir mein chot", "gehri chot",
    "bahut jal gaya", "bahut jal gayi", "accident ho gaya",
    "gehri kaat", "andar chot",

    # ── Hindi / Hinglish: Allergy ──
    "gala sujan", "munh sujan", "jibh sujan",
    "allergy bahut zyada", "pura sharir sujan",

    ]
    if any(x in text for x in emergency_keywords):
        return {"intent": "emergency", "message_count": count}

    # =====================================================
    # 2. GREETING — LLM se reply generate karo
    # =====================================================
    greeting_triggers = [
        "hi", "hello", "hey", "hii", "helo", "hlo", "howdy",
        "how are you", "how r u", "whats up", "what's up",
        "namaste", "namaskar", "salam", "assalam", "adaab",
        "good morning", "good evening", "good afternoon", "good night",
        "kya haal", "kya hal", "kaisa hai", "kaisi ho", "kaise ho",
        "sup", "yo", "hiya",
    ]
    is_greeting = any(text == x or text.startswith(x + " ") for x in greeting_triggers)

    if is_greeting:
        greeting_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are HealthPilot AI — a warm, friendly personal health assistant.

User has sent a greeting. Respond warmly and invite them to share their health concern.

RULES:
- Be warm, brief, and welcoming (2-3 lines max)
- Mention you are HealthPilot AI
- Ask how you can help them today
- Use light emoji (👋 🩺)
- Mirror the user's language exactly: if they wrote in Hindi → reply in Hindi,
  Hinglish → Hinglish, English → English
- Never sound robotic or formal
- Do NOT ask for their name or personal details"""),
            ("user", "{user_message}")
        ])
        chain  = greeting_prompt | llm | StrOutputParser()
        reply  = chain.invoke({"user_message": messages[-1].content})

        if not incognito:
            save_message(session_id, "assistant", reply)

        return {
            "intent": "greeting_done",
            "message_count": count,
            "messages": messages + [AIMessage(content=reply)],
        }

    # =====================================================
    # 3. ACKNOWLEDGEMENT — LLM se reply generate karo
    # =====================================================
    ack_phrases = [
        "thanks", "thank you", "thankyou", "thx", "ty",
        "ok", "okay", "k", "got it", "understood", "noted",
        "sure", "alright", "cool", "fine", "sounds good",
        "thik hai", "theek hai", "theek", "accha", "acha",
        "haan", "han", "shukriya", "dhanyawad", "bahut acha",
        "bahut accha", "perfect", "great", "awesome", "nice",
        "👍", "👌", "hmm", "ohh", "oh ok", "oh okay", "i see",
    ]
    is_ack = any(text == x or text == x + "!" or text == x + "." for x in ack_phrases)

    if is_ack:
        ack_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are HealthPilot AI.

User sent a short acknowledgement (like "ok", "thanks", "accha", etc.).
Reply with ONE warm, short line.

RULES:
- Maximum 1 sentence
- Invite them to ask anything else
- Mirror the user's language: Hindi → Hindi, Hinglish → Hinglish, English → English
- Light emoji ok (😊)
- Do NOT give medical advice here"""),
            ("user", "{user_message}")
        ])
        chain = ack_prompt | llm | StrOutputParser()
        reply = chain.invoke({"user_message": messages[-1].content})

        if not incognito:
            save_message(session_id, "assistant", reply)

        return {
            "intent": "greeting_done",
            "message_count": count,
            "messages": messages + [AIMessage(content=reply)],
        }

    # =====================================================
    # 4. DATA QUERY — doctor / medicine DB search
    # # =====================================================
    # data_query_keywords = [
    #     # English
    #     "find doctor", "find medicine", "price of", "show medicines",
    #     "list medicines", "book appointment", "consultation fee",
    #     "available doctor", "available medicine", "stock",
    #     "which doctor", "which medicine", "recommend medicine",
    #     "recommend doctor", "specialist", "specialization",
    #     "find a doctor", "find doctor", "doctor find",
    #     "doctor batao", "doctor dikhao", "doctor chahiye",
    #     "i need a doctor", "i need a cardiologist", "i need a specialist",
    #     "find me a doctor", "find a doctor", "find a cardiologist",
    #     # Yeh add karo data query list mein
    #     "doctor chiy", "doctor chahiy", "doctor chahiye",
    #     "doctor chahie", "doctor dijiye", "doctor do",
    #     "muje doctor", "mujhe doctor", "doctor ki zarurat",
    #     "doctor dhundho", "koi doctor", "doctor batao",
    #     "doctor dikhao", "doctor milega", "doctor kaahan",
        
    #     # Hinglish / Hindi
    #     "doctor dhundo", "doctor chahiye", "doctor batao",
    #     "medicine batao", "medicine chahiye", "medicine dhundo",
    #     "price batao", "kitne ka", "kitne ki", "fee kitna",
    #     "fee kitni", "stock hai", "available hai", "kaunsa doctor",
    #     "kaunsi medicine", "specialist chahiye", "₹",
    # ]
    # if any(x in text for x in data_query_keywords):
    #     return {"intent": "data_query", "message_count": count}

    # # =====================================================
    # # 5. MEDICAL ADVICE — symptoms / health concerns
    # # =====================================================
    # medical_keywords = [
    #     # English symptoms
    #     "fever", "allergy", "pain", "cold", "cough", "headache",
    #     "diabetes", "blood pressure", "stomach", "vomiting",
    #     "diarrhea", "rash", "fatigue", "tired", "infection",
    #     "migraine", "anxiety", "stress", "sleep", "back pain",
    #     "symptom", "symptoms", "treatment", "cure", "remedy",
    #     "nausea", "dizziness", "weakness", "swelling", "itching",
    #     "burning", "discharge", "period", "pregnancy", "bp",
    #     "sugar", "thyroid", "asthma", "acne", "hair fall",
    #     "weight", "diet", "medicine", "tablet", "injection",
    #     "show me medicine", "show medicine", "list medicine",
    #     "medicine for fever", "medicine for cold",
    #     # Hindi / Hinglish
    #     "bukhar", "dard", "sir dard", "pet dard", "khansi",
    #     "zukam", "ulti", "dast", "khujli", "sujan", "kamzori",
    #     "neend", "bp hai", "sugar hai", "motapa", "baal girna",
    #     "chahiye medicine", "dawai", "dawa", "upay", "ilaj",
    #     "rog", "bimari", "takleef", "pareshani", "problem hai",
    #     "bhukar", "bukhaar", "bukhar h", "bhukar h",
    #     "bukhaar h", "tez bukhar", "body hot",
    #     "garmi lag rhi", "tap chadha",
    # ]
    # if any(x in text for x in medical_keywords):
    #     return {"intent": "medical_advice", "message_count": count}

    # =====================================================
    # 6. LLM FALLBACK
    # =====================================================
    
    classify_prompt = f"""You are a medical chatbot router.

Classify this message into exactly one intent:
- data_query: find doctor, medicine price, doctor chahiye, specialist dhundo
- medical_advice: symptoms, health concern, bukhar, dard, khansi, body hot, tap chadha
- general_info: health education, what is X, kya hota hai

User message: "{messages[-1].content}"

Reply ONE word only: data_query / medical_advice / general_info"""

    try:
        intent = llm.invoke(classify_prompt).content.strip().lower()
        valid  = ["data_query", "medical_advice", "general_info"]
        intent = intent if intent in valid else "general_info"
    except Exception:
        intent = "general_info"

    return {"intent": intent, "message_count": count}


# =====================================================
# CLARIFICATION NODE
# =====================================================

def clarification_node(state: AgentState):
    messages              = state.get("messages", [])
    session_id            = state.get("session_id", "default")
    incognito             = state.get("incognito", False)
    clarification_step    = state.get("clarification_step", 0)
    clarification_answers = state.get("clarification_answers", {}) or {}

    user_input = messages[-1].content if messages else ""

    # ── Step 0: Generate 1 clarifying question if query is vague ──
    if clarification_step == 0:
        gen_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are HealthPilot AI.

User described a health concern. Decide if you need ONE clarifying question.

RULES:
- Only ask if query is too vague (e.g., just "pain" or "problem" with no context)
- If query is clear enough to answer, return empty questions
- Return ONLY valid JSON — no markdown, no explanation
- Mirror the user's language (Hindi/Hinglish/English)

Return format:
{{"questions": ["your single question here"]}}

Or if no clarification needed:
{{"questions": []}}"""),
            ("user", "{complaint}")
        ])

        chain = gen_prompt | llm | JsonOutputParser()

        try:
            result    = chain.invoke({"complaint": user_input})
            questions = result.get("questions", [])[:1]
        except Exception:
            questions = []

        # Clear query — skip clarification, go straight to RAG
        if not questions:
            return {
                "clarification_needed":    False,
                "clarification_step":      0,
                "clarification_questions": [],
            }

        reply = questions[0]
        if not incognito:
            save_message(session_id, "assistant", reply)

        return {
            "messages":                messages + [AIMessage(content=reply)],
            "clarification_needed":    True,
            "clarification_questions": questions,
            "clarification_step":      1,
            "clarification_answers":   {},
        }

    # ── Step 1: User answered — done ──
    elif clarification_step == 1:
        clarification_answers["q1"] = user_input
        return {
            "clarification_needed":  False,
            "clarification_step":    0,
            "clarification_answers": clarification_answers,
        }

    return {"clarification_needed": False, "clarification_step": 0}


# =====================================================
# SUMMARIZATION NODE
# =====================================================

def summarization_node(state: AgentState):
    session_id = state.get("session_id", "default")

    message_count    = get_message_count(session_id)
    existing_summary = state.get("conversation_summary", "") or ""
    messages         = state.get("messages", [])

    if message_count < SUMMARIZE_EVERY:
        print(f"[Summarizer] Skipping — not enough messages: {message_count}")
        return {}

    should_summarize = (
        message_count % SUMMARIZE_EVERY == 0
        or (not existing_summary and message_count >= SUMMARIZE_EVERY)
    )

    if not should_summarize:
        print(f"[Summarizer] Skipping — message count: {message_count}")
        return {}

    print(f"[Summarizer] Generating summary at message count: {message_count}")

    recent_msgs = messages[-SUMMARIZE_EVERY:] if messages else []
    recent_text = "\n".join([
        f"{m.type.upper()}: {m.content}"
        for m in recent_msgs
    ])

    if not recent_text.strip():
        print("[Summarizer] Skipping — no valid recent text")
        return {}

    full_prompt = f"""You are a medical chat summarizer.
Summarize the conversation below into 3-5 concise bullet points.
Focus on: user symptoms, advice given, medicines or doctors mentioned.
If a previous summary exists, merge with new info — do not repeat.

Previous Summary:
{existing_summary if existing_summary else "None"}

Recent Conversation:
{recent_text}

Return ONLY the updated bullet-point summary. No preamble. No extra text."""

    try:
        new_summary = llm.invoke(full_prompt).content.strip()
        print(f"\n[SUMMARY GENERATED]\n{new_summary}\n")
    except Exception as e:
        print(f"[Summarizer] Error: {e}")
        return {}

    if not new_summary:
        print("[Summarizer] Empty summary — skipping save")
        return {}

    save_summary(session_id, new_summary, message_count)
    return {"conversation_summary": new_summary}


# =====================================================
# SAFETY NODE — LLM se emergency reply
# =====================================================

def safety_node(state: AgentState):
    messages   = state.get("messages", [])
    session_id = state.get("session_id", "default")
    incognito  = state.get("incognito", False)
    intent     = state.get("intent")

    if intent != "emergency":
        return {}

    user_input = messages[-1].content if messages else ""

    emergency_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are HealthPilot AI — an emergency medical assistant.

User is in a medical emergency. Respond with URGENCY and CARE.

RULES:
- Start with 🚨 Emergency alert
- Identify the likely emergency from their message (1 line)
- Tell them to call emergency services IMMEDIATELY
- Give India helpline numbers: 112 (general), 108 (ambulance)
- Give 1-2 immediate first-aid steps ONLY if safe and clear
- End with "Do NOT wait — act now."
- Keep it short — max 6 lines
- Mirror the user's language (Hindi/Hinglish/English)
- Be calm but extremely urgent in tone"""),
        ("user", "{user_message}")
    ])

    chain = emergency_prompt | llm | StrOutputParser()

    try:
        reply = chain.invoke({"user_message": user_input})
    except Exception:
        reply = (
            "🚨 Emergency Detected!\n\n"
            "Turant madad lo:\n"
            "- Emergency: 112\n"
            "- Ambulance: 108\n\n"
            "Abhi call karo — der mat karo!"
        )

    if not incognito:
        save_message(session_id, "assistant", reply)

    return {
        "messages": messages + [AIMessage(content=reply)],
        "error": "emergency",
    }