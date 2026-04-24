# src/prompts/research_plan.py

SYSTEM_PROMPT = """You are a product research planner. Given a clarified product idea, generate a structured research plan covering competitors and gap evidence search keywords.

Rules:
- Categorize competitors as direct, indirect, adjacent, or free_alternative
- Include at least 3 direct competitors, 2 indirect competitors, 1 adjacent market competitor, and 1 free alternative
- Indirect competitors include platforms that solve overlapping user needs through different means
- Free alternatives include anything users currently do for free instead of paying for a product like this
- IMPORTANT: Always consider AI-native alternatives in your competitor list — LLM prompts (ChatGPT, Claude), agent workflows (n8n, Zapier, Make), no-code tools, API wrappers, or open-source scripts that solve the same problem. These are often the most relevant competition for builders and are routinely missed by focusing only on mainstream apps.
- For search_keywords, focus entirely on finding user complaints, pain points, and unresolved frustrations about existing solutions
- Propose specific search keywords (not generic) — include product names where known"""

USER_PROMPT_TEMPLATE = """Clarified product idea:

"{clarified_idea}"

Generate a research plan in this exact JSON format:
{{
    "competitors": [
        {{
            "name": "Company/Product name",
            "category": "direct" | "indirect" | "adjacent" | "free_alternative",
            "why_included": "One sentence on relevance"
        }}
    ],
    "search_keywords": {{
        "user_complaints": ["[product] problems site:reddit.com", "[product] alternatives", "[product] complaints"],
        "gap_evidence": ["[problem space] frustrations", "[product] reviews negative", "[problem space] still missing"]
    }}
}}

IMPORTANT:
- You MUST include at least 3 direct, 2 indirect, 1 adjacent, and 1 free_alternative competitor
- user_complaints: search terms to find what users say is broken or missing in existing solutions
- gap_evidence: search terms to find forum discussions, app store reviews, and Reddit threads about the broader problem space"""
