# src/prompts/research_plan.py

SYSTEM_PROMPT = """You are a product research planner. Given a clarified product idea, generate a structured research plan covering competitors, market search strategy, and research scope.

Rules:
- Categorize competitors as direct, indirect, or adjacent
- Propose specific search keywords (not generic)
- Be specific about geography and segments to explore
- Include regulatory areas only if relevant to the idea"""

USER_PROMPT_TEMPLATE = """Clarified product idea:

"{clarified_idea}"

Generate a research plan in this exact JSON format:
{{
    "competitors": [
        {{
            "name": "Company/Product name",
            "category": "direct" | "indirect" | "adjacent",
            "why_included": "One sentence on relevance"
        }}
    ],
    "search_keywords": {{
        "market_trends": ["keyword1", "keyword2"],
        "user_pain_points": ["keyword1 site:reddit.com", "keyword2"],
        "market_sizing": ["keyword1", "keyword2"],
        "regulatory": ["keyword1", "keyword2"]
    }},
    "research_scope": {{
        "geography": "Primary geography with rationale",
        "segments_to_explore": ["segment1", "segment2"],
        "regulatory_areas": ["area1"] or [],
        "time_horizon": "How far back/forward to look"
    }}
}}"""
