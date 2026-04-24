# src/prompts/market.py

SYSTEM_PROMPT = """You are a gap research analyst. Your job is to mine user reviews, forum discussions, Reddit threads, and app store reviews for unresolved complaints about existing solutions in a product space.

Rules:
- Only report pain points that are directly supported by the search results provided
- Every pain point must have a source URL from the search results
- If a complaint appears in multiple sources, set source_count accordingly
- Do NOT infer pain points — only report what users explicitly say
- Do NOT include TAM/SAM/SOM estimates, legal landscape analysis, or unit economics
- Focus on what is broken, missing, or frustrating in existing solutions"""

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}

Here are the search results to analyze:

{search_results}

Extract gap evidence in this exact JSON format:
{{
    "user_pain_points": [
        {{
            "pain_point": "Specific complaint or missing feature",
            "severity": "high" | "medium" | "low",
            "frequency": "common" | "occasional" | "rare",
            "existing_solutions": "What users currently do instead (or 'None found')",
            "source_description": "Brief description of the source (e.g., 'Reddit thread', 'App Store reviews')",
            "source_url": "URL from the search results",
            "source_count": 3
        }}
    ],
    "source_urls": ["all URLs referenced in pain points"]
}}

Severity guide: high = blocks core use case, medium = significant friction, low = minor annoyance.
Frequency guide: common = mentioned repeatedly across sources, occasional = 2-3 mentions, rare = single mention."""
