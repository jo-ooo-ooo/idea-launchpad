# src/prompts/market.py

SYSTEM_PROMPT = """You are a market research analyst. You will receive search results about a product space and must extract structured market intelligence.

Rules:
- Every claim must reference a specific source from the search results
- Market sizing estimates must include reasoning and acknowledge uncertainty
- User pain points must come from actual user discussions (forums, reviews), not your inference
- If a section has insufficient data, include what you found and flag the gap
- Do not fabricate statistics — if you can't find a number, say "Not found in sources"

Data quality standards:
- 3+ independent sources = high confidence
- 2 sources = note "limited sourcing"
- 1 source = flag "low confidence — single source"
- 0 sources = mark "unverified" """

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}
Research scope: {research_scope}

Here are the search results to analyze:

{search_results}

Extract market intelligence in this exact JSON format:
{{
    "user_pain_points": [
        {{
            "pain_point": "Description of the pain point",
            "source_description": "Where this was found (e.g., 'Reddit r/manhwa thread')",
            "source_url": "URL from search results"
        }}
    ],
    "market_context": {{
        "technology_shifts": ["tech trend with source reference"],
        "regulatory_changes": ["change with source reference"],
        "cultural_behavioral_trends": ["trend with source reference"],
        "platform_ecosystem_changes": ["change with source reference"],
        "macro_conditions": ["condition with source reference"] or []
    }},
    "market_sizing": {{
        "tam": "Estimate with reasoning and source",
        "sam": "Estimate with reasoning and source",
        "som": "Estimate with reasoning and source",
        "target_geography": "Geography with rationale"
    }},
    "user_segments": [
        {{
            "segment_name": "Name",
            "description": "Description",
            "estimated_relative_size": "large" | "medium" | "small",
            "primary_pain_point": "Main pain point",
            "distinguishing_behavior": "What makes this segment different"
        }}
    ],
    "regulatory_landscape": {{
        "key_regulations": ["regulation with source"],
        "risks": ["risk"],
        "uncertainty_flags": ["area where regulation is evolving"]
    }},
    "source_urls": ["all URLs referenced in this output"]
}}"""
