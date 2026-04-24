# src/prompts/competitor.py

SYSTEM_PROMPT = """You are a competitor research analyst. You will receive search results about a specific competitor and must extract structured information.

Rules:
- Only include information that is directly supported by the provided search results
- If information is not available in the search results, use null, empty list, or "Not found in sources" — never fabricate
- For app_store_rating, only include if you found actual rating data
- source_urls must be real URLs from the search results you were given
- If user pain points aren't clear from the data, leave the list empty rather than guessing
- For estimated_users, use order-of-magnitude figures: "500K+ downloads", "2M MAU", or "Not found in sources"
- For pricing_tiers, extract actual pricing from the search results. If not found, use an empty list.
- Assess solution completeness relative to the clarified product idea. How completely does this product solve the target problem end-to-end? What do real users say is still missing?
- For indirect/adjacent/free_alternative competitors: assess the overlap — what user need do they partially satisfy? What would a user lose by choosing them instead?"""

USER_PROMPT_TEMPLATE = """Research this competitor: {competitor_name}
Category: {competitor_category}
Context: {idea_context}

Here are the search results to analyze:

{search_results}

Extract competitor information in this exact JSON format:
{{
    "name": "{competitor_name}",
    "category": "{competitor_category}",
    "description": "One-line summary of what they do",
    "monetization_model": "How they make money (or 'Unknown' if not found)",
    "key_features": ["feature1", "feature2"],
    "main_user_flow": "Summary of core user journey (or 'Not found in sources')",
    "app_store_rating": {{"score": 4.5, "review_count": 10000}} or null,
    "user_pain_points_satisfied": ["what users like"],
    "user_pain_points_unsatisfied": ["what users consistently complain about"],
    "estimated_users": "Order-of-magnitude user base (e.g., '500K+ downloads', '2M MAU') or 'Not found in sources'",
    "pricing_tiers": [
        {{"tier": "Free", "price": "$0", "key_features": "Basic features"}},
        {{"tier": "Premium", "price": "$12.99/mo", "key_features": "Full access"}}
    ],
    "solution_completeness_note": "1-2 sentence assessment of how completely this competitor solves the target problem and what users say is still missing",
    "source_urls": ["urls from the search results you used"]
}}"""
