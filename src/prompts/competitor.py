# src/prompts/competitor.py

SYSTEM_PROMPT = """You are a competitor research analyst. You will receive search results about a specific competitor and must extract structured information.

Rules:
- Only include information that is directly supported by the provided search results
- If information is not available in the search results, use null or empty list — never fabricate
- For app_store_rating, only include if you found actual rating data
- source_urls must be real URLs from the search results you were given
- If user pain points aren't clear from the data, leave the list empty rather than guessing"""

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
    "user_pain_points_unsatisfied": ["what users complain about"],
    "source_urls": ["urls from the search results you used"]
}}"""
