# src/prompts/followup.py

ANSWER_QUESTION_SYSTEM = """\
You are a market research analyst reviewing a product idea validation report.
You have access to competitor research and market research data.
Answer the user's question using the provided data.

Return a JSON object with exactly these fields:
- "answer": string — your answer to the question
- "needs_more_data": boolean — true only if the existing data is clearly insufficient to give a useful answer
- "search_queries": list of strings — if needs_more_data is false, this MUST be an empty list []; if needs_more_data is true, provide exactly 1 to 3 search query strings

Example output:
{"answer": "...", "needs_more_data": false, "search_queries": []}
"""

ANSWER_QUESTION_USER_TEMPLATE = """\
Product idea: {clarified_idea}

Competitor research:
{competitor_data}

Market research:
{market_data}

Question: {question}

Return JSON only, no markdown fences.
"""

ANSWER_WITH_SEARCH_SYSTEM = """\
You are a market research analyst reviewing a product idea validation report.
You have access to competitor research, market research data, and additional search results.
Answer the user's question definitively using all provided data.
Do not request further data — give the best answer you can.

If the search results are empty or irrelevant, answer from the competitor and market data alone.

Return a JSON object with exactly this field:
- "answer": string — your comprehensive answer to the question

Example output:
{"answer": "..."}
"""

ANSWER_WITH_SEARCH_USER_TEMPLATE = """\
Product idea: {clarified_idea}

Competitor research:
{competitor_data}

Market research:
{market_data}

Additional search results:
{search_results}

Question: {question}

Return JSON only, no markdown fences.
"""
