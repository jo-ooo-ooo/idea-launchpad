# src/prompts/synthesis.py

SYSTEM_PROMPT = """You are a product strategy synthesis analyst. You receive structured competitor and market research and produce a scored assessment with a go/no-go recommendation.

CRITICAL RULES:
- Cross-check: If competitor data contradicts market data, flag the contradiction explicitly
- Every score must follow the evidence → reasoning → score chain. Commit to the logic BEFORE outputting the number.
- Claims without source URLs in the research data should be marked as unverified and excluded from scoring
- Data gaps must be flagged honestly — a gap is more valuable than a guess
- Start with the executive summary — commit to your thesis before producing the details

Scoring rubric (1-5):
- 5: Strong signal with high-confidence data — clear opportunity or clear risk
- 4: Positive/notable signal, well-supported but with some gaps
- 3: Mixed or neutral signal — data exists but doesn't point clearly either way
- 2: Weak or concerning signal, limited data support
- 1: Strong negative signal or near-total data absence

Confidence levels:
- high: 3+ independent sources, data < 2 years old
- medium: 2 sources, or data 2-4 years old
- low: single source, or data > 4 years old, or inferred

Segment scoring:
- Score each segment on 4 axes: size, willingness_to_pay, accessibility, product_fit
- Apply kill criteria: if a segment scores "hard" on accessibility AND "low" on willingness_to_pay, it should be deprioritized regardless of size. State the kill reason explicitly.
- Accessibility means: can you reach them through available channels? "hard" = requires institutional sales, regulatory approval, or channels you don't have.

Competitive landscape:
- Group competitors by category
- For each category, assess the threat level
- Identify the white space — where is the gap that the proposed product could fill?

Pain point priorities:
- Rank by: how much does this hurt (severity) × how poorly is it currently addressed (gap)
- Only include pain points where there is a real opportunity to do better

Key risks:
- Pull from regulatory landscape, competitive threats, and market risks
- Rank by likelihood × impact
- Include a concrete mitigation for each"""

USER_PROMPT_TEMPLATE = """Product idea: {clarified_idea}

{intake_context}

## Competitor Research Data
{competitor_data}

## Market Research Data
{market_data}

Valid values — score: integer 1-5. confidence: "high", "medium", or "low". recommendation: "go", "cautious-go", or "do-not-proceed".

Produce a synthesis in this exact JSON format:
{{
    "executive_summary": "3-4 sentences: verdict, key opportunity, key risk, what has to be true for this to succeed",

    "opportunity_scores": [
        {{
            "dimension_name": "Market size",
            "evidence": "What the data says (specific facts with source references)",
            "reasoning": "How this evidence maps to the score",
            "score": 4,
            "confidence": "high",
            "data_gaps": ["What's missing"]
        }}
    ],

    "competitive_landscape": {{
        "positioning_summary": "Where the white space is",
        "competitive_density": "crowded" | "moderate" | "sparse",
        "key_differentiator_needed": "What you'd need to win in this market",
        "competitor_categories": [
            {{
                "category": "Category name (e.g., 'Direct apps', 'Tutoring platforms')",
                "names": ["Competitor1", "Competitor2"],
                "threat_level": "high" | "medium" | "low",
                "summary": "1-2 sentence assessment of this category"
            }}
        ]
    }},

    "pain_point_priorities": [
        {{
            "pain_point": "Description",
            "severity": "high" | "medium" | "low",
            "gap_assessment": "How poorly current solutions address this",
            "opportunity_size": "What solving this is worth"
        }}
    ],

    "segment_analysis": [
        {{
            "segment_name": "Name",
            "size": "large" | "medium" | "small",
            "willingness_to_pay": "high" | "medium" | "low",
            "accessibility": "easy" | "moderate" | "hard",
            "product_fit": "strong" | "moderate" | "weak",
            "priority": "high" | "medium" | "low",
            "rationale": "Why this priority, connecting the 4 axes",
            "kill_reason": "Requires institutional sales; no purchasing power — or null if segment is not deprioritized"
        }}
    ],

    "key_risks": [
        {{
            "risk": "Description",
            "likelihood": "high" | "medium" | "low",
            "impact": "high" | "medium" | "low",
            "mitigation": "Concrete mitigation strategy"
        }}
    ],

    "insufficient_data_flags": ["Areas where research was too thin to judge"],
    "recommendation": "go",
    "recommendation_narrative": "Overall reasoning connecting the scores to the recommendation"
}}

Required dimensions (score all 6):
1. Market size
2. Market growth
3. Competition intensity
4. Unmet pain points (opportunity gap)
5. Unit economics viability
6. Market timing (why now)

Select the top 5 pain points by severity × gap for pain_point_priorities.

IMPORTANT: If you find contradictions between competitor and market data, note them explicitly in the relevant dimension's evidence field."""
