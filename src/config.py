import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    def __init__(self):
        self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        self.tavily_api_key = os.environ.get("TAVILY_API_KEY")

        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is required")
        if not self.tavily_api_key:
            raise ValueError("TAVILY_API_KEY environment variable is required")

        self.default_model = os.environ.get("MODEL", "claude-sonnet-4-20250514")
        self.max_search_results = 10
        self.max_retries = 3
        self.session_dir = "sessions"
        self.log_dir = "logs"
