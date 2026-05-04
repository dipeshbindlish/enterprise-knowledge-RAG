from src.tools.finance_tool import get_financials

TOOLS = {
    "finance_tool": {
        "description": "Provides Tesla revenue data by year",
        "function": get_financials
    }
}