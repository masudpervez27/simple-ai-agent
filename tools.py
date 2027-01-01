"""Tools: ordinary Python functions the model is allowed to ask for.

A tool has two parts:
  1. the function that does the work
  2. a description (schema) that tells the model when and how to use it
The model never runs code itself. It only says "please call X with these inputs".
"""
import ast
import operator
import re

import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "simple-research-agent/1.0 (educational demo)"}


def _wiki(**params):
    response = requests.get(WIKI_API, params={**params, "format": "json"},
                            headers=HEADERS, timeout=20)
    response.raise_for_status()
    return response.json()


def search_wikipedia(query):
    """Return the titles and short snippets of matching articles."""
    hits = _wiki(action="query", list="search", srsearch=query, srlimit=4)["query"]["search"]
    if not hits:
        return "No results."
    # Wikipedia marks matching words with HTML tags, which we do not need.
    return "\n".join(f"- {h['title']}: {re.sub('<[^>]+>', '', h['snippet'])}" for h in hits)


def read_article(title):
    """Return the beginning of one article as plain text."""
    pages = _wiki(action="query", prop="extracts", explaintext=1,
                  redirects=1, titles=title)["query"]["pages"]
    text = next(iter(pages.values())).get("extract", "")
    # Long tool results fill up the context quickly, so we only keep the start.
    return text[:4000] or "Article not found. Use search_wikipedia to get the exact title."


_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos, ast.Mod: operator.mod,
}


def calculator(expression):
    """Do exact math. (We walk the syntax tree instead of using the unsafe eval().)"""
    def solve(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = solve(node.left), solve(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](solve(node.operand))
        raise ValueError("Only numbers and + - * / % ** are allowed")

    return str(solve(ast.parse(expression, mode="eval").body))


def _schema(name, description, argument, argument_description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {argument: {"type": "string",
                                          "description": argument_description}},
                "required": [argument],
            },
        },
    }


FUNCTIONS = {
    "search_wikipedia": search_wikipedia,
    "read_article": read_article,
    "calculator": calculator,
}

SCHEMAS = [
    _schema("search_wikipedia", "Search Wikipedia for articles about a topic.",
            "query", "What to search for"),
    _schema("read_article", "Read the text of one Wikipedia article.",
            "title", "Exact article title from the search results"),
    _schema("calculator", "Calculate a math expression exactly.",
            "expression", "For example: (2025 - 1969) * 12"),
]
