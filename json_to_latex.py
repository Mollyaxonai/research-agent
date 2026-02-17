
import json
from pathlib import Path
import re

# =============================
# -------- SETTINGS ----------
# =============================

OUTPUT_DIR = Path("C:\\Users\\LENOVO\\Desktop\\research_agent")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_TEX = OUTPUT_DIR / "or_paper.tex"


# =============================
# ----- LATEX HELPERS --------
# =============================

def latex_escape(text: str) -> str:
    """Escape LaTeX special characters."""
    if not isinstance(text, str):
        return text

    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    regex = re.compile("|".join(re.escape(k) for k in replacements.keys()))
    return regex.sub(lambda m: replacements[m.group()], text)


def section(title: str, body: str) -> str:
    return f"\\section{{{latex_escape(title)}}}\n{body}\n\n"


def subsection(title: str, body: str) -> str:
    return f"\\subsection{{{latex_escape(title)}}}\n{body}\n\n"


# =============================
# ----- MAIN CONVERTER -------
# =============================

def convert_to_latex(paper: dict) -> str:
    """Convert paper JSON into LaTeX document."""

    title = latex_escape(paper["title"])
    abstract = latex_escape(paper["abstract"])

    intro = latex_escape(paper["introduction"])
    related = latex_escape(paper["related_literature"])
    model = latex_escape(paper["model"])
    analysis = latex_escape(paper["analysis_results"])
    numerical = latex_escape(paper["numerical_study"])
    insights = latex_escape(paper["managerial_insights"])
    limitations = latex_escape(paper["limitations_and_future_work"])

    latex_doc = rf"""
    \documentclass[11pt]{{article}}

    \usepackage{{amsmath,amssymb,amsthm}}
    \usepackage{{geometry}}
    \usepackage{{hyperref}}
    \usepackage{{setspace}}
    \geometry{{margin=1in}}
    \onehalfspacing

    \title{{{title}}}
    \author{{}}
    \date{{}}

    \begin{{document}}

    \maketitle

    \begin{{abstract}}
    {abstract}
    \end{{abstract}}

    {section("Introduction", intro)}

    {section("Related Literature", related)}

    {section("Model", model)}

    {section("Analysis and Results", analysis)}

    {section("Numerical Study", numerical)}

    {section("Managerial Insights", insights)}

    {section("Limitations and Future Work", limitations)}

    \end{{document}}
    """

    return latex_doc.strip()


# =============================
# --------- RUNNER ----------
# =============================

def json_to_latex():
    # You can pass the topic via env var or edit below.
    from pathlib import Path
    import json
    # Load the saved research topics file
    json_path = Path(r"C:\Users\LENOVO\Desktop\research_agent\paper_agent_full_trace.json")

    if not json_path.exists():
        raise FileNotFoundError(
            f"Could not find JSON file at {json_path}\n"
            "Update the path or provide the JSON."
        )

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # expects structure: data["current_paper"]
    paper = data.get("current_paper")

    if paper is None:
        raise ValueError("JSON does not contain 'current_paper'.")

    latex_text = convert_to_latex(paper)

    with open(OUTPUT_TEX, "w", encoding="utf-8") as f:
        f.write(latex_text)

    return latex_text


if __name__ == "__main__":
    json_to_latex()
