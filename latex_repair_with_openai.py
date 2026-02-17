from __future__ import annotations

import os
from pathlib import Path
from openai import OpenAI
from json_to_latex import json_to_latex

PROMPT_TEMPLATE = r"""
You are a LaTeX editor and technical copyeditor for an Operations Research paper.

GOAL
Rewrite the LaTeX source I provide so it:
(1) compiles cleanly,
(2) renders equations properly, and
(3) is easier to read and understand,
while preserving the original technical meaning.

NON-NEGOTIABLE RULES
1) Do NOT invent new content, claims, references, data, or equations.
2) Do NOT delete content. You may reflow, rewrap, reorganize, and lightly rewrite for clarity.
3) Preserve the paper’s technical meaning EXACTLY. Do not change assumptions, definitions, objectives, constraints, results, or conclusions.
4) You MAY rephrase sentences to improve readability, but do NOT add new ideas or new results. If something is ambiguous, keep it but make the phrasing clearer without introducing extra assumptions.
5) Output ONLY the final LaTeX source. No commentary, no explanations.

WHAT TO FIX / IMPROVE

A) STRUCTURE:
- Ensure clean LaTeX structure: \title, abstract, \section/\subsection/\paragraph.
- Break long blocks into paragraphs with blank lines.
- Convert obvious lists into itemize/enumerate.
- Keep section names close to original unless restructuring improves clarity.

B) MATH / EQUATIONS:
- Any mathematical expression must be in math mode.
- Convert equation-like text into:
  - inline math: \( ... \)
  - display math: \[ ... \] or align* for multi-line equations
- Common patterns:
  - subscripts/superscripts: x_t, r_t, L_t, L^{(1)}_t, L^{(2)}_t
  - sets: {0,1}, M={1,...,K}
  - mappings: A(x_t)
- Escape braces in math with \{ \}. Do NOT escape underscores inside math mode.
- Use consistent notation and consistent variable formatting throughout.

C) LATEX SANITY:
- Keep packages minimal/standard: amsmath, amssymb, geometry, hyperref, setspace are OK.
- Escape special characters in TEXT (%, &, #, _) but NOT inside math mode.
- Remove accidental escapes that break math (e.g., x\_t -> \(x_t\)).
- Ensure the output compiles on Overleaf.

D) CLARITY / READABILITY (IMPORTANT):
- Rewrite overly dense/晦涩 sentences into clearer academic English WITHOUT changing meaning.
- Prefer short sentences and active voice when appropriate.
- Add brief connective phrases to improve flow (e.g., “Therefore,” “In contrast,”) but do not add new claims.
- Ensure each paragraph has a clear topic sentence when possible.
- Where variables/parameters first appear in prose, ensure they are typeset in math mode and briefly described if the text already implies their role.
  - You may add a short parenthetical clarification ONLY if it is directly implied by the surrounding text.
  - Example allowed: “\(x_t\) (the decision at time \(t\))” ONLY if the text already describes \(x_t\) as the decision variable.
- Keep terminology consistent (do not swap technical terms for different ones).
- Do not expand or add long explanations; clarity improvements should be local and concise.

DELIVERABLE
Return the fully corrected and clarity-improved LaTeX document as a single LaTeX source (no extra text).

---BEGIN LATEX---
<<LATEX_TEXT>>
---END LATEX---
""".strip()



def repair_latex_with_openai(latex_text: str, model: str) -> str:
    """
    Sends LaTeX to OpenAI and returns corrected LaTeX.
    Uses Responses API.
    """
    client = OpenAI()

    prompt = PROMPT_TEMPLATE.replace("<<LATEX_TEXT>>", latex_text)

    resp = client.responses.create(
        model=model,
        input=prompt,
        # Optional: you can raise/lower this depending on document length
        max_output_tokens=8000,
    )

    # The SDK exposes the model's final text as `output_text` for convenience.
    # If your SDK version differs, print(resp) once and adapt accordingly.
    out = getattr(resp, "output_text", None)
    if not out:
        raise RuntimeError("No output_text received from the API response.")

    return out.strip()


def main():
    # -------- CONFIG --------
    # Point this at the LaTeX file produced by your JSON->LaTeX script
    INPUT_TEX = Path(r"C:\Users\LENOVO\Desktop\research_agent\or_paper.tex")
    OUTPUT_TEX = Path(r"C:\Users\LENOVO\Desktop\research_agent\or_paper_fixed.tex")

    # Choose a model. Keep it configurable via env var so you can swap easily.
    # Example: setx OPENAI_MODEL "gpt-4.1-mini"
    model = os.getenv("OPENAI_MODEL", "gpt-5.2")

    if not INPUT_TEX.exists():
        raise FileNotFoundError(f"Input .tex not found: {INPUT_TEX}")

    latex_text = json_to_latex()

    fixed = repair_latex_with_openai(latex_text, model=model)
    
    OUTPUT_ZIP = Path(r"C:\Users\LENOVO\Desktop\research_agent\or_paper_fixed.zip")
    save_overleaf_zip(OUTPUT_ZIP, fixed, main_name="main.tex")
    OUTPUT_TEX.write_text(fixed, encoding="utf-8")
    print(f"Wrote repaired LaTeX to: {OUTPUT_TEX}")

def save_overleaf_zip(zip_path: Path, tex_content: str, main_name: str = "main.tex") -> None:
    """
    Create an Overleaf-ready zip containing a single LaTeX main file.
    """
    import zipfile

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(main_name, tex_content)


if __name__ == "__main__":
    main()
