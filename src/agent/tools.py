# src/agent/tools.py
"""What the agent can look up, as tools that a language model can choose from.

The model picks a tool and fills in its fields, and that is all it can do. It never writes SQL, and it
can't pick the business, because the tools are made for one business. Every tool only reads.
"""
from typing import Annotated, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.agent import figures
from src.agent.check import without_unknown_contacts
from src.agent.figures import REPORTS
from src.database import db

PASSAGES = 5  # How many passages one search of the documents returns
DOCUMENTS_COVER = ("GST, income tax, bank loans, MUDRA loans (Shishu, Kishore and Tarun), credit guarantees, customers who "
                   "pay late, and what counts as a micro, small or medium enterprise")

FromMonth = Annotated[str, Field(description="The first month, such as 2023-04. Leave it out for the latest 12 months.")]
ToMonth = Annotated[str, Field(description="The last month, such as 2023-12. Leave it out for the latest month.")]


class LookUpForm(BaseModel):
    """What to look up for a question. A model that hasn't chosen a tool by itself has to fill this in."""
    about: Literal["rules", "own figures", "both", "something else"]
    search: str
    report: Literal["none", *REPORTS, "bank_entries"]
    from_month: str
    to_month: str


def make_tools(business_id: str, search_engine, db_path=db.DB_PATH) -> list:
    """The tools for one business. Each returns a list of sources, or raises CannotLookUp."""
    categories = ", ".join(figures.bank_categories(business_id, db_path))

    @tool(description=f"Search official documents for rules. They are about {DOCUMENTS_COVER}.")
    def search_documents(
        query: Annotated[str, Field(description="One short search, in English", min_length=2, max_length=300)],
    ) -> list:
        return search_engine.hybrid_search(query, n_results=PASSAGES)

    @tool(description="Read a report about the business's own money. The reports are:\n"
                      + "\n".join(f"- {name}: {report.shows}" for name, report in REPORTS.items())
                      + "\nEach comes with its totals, and most with the average and the highest and lowest month.")
    def read_report(report: Literal[*REPORTS], from_month: FromMonth = "", to_month: ToMonth = "") -> list:
        return [figures.read_report(business_id, report, from_month, to_month, db_path)]

    @tool(description="Read single bank entries with their date and the balance after them. Use it for the bank "
                      "balance, the largest payment, or when something was paid. For totals, use read_report.")
    def read_bank_entries(
        order: Annotated[Literal["latest", "largest"], Field(description="Which entries come first")] = "latest",
        direction: Annotated[Literal["in", "out", "both"], Field(description="Money in, money out, or both")] = "both",
        category: Annotated[str, Field(description=f"One of: {categories}. Leave it out for all of them.")] = "",
        from_month: FromMonth = "",
        to_month: ToMonth = "",
    ) -> list:
        return [figures.read_bank_entries(business_id, direction, category, order, from_month, to_month, db_path)]

    @tool
    def check_financial_health() -> list:
        """Get the business's health score out of 100 with the reasons for it, and alerts about what to do next."""
        return [figures.read_health(business_id, db_path)]

    @tool
    def calculate(
        calculation: Annotated[str, Field(description="Such as (834208 - 522114) / 522114 * 100", max_length=200)],
    ) -> list:
        """Work out a sum, a difference or a percentage with numbers you have looked up."""
        return [figures.calculate(calculation)]

    return [search_documents, read_report, read_bank_entries, check_financial_health, calculate]


def in_words(name: str, fields: dict, found: list) -> str:
    """What the agent did with a tool, for the reader"""
    if name == "search_documents":
        return f"Searched the documents for “{without_unknown_contacts(fields['query'], [])[0]}”"
    if name == "calculate":
        return f"Worked out {' '.join(fields['calculation'].split())}"
    about, category = found[0]["metadata"], fields.get("category")
    return f"Read “{about['title']}”{f' for {category}' if category else ''}, {about['period']}"
