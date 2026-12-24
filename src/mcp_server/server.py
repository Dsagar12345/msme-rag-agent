# src/mcp_server/server.py
"""The document search and the GST figures as MCP tools, for any AI model to use.

The API's /ask endpoint writes answers with this project's own Gemini key. These tools leave the
writing to the model that calls them, such as the visitor's own AI on the page in web/, so they need
no key and have no hourly limit.

src/api/main.py serves them at /mcp. Every tool only reads.
"""
from typing import Annotated, Callable

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from src.database import db
from src.financial_intelligence.alert_system import ProactiveAlertSystem
from src.financial_intelligence.health_scorer import FinancialHealthScorer
from src.rag_engine.documents import describe_source
from src.rag_engine.shared import SearchNotReady, get_search

READS_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

BusinessId = Annotated[str, Field(description="The business's ID, such as BIZ001.", max_length=20)]


# ── What the tools return ──────────────────────────────────────────
class Passage(BaseModel):
    title: str
    publisher: str
    date: str = Field(description="When the document was published.")
    changed_since: str = Field(description="What has changed in the document since. Empty if nothing is known.")
    text: str


class SearchResults(BaseModel):
    passages: list[Passage] = Field(description="Best first.")


class Business(BaseModel):
    business_id: str
    name: str
    industry: str
    state: str
    business_size: str


class Businesses(BaseModel):
    businesses: list[Business]


class GstReturn(BaseModel):
    month: str = Field(description="Year and month, such as 2023-12.")
    sales: float = Field(description="Taxable value.")
    tax_on_sales: float
    credit_available: float = Field(description="Input tax credit the business could use.")
    credit_used: float
    paid_in_cash: float = Field(description="Tax left to pay after the credit.")
    days_late: int = Field(description="0 if the return was filed on time.")


class GstReturns(BaseModel):
    business_id: str
    currency: str = "INR"
    returns: list[GstReturn] = Field(description="Oldest first.")


class ScorePart(BaseModel):
    name: str
    score: float
    reason: str


class Alert(BaseModel):
    level: str = Field(description="CRITICAL, WARNING, INFO or POSITIVE.")
    title: str
    message: str
    action: str


class FinancialHealth(BaseModel):
    business_id: str
    score: float = Field(description="Out of 100.")
    rating: str
    parts: list[ScorePart]
    alerts: list[Alert] = Field(description="Most urgent first.")


# ── The server ─────────────────────────────────────────────────────
def build_mcp_server(load_search: Callable[[], dict] = get_search, db_path=db.DB_PATH) -> MCPServer:
    """The MCP server. Tests pass their own search and database."""
    server = MCPServer(
        "msme-rag-agent",
        title="MSME RAG Agent",
        instructions="Tax, loan and government-scheme documents for small Indian businesses, and the GST "
                     "returns of three made-up sample businesses.",
    )

    def find_business(business_id: str) -> dict:
        try:
            business = db.get_business(business_id, db_path)
        except db.DatabaseNotBuilt as problem:
            raise ToolError(str(problem)) from problem
        if business is None:
            raise ToolError(f"There is no business {business_id!r}. list_businesses gives the valid IDs.")
        return business

    def find_returns(business_id: str, last: int = None) -> list[dict]:
        returns = db.get_gst_returns(business_id, last, db_path)
        if not returns:
            raise ToolError(f"{business_id} has no GST returns.")
        return returns

    @server.tool(title="Search the documents", annotations=READS_ONLY)
    def search_documents(
        question: Annotated[str, Field(
            description="What to look for, in English, because the documents are in English.",
            min_length=3, max_length=300)],
        max_results: Annotated[int, Field(description="How many passages to return.", ge=1, le=8)] = 5,
    ) -> SearchResults:
        """Search official documents on GST, income tax, bank and MUDRA loans, late-paying customers and Udyam.

        They are published by CBIC, the Income Tax Department, RBI, MUDRA and the Ministry of MSME. Each
        passage comes with its document's date and what has changed in the document since, which may be
        about another part of it. If no passage answers the question, search again in other words.
        """
        try:
            engine = load_search()["search_engine"]
        except SearchNotReady as problem:
            raise ToolError(str(problem)) from problem

        passages = []
        for found in engine.hybrid_search(question, n_results=max_results):
            source = describe_source(found["metadata"])
            passages.append(Passage(title=source["title"], publisher=source["publisher"], date=source["date"],
                                    changed_since=source["note"], text=found["text"]))
        return SearchResults(passages=passages)

    @server.tool(title="List the businesses", annotations=READS_ONLY)
    def list_businesses() -> Businesses:
        """List the sample businesses with their IDs. They and all their figures are made up."""
        try:
            return Businesses(businesses=[Business(**business) for business in db.list_businesses(db_path)])
        except db.DatabaseNotBuilt as problem:
            raise ToolError(str(problem)) from problem

    @server.tool(title="Read the GST returns", annotations=READS_ONLY)
    def get_gst_returns(
        business_id: BusinessId,
        months: Annotated[int, Field(description="How many of the latest months to return.", ge=1, le=24)] = 6,
    ) -> GstReturns:
        """Read a business's own monthly figures: sales, GST, tax credit and late filings, in rupees.

        Use it for questions about the business's sales or tax. The last return in the list is the
        latest one there is, so "last month" means that month.
        """
        find_business(business_id)
        return GstReturns(business_id=business_id, returns=[
            GstReturn(
                month=record["period_start"][:7],
                sales=record["taxable_value"],
                tax_on_sales=record["total_tax_collected"],
                credit_available=record["itc_available"],
                credit_used=record["itc_utilized"],
                paid_in_cash=record["net_gst_payable"],
                days_late=record["late_filing_days"],
            )
            for record in find_returns(business_id, months)
        ])

    @server.tool(title="Check the financial health", annotations=READS_ONLY)
    def get_financial_health(business_id: BusinessId) -> FinancialHealth:
        """Score a business's financial health out of 100, with the reasons and any alerts.

        Fixed rules work this out from all of its GST returns. Use it for questions such as "How is my
        business doing?" or "Is there anything I should fix?"
        """
        business = find_business(business_id)
        returns = find_returns(business_id)
        report = FinancialHealthScorer().calculate_overall_score(business_id, returns)
        alerts = ProactiveAlertSystem().generate_all_alerts(business_id, returns, business)
        return FinancialHealth(
            business_id=business_id,
            score=report["overall_score"],
            rating=report["rating"].capitalize(),
            parts=[
                ScorePart(name=name.replace("_", " ").capitalize().replace("Gst", "GST"), score=part["score"],
                          reason=part.get("message") or part.get("details", ""))
                for name, part in report["scores"].items()
            ],
            alerts=[
                Alert(level=alert["type"], title=alert["title"], message=alert["message"], action=alert["action"])
                for alert in alerts
            ],
        )

    return server
