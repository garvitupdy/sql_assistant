
from pydantic import BaseModel, Field, ConfigDict


# Common configuration
class StructuredResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")



class RelevantData(StructuredResponse):
    table_name: str = Field(
        description="Name of the relevant database table."
    )

    columns: list[str] = Field(
        description="Relevant columns from this table."
    )

    relevance: str = Field(
        description="Why these columns are important for solving the problem."
    )


class UnderstandProblemResponse(StructuredResponse):

    problem_understanding: str = Field(
        description="Explain the problem in simple beginner-friendly language."
    )

    business_context: str = Field(
        description="Explain the business objective behind this question."
    )

    required_output: str = Field(
        description="Describe exactly what information the query must return."
    )

    relevant_data: list[RelevantData] = Field(
        description="Identify the relevant tables and columns and explain their importance."
    )

    approach: list[str] = Field(
        description="Ordered logical steps to approach the problem without revealing the SQL query."
    )



class ClauseBreakdown(StructuredResponse):

    sql_component: str = Field(
        description="The exact SQL clause, function, or expression from the gold-standard query."
    )

    purpose: str = Field(
        description="What this SQL component does."
    )

    explanation: str = Field(
        description="Explain how this component works in the context of this problem."
    )


class CommonMistake(StructuredResponse):

    mistake: str = Field(
        description="A common SQL mistake related to this problem."
    )

    consequence: str = Field(
        description="Explain why this mistake would produce an incorrect or unexpected result."
    )


class UnderstandSQLLogicResponse(StructuredResponse):

    query_overview: str = Field(
        description="Give a high-level explanation of how the gold-standard query solves the problem."
    )

    clause_breakdown: list[ClauseBreakdown] = Field(
        description="Break down the important SQL components individually."
    )

    execution_flow: list[str] = Field(
        description="Explain the logical execution process step by step in beginner-friendly language."
    )

    why_it_works: str = Field(
        description="Explain why the combination of SQL operations correctly solves the original problem."
    )

    common_mistakes: list[CommonMistake] = Field(
        description="Highlight common mistakes and their consequences."
    )




class InterviewFollowUpResponse(StructuredResponse):

    question: str = Field(...,
        description="A relevant interview follow-up question based on the original SQL problem."
    )

    answer: str = Field(...,
        description="A clear, technically correct, beginner-friendly answer."
    )
