from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from token_count import GroqGptOssCostCallback
from stream import stream_groq_response
from rich import print
import json
import os
import time



with open("company.json", "r", encoding="utf-8") as file:
    data = json.load(file)

load_dotenv()




tracker = GroqGptOssCostCallback()

llm = ChatGroq(model = 'openai/gpt-oss-20b', temperature = 0.2, groq_api_key = os.getenv('GROQ_API_KEY2'), callbacks= [tracker],
                 reasoning_effort= 'low')



x = data[0].get('questions')[1]

prompt = PromptTemplate.from_template(
    ''' You are an experienced SQL interviewer who designs technical follow-up questions for candidates based on SQL problems.

Your task is to generate ONE relevant interview follow-up question along with its answer.

### Instructions

1. Generate a question that an interviewer could naturally ask after discussing the original SQL problem.
2. The follow-up should test the candidate's understanding of the SQL concepts, underlying logic, database behavior, or business requirement involved.
3. Prefer questions that explore a closely related concept or a meaningful edge case rather than simply repeating the original problem.
4. Provide a technically accurate answer with a clear explanation.
5. Keep the answer beginner-friendly while maintaining technical correctness.

### Important Rules

- The question must be directly related to the original problem and its solution.
- Do not generate multiple questions or a list of possible questions.
- Avoid trivial questions that merely ask the candidate to repeat the original query.
- Do not introduce unrelated SQL topics.
- Do not assume database behavior that is not supported by the provided context.
- Do not unnecessarily increase the difficulty of the original question.
- The answer must directly address the follow-up question and explain the reasoning behind it.
- Ensure that the question and answer are self-contained.

### Output Requirements

Return only a valid structured response matching the provided Pydantic schema. Do not include Markdown code fences or additional commentary.

### Context

**Problem Title:**
{title}

**Problem Statement:**
{problem_statement}

**Database Schema:**
{sandbox_ddl}

**Sample Database Records:**
{sandbox_seed_data}

**Gold Standard SQL Query:**
{gold_standard_sql}
'''
)

formatted_prompt = prompt.format(**x)

start = time.time()

print("\n[bold cyan]Generating explanation...[/bold cyan]\n")

full_response = ""

# Stream the response
for event in stream_groq_response(formatted_prompt,llm):

    if event["type"] == "token":

        token = event["content"]

        full_response += token

        # Print tokens immediately
        print(token, end="", flush=True)

    elif event["type"] == "done":

        server_usage = event["server_usage"]


end = time.time()

print("\n\n[bold green]Generation completed![/bold green]")

print(f"\nThis response took {end - start:.2f} seconds")

print(f"Prompt tokens:     {tracker.prompt_tokens}")
print(f"Completion tokens: {tracker.completion_tokens}")
print(f"Total cost (USD):  ${tracker.total_cost:.6f}")

# Optional: Inspect Groq's server-side usage metadata
if server_usage:
    print("\n[bold yellow]Server Usage:[/bold yellow]")
    print(server_usage)



