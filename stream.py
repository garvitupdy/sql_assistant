
from typing import Any, Dict, Iterator, List, Union

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import PydanticOutputParser

from models import InterviewFollowUpResponse, UnderstandProblemResponse, UnderstandSQLLogicResponse

parser = PydanticOutputParser(pydantic_object= InterviewFollowUpResponse)


def stream_groq_response(
    messages: Union[str, List[BaseMessage]],
    llm
) -> Iterator[Dict[str, Any]]:
    """
    Streams tokens from a LangChain LLM in real time.

    Yields:
        {"type": "token", "content": str}
        {"type": "done", "full_text": str, "server_usage": dict | None}
    """

    chunks: List[str] = []
    server_usage = None

    for chunk in llm.stream(messages):

        # Capture usage metadata whenever it is available.
        usage = getattr(chunk, "usage_metadata", None)

        if usage:
            server_usage = usage

        content = chunk.content

        if not content:
            continue

        # Handle normal string responses.
        if isinstance(content, str):
            text = content

        elif isinstance(content, list):
            text = "".join(
                block if isinstance(block, str)
                else block.get("text", "")
                for block in content
                if isinstance(block, (str, dict))
                and (
                    isinstance(block, str)
                    or block.get("type") == "text"
                )
            )

        else:
            continue

        if text:
            chunks.append(text)

            yield {
                "type": "token",
                "content": text
            }

    full_text = "".join(chunks)
    parsed_response = parser.parse(full_text)

    print(f'Question: {parsed_response.question}')
    
    print(f'Answer: {parsed_response.answer}')

    yield {
        "type": "done",
        "server_usage": server_usage
    }



