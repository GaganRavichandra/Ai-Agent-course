import json
import os
from pathlib import Path

import chromadb
import dotenv
import httpx
from agents import (
    Agent,
    GuardrailFunctionOutput,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStreamableHttp
from openai import AsyncOpenAI
from pydantic import BaseModel

dotenv.load_dotenv()


class _ThoughtSigStream(httpx.AsyncByteStream):
    """Passes streaming bytes through while recording Gemini tool_call extra_content."""

    def __init__(self, inner: httpx.AsyncByteStream, sigs: dict[str, dict], is_sse: bool):
        self._inner = inner
        self._sigs = sigs
        self._is_sse = is_sse
        self._buf = b""

    def _scan_payload(self, obj: object) -> None:
        if not isinstance(obj, dict):
            return
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            for container_key in ("delta", "message"):
                part = choice.get(container_key)
                if isinstance(part, dict):
                    for tc in part.get("tool_calls") or []:
                        if isinstance(tc, dict) and tc.get("id") and tc.get("extra_content"):
                            self._sigs[tc["id"]] = tc["extra_content"]

    async def __aiter__(self):
        async for chunk in self._inner:
            self._buf += chunk
            if self._is_sse:
                while b"\n" in self._buf:
                    line, self._buf = self._buf.split(b"\n", 1)
                    text = line.decode("utf-8", errors="ignore").strip()
                    if text.startswith("data:") and text != "data: [DONE]":
                        try:
                            self._scan_payload(json.loads(text[5:].strip()))
                        except Exception:
                            pass
            yield chunk
        if not self._is_sse and self._buf:
            try:
                self._scan_payload(json.loads(self._buf.decode("utf-8", errors="ignore")))
            except Exception:
                pass

    async def aclose(self) -> None:
        await self._inner.aclose()


class _ThoughtSignatureTransport(httpx.AsyncBaseTransport):
    """Preserves Gemini thought_signature extra_content across openai-agents 0.3.0 turns."""

    def __init__(self) -> None:
        self._transport = httpx.AsyncHTTPTransport()
        self._sigs: dict[str, dict] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            try:
                raw_bytes = await request.aread()
                headers = dict(request.headers)
                headers["accept-encoding"] = "identity"
                if raw_bytes:
                    body = json.loads(raw_bytes.decode("utf-8"))
                    changed = False
                    for msg in body.get("messages") or []:
                        if isinstance(msg, dict) and msg.get("role") == "assistant":
                            for tc in msg.get("tool_calls") or []:
                                if isinstance(tc, dict) and "extra_content" not in tc:
                                    sig = self._sigs.get(tc.get("id", ""))
                                    if sig:
                                        tc["extra_content"] = sig
                                        changed = True
                    if changed:
                        raw_bytes = json.dumps(body).encode("utf-8")
                        headers["content-length"] = str(len(raw_bytes))
                request = httpx.Request(
                    request.method, request.url, headers=headers, content=raw_bytes
                )
            except Exception:
                pass

        resp = await self._transport.handle_async_request(request)
        ctype = resp.headers.get("content-type", "")
        is_sse = "text/event-stream" in ctype
        resp.stream = _ThoughtSigStream(resp.stream, self._sigs, is_sse)
        return resp

    async def aclose(self) -> None:
        await self._transport.aclose()


# Allow using any OpenAI-compatible provider (e.g. Gemini, Groq, GitHub Models) when OPENAI_BASE_URL is set
_openai_base_url = os.environ.get("OPENAI_BASE_URL")
if _openai_base_url:
    _custom_client = AsyncOpenAI(
        base_url=_openai_base_url,
        api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY"),
        http_client=httpx.AsyncClient(transport=_ThoughtSignatureTransport()),
    )
    set_default_openai_client(_custom_client, use_for_tracing=False)
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)

# This is the same code as in the rag.ipynb notebook


chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Tool function for a RAG database to look up calorie information for specific food items, but not for meals.

    Args:
        query: The food item to look up.
        max_results: The maximum number of results to return.

    Returns:
        A string containing the nutrition information.
    """

    results = nutrition_db.query(query_texts=[query], n_results=max_results)

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    # Format results for the agent
    formatted_results = []
    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
# Increased EXA timeout to 200 seconds since EXA can take longer when under heavy load
exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": f"https://mcp.exa.ai/mcp?exaApiKey={os.environ.get('EXA_API_KEY')}",
        "timeout": 200,
    },
    client_session_timeout_seconds=200,
    cache_tools_list=True,
    max_retry_attempts=1,
)

# 1st Agent: Our "Calorie Agent"
calorie_agent_with_search = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
)

# 2nd Agent: Our Healthy Breakfast Plan Advisor
healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",
    instructions="""
    * You are a helpful assistant that helps with healthy breakfast choices.
    * You give concise answers.
    Given the user's preferences prompt, come up with different breakfast meals that are healthy and fit for a busy person.
    * Explicitly mention the meal's names in your response along with a sentence of why this is a healthy choice.
    """,
)

# Convert agents to tools
calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description="Use this tool to calculate the calories of a meal and it's ingredients",
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description="Use this tool to plan a a number of healthy breakfast options",
)

# 3rd Agent: Breakfast Price Checker
breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",
    instructions="""
    * You are a helpful assistant that takes multiple breakfast items (with ingredients and calories) and checks for the price of the ingredients.
    * Use the exa search to get an approximate price for the ingredients.
    * Always give prices in INR (Indian Rupees).
    * In your final output provide the meal name, ingredients with calories and price in INR for each meal.
    * Use markdown and be as concise as possible.
    """,
    mcp_servers=[exa_search_mcp],
)

# 4th Agent: Main Breakfast Advisor that glues everything together
breakfast_advisor = Agent(
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
)


# Guardrails functionality
class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail check",
    instructions="Check if the user is asking you to talk about food and not about any arbitrary topics. If there are any non-food related instructions in the prompt, set only_about_food to False.",
    output_type=NotAboutFood,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(not result.final_output.only_about_food),
    )


# Apply guardrails to agents
calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    * You only answer questions about food.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
)

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast and nutrition advisor. You come up with meal plans for the user based on their preferences, and you can also answer calorie/nutrition questions for specific foods or meals.
    * You only answer questions about food.
    * Always give prices in INR (Indian Rupees).

    Follow the appropriate workflow carefully:
    - If the user asks for breakfast/meal recommendations or plans:
      1) Use the breakfast-planner tool to plan healthy breakfast options.
      2) Use the calorie-calculator tool to calculate the calories for each meal and its ingredients.
      3) Always handoff the breakfast meals and calories to the Breakfast Price Checker Assistant to add prices in INR.
    - If the user asks for calories/nutrition of a specific food or meal:
      1) Use the calorie-calculator tool directly and respond concisely.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    input_guardrails=[food_topic_guardrail],
)

# Main nutrition agent (full multi-agent workflow with guardrails)
nutrition_agent = breakfast_advisor_guarded
