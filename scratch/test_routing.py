
import os
from dotenv import load_dotenv
load_dotenv()

from astraea import AstraeaAgent

agent = AstraeaAgent()

queries = [
    "Explain PagedAttention in vLLM and its benefit for concurrent requests.",
    "What is AWQ quantization and how does it compare to GPTQ?",
    "How does LangGraph differ from LangChain Agents?",
]

for q in queries:
    print(f"\nQuery: {q}")
    result = agent.run(q)
    print(f"Routed to: {result['route_used']}")
    print(f"Answer snippet: {result['answer'][:100]}...")
