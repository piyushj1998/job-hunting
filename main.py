import json
import os
from typing import List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from tavily import TavilyClient

load_dotenv()

tavily_search = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


class JobListing(BaseModel):
  title: str = Field(description="Exact job title")
  company: str = Field(description="Hiring company name")
  location: str = Field(description="Job location, e.g. Gurugram, Haryana")
  url: str = Field(description="Direct LinkedIn job URL")


class JobSearchResponse(BaseModel):
  summary: str = Field(description="Brief overview of the matching jobs found")
  jobs: List[JobListing] = Field(default_factory=list)


def fetch_jobs(query: str) -> str:
  response = tavily_search.search(
      query=query,
      include_domains=["linkedin.com"],
      max_results=5,
  )
  compact_results = [
      {
          "title": item.get("title", ""),
          "url": item.get("url", ""),
          "snippet": item.get("content", "")[:300],
      }
      for item in response.get("results", [])
  ]
  return json.dumps(compact_results, ensure_ascii=False)


llm = ChatOllama(model="qwen2.5-coder:3b", temperature=0)
structured_llm = llm.with_structured_output(JobSearchResponse)

raw_jobs = fetch_jobs("full stack developer jobs LinkedIn Gurugram")

structured: JobSearchResponse = structured_llm.invoke([
    SystemMessage(
        content=(
            "Extract 5 real full stack developer jobs strictly from the JSON"
            " data below. Never invent companies, locations, or URLs."
        )
    ),
    HumanMessage(content=raw_jobs),
])

print(structured.model_dump_json(indent=2))