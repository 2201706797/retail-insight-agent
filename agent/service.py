"""FastAPI 服务：把 Agent 封装成 HTTP 接口，可演示、可部署。"""
from fastapi import FastAPI
from pydantic import BaseModel
from . import evaluator

app = FastAPI(title="Retail Insight Agent", version="1.0")
_df = None


def get_df():
    global _df
    if _df is None:
        _df = evaluator.load_data()
    return _df


class Query(BaseModel):
    question: str
    mode: str = "optimized"


@app.get("/health")
def health():
    return {"status": "ok", "rows": len(get_df())}


@app.post("/query")
def query(q: Query):
    from . import core
    return core.run(get_df(), q.question, mode=q.mode)


@app.get("/tools")
def list_tools():
    from . import tools
    return [{"name": t["name"], "description": t["description"]}
            for t in tools.TOOL_SCHEMAS]
