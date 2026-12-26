"""Offline tests for the actual modular agent and index."""
import json
import unittest
from types import SimpleNamespace
import pandas as pd

from agents.rag_builder import DynamicRAGBuilderAgent
from rag.retrieval import retrieve


class Planner:
    def __init__(self, plan):
        self.plan = plan
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=json.dumps(self.plan))


class InvalidPlanner:
    def invoke(self, messages):
        return SimpleNamespace(content="not JSON")


class MockEmbeddings:
    def __init__(self, fail=False):
        self.embeddings = self
        self.fail = fail

    def create(self, model, input):
        if self.fail:
            raise RuntimeError("simulated API outage")
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=[1., float(len(value) % 13 + 1), 2.])
            for i, value in enumerate(input)
        ])


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "id": [f"ORDER{i}" for i in range(120)],
            "sales": list(range(120)),
            "region": ["East", "West"] * 60,
            "date": pd.date_range("2024-01-01", periods=120).astype(str),
        })
        self.schema = {"id": {"type": "ID"}, "date": {"type": "datetime"}}
        self.plan = {
            "rows_per_chunk": 8, "row_budget": 100,
            "numeric_columns": ["sales", "bogus"], "category_columns": ["region"],
            "group_columns": ["region"], "date_columns": ["date"],
            "text_columns": [], "frequency": "M", "retrieval": "hybrid",
        }

    def test_numeric_group_and_time(self):
        client = MockEmbeddings()
        idx, chunks, state = DynamicRAGBuilderAgent(
            self.df, self.schema, Planner(self.plan), client).build()
        self.assertEqual(state["coverage"]["fully_indexed_rows"], 120)
        self.assertEqual(state["plan"]["numeric_columns"], ["sales"])
        self.assertEqual(len(idx["vectors"]), len(chunks))
        self.assertTrue(any("[GROUP: region by sales" in c for c in chunks))
        self.assertTrue(any("[TIME: date by sales" in c for c in chunks))
        self.assertTrue(retrieve("ORDER119", idx, chunks, client)[0].startswith("[INDEX COVERAGE]"))
        self.assertLessEqual(len(chunks), 1000)
        self.assertTrue(all(len(c) <= 6000 for c in chunks))

    def test_narrative_text(self):
        df = pd.DataFrame({"comment": ["refund " + "a "*4000, "shipping problem", "delivery successful"],
                           "ticket": ["T0", "T1", "T2"]})
        plan = {"rows_per_chunk": 1, "row_budget": 20, "text_columns": ["comment"], "retrieval": "lexical"}
        idx, chunks, state = DynamicRAGBuilderAgent(
            df, {"comment": {"type": "text"}}, Planner(plan), MockEmbeddings()).build()
        self.assertEqual(idx["mode"], "lexical")
        self.assertEqual(state["coverage"]["fully_indexed_rows"], 3)
        self.assertTrue(any("[TEXT: comment" in c for c in chunks))
        self.assertTrue(any("shipping problem" in c for c in retrieve("shipping problem", idx, chunks, None)))

    def test_large_csv_coverage_and_review(self):
        df = pd.DataFrame({"value": range(2000)})
        planner = Planner({"rows_per_chunk": 1, "row_budget": 4, "retrieval": "lexical"})
        idx, chunks, state = DynamicRAGBuilderAgent(df, {}, planner, MockEmbeddings()).build()
        self.assertEqual(planner.calls, 2)
        self.assertEqual(state["coverage"]["fully_indexed_rows"], 4)
        self.assertEqual(state["coverage"]["row_coverage"], "partial")
        self.assertTrue(any("[ROWS 1999-1999" in c for c in chunks))

    def test_invalid_plan_and_embedding_outage(self):
        idx, chunks, state = DynamicRAGBuilderAgent(
            self.df, self.schema, InvalidPlanner(), MockEmbeddings(fail=True)).build()
        self.assertEqual(idx["mode"], "lexical")
        self.assertEqual(state["trace"][0]["status"], "fallback")
        self.assertTrue(retrieve("ORDER119", idx, chunks, None))


if __name__ == "__main__":
    unittest.main()
