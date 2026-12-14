"""Comprehensive test suite for the CrewAI Game Multi-Agent System with FastMCP."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from config import DB_PATH, MCP_SERVER_SCRIPT, OLLAMA_MODEL_NAME, PRIMARY_DEMO_QUERY
from crewai import Process
from crew_workflow import (
    GameMultiAgentWorkflow,
    OllamaUnavailableError,
    check_ollama_status,
    extract_final_verified_answer,
)
from database import GameDatabase, GameDatabaseError, normalize_text
from tools import (
    MCPFactAuditTool,
    MCPGameClient,
    MCPGameSearchTool,
    analyze_mcp_records,
    classify_record_type,
    validate_answer_against_mcp_records,
)


# ---------------------------------------------------------------------------
# 1. Game database connectivity
# ---------------------------------------------------------------------------
class TestGameDatabaseConnectivity:
    def test_database_exists_and_connects(self) -> None:
        db = GameDatabase(db_path=DB_PATH)
        assert db.exists(), f"Expected SQLite database at {DB_PATH}"
        with db.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM games").fetchone()
            assert row is not None
            assert row["cnt"] > 1000

    def test_database_stats_include_source_metadata(self) -> None:
        stats = GameDatabase(db_path=DB_PATH).get_stats()
        assert stats["status"] == "ok"
        assert stats["total_games"] > 1000
        assert "dataset_name" in stats["metadata"]
        assert "RAWG" in stats["metadata"]["dataset_name"]
        assert "CC0-1.0" in stats["metadata"]["license"]


# ---------------------------------------------------------------------------
# 2. Actual game-record retrieval
# ---------------------------------------------------------------------------
class TestGameRecordRetrieval:
    def test_retrieve_well_known_game(self) -> None:
        result = GameDatabase(db_path=DB_PATH).search_games("Portal 2")
        assert result["status"] == "ok"
        assert result["match_count"] >= 1
        titles = [rec["title"] for rec in result["records"]]
        assert any("Portal 2" in title for title in titles)
        first = result["records"][0]
        assert isinstance(first["game_id"], int)
        assert first["slug"]
        assert first["title"]

    def test_empty_and_punctuation_only_queries_handled(self) -> None:
        db = GameDatabase(db_path=DB_PATH)
        empty_res = db.search_games("   ")
        assert empty_res["status"] == "error"
        assert empty_res["match_count"] == 0
        assert empty_res["records"] == []

        punct_res = db.search_games(":::---!!!")
        assert punct_res["status"] == "error"
        assert punct_res["match_count"] == 0

    def test_normalize_text_preserves_words_without_punctuation(self) -> None:
        assert normalize_text("Minecraft: Story Mode — Season Two") == (
            "minecraft story mode season two"
        )


# ---------------------------------------------------------------------------
# 3. MCP server connectivity
# ---------------------------------------------------------------------------
class TestMCPServerConnectivity:
    def test_fastmcp_server_connects_and_lists_search_games(self) -> None:
        client = MCPGameClient(server_script=MCP_SERVER_SCRIPT, db_path=DB_PATH)
        status = client.check_connection()
        assert status["status"] == "ok", f"MCP connection failed: {status}"
        tool_names = [t["name"] for t in status["tools"]]
        assert "search_games" in tool_names


# ---------------------------------------------------------------------------
# 4. search_games tool execution & 5. Six matching records for Minecraft Story Mode
# ---------------------------------------------------------------------------
class TestMCPSearchGamesTool:
    def test_mcp_search_games_returns_six_records_for_minecraft_story_mode(self) -> None:
        client = MCPGameClient(server_script=MCP_SERVER_SCRIPT, db_path=DB_PATH)
        result = client.search_games(PRIMARY_DEMO_QUERY)

        assert result["status"] == "ok"
        assert result["query"] == PRIMARY_DEMO_QUERY
        assert result["match_count"] == 6
        assert result["total_matches"] == 6
        assert len(result["records"]) == 6

        expected_ids = {15916, 742, 28039, 44531, 43540, 43728}
        actual_ids = {rec["game_id"] for rec in result["records"]}
        assert actual_ids == expected_ids

        for rec in result["records"]:
            assert "minecraft" in rec["title"].lower()
            assert "story mode" in rec["title"].lower()

    def test_crewai_tool_wrapper_invokes_real_mcp_and_records_history(self) -> None:
        tool = MCPGameSearchTool(db_path=DB_PATH, server_script=MCP_SERVER_SCRIPT)
        raw_json = tool._run(query=PRIMARY_DEMO_QUERY)
        parsed = json.loads(raw_json)

        assert parsed["status"] == "ok"
        assert parsed["match_count"] == 6
        assert len(tool.call_history) == 1
        assert tool.call_history[0]["tool"] == "search_games"
        assert tool.call_history[0]["arguments"]["query"] == PRIMARY_DEMO_QUERY
        assert tool.last_result is not None
        assert tool.last_result["match_count"] == 6

    def test_mcp_search_games_handles_empty_query(self) -> None:
        client = MCPGameClient(server_script=MCP_SERVER_SCRIPT, db_path=DB_PATH)
        result = client.search_games("")
        assert result["status"] == "error"
        assert result["match_count"] == 0
        assert result["records"] == []


# ---------------------------------------------------------------------------
# 6. All three agents configured correctly
# ---------------------------------------------------------------------------
class TestThreeAgentConfiguration:
    def test_three_specialized_agents_and_sequential_crew_config(self) -> None:
        workflow = GameMultiAgentWorkflow(db_path=DB_PATH)
        crew, tasks = workflow.build_crew(PRIMARY_DEMO_QUERY)

        assert len(crew.agents) == 3
        assert len(tasks) == 3
        assert crew.process == Process.sequential

        data_agent, answer_agent, reviewer_agent = crew.agents
        assert data_agent.role == "Game Data Agent"
        assert answer_agent.role == "Game Answer Agent"
        assert reviewer_agent.role == "Game Reviewer Agent"

        # Agent 1 has search_games; Agent 2 analyzes only; Agent 3 has independent MCP audit tool.
        assert [t.name for t in data_agent.tools] == ["search_games"]
        assert len(answer_agent.tools) == 0
        assert [t.name for t in reviewer_agent.tools] == ["verify_against_mcp_records"]

        # Sequential task handoff via explicit CrewAI context chaining and guardrails.
        data_task, answer_task, reviewer_task = tasks
        assert data_task.agent is data_agent
        assert answer_task.agent is answer_agent
        assert reviewer_task.agent is reviewer_agent
        assert data_task in (answer_task.context or [])
        assert answer_task in (reviewer_task.context or [])
        assert data_task.guardrail is not None
        assert reviewer_task.guardrail is not None

        # Local Ollama qwen2.5:1.5b configured with no external APIs.
        assert OLLAMA_MODEL_NAME in str(workflow.llm.model)
        assert getattr(workflow.llm, "provider", "") == "ollama"
        assert "localhost:11434" in str(getattr(workflow.llm, "base_url", ""))


# ---------------------------------------------------------------------------
# 7. Sequential CrewAI execution & 8. Final response matching DB records
# ---------------------------------------------------------------------------
class TestEndToEndSequentialExecution:
    def test_live_three_agent_sequential_execution_with_ollama(self) -> None:
        ollama_status = check_ollama_status()
        if ollama_status["status"] != "ok":
            pytest.skip(f"Local Ollama not ready: {ollama_status['error']}")

        workflow = GameMultiAgentWorkflow(db_path=DB_PATH, verbose=False)
        result = workflow.run(PRIMARY_DEMO_QUERY, check_environment=True)

        # Verify Agent 1 genuinely invoked the MCP search_games tool
        assert len(result.mcp_calls) >= 1, "Expected Agent 1 to invoke MCP search_games"
        assert result.mcp_result is not None
        assert result.mcp_result["status"] == "ok"
        assert result.mcp_result["match_count"] == 6

        # Verify all three agents produced non-empty, distinct outputs
        assert result.data_agent_output
        assert result.answer_agent_output
        assert result.reviewer_agent_output
        assert result.final_answer
        assert result.data_agent_output != result.answer_agent_output
        assert result.answer_agent_output != result.reviewer_agent_output

        # Verify final response matches retrieved SQLite database records
        db_records = result.mcp_result["records"]
        final_norm = normalize_text(result.final_answer)
        reviewer_norm = normalize_text(result.reviewer_agent_output)
        combined_norm = f"{final_norm} {reviewer_norm}"

        # Every retrieved record's core title tokens must be grounded in the final verified output
        matched_records = 0
        for rec in db_records:
            rec_norm = normalize_text(rec["title"])
            if rec_norm in combined_norm or str(rec["game_id"]) in result.reviewer_agent_output:
                matched_records += 1
        assert matched_records == 6, (
            f"Expected all 6 retrieved SQLite records to be represented in the verified "
            f"response, matched {matched_records}/6.\nFinal output:\n{result.reviewer_agent_output}"
        )

        # Factual accuracy regression assertions against actual MCP records
        violations = validate_answer_against_mcp_records(
            result.final_answer, result.mcp_result
        )
        assert violations == [], (
            f"Live final verified answer failed factual validation: {violations}\n"
            f"Final answer:\n{result.final_answer}"
        )
        assert "2017-07-11" in result.final_answer
        assert "average rating is 3.4" not in result.final_answer.lower()
        assert "average rating of 3.4" not in result.final_answer.lower()
        assert "mojang" in result.final_answer.lower()


# ---------------------------------------------------------------------------
# 8b. Factual accuracy regression tests (release dates, ratings, dev/pub, types)
# ---------------------------------------------------------------------------
class TestFactualAccuracyRegressions:
    def _get_actual_minecraft_mcp_result(self) -> dict[str, Any]:
        client = MCPGameClient(server_script=MCP_SERVER_SCRIPT, db_path=DB_PATH)
        result = client.search_games(PRIMARY_DEMO_QUERY)
        assert result["status"] == "ok"
        assert result["match_count"] == 6
        return result

    def test_analyze_mcp_records_identifies_latest_release_ratings_and_missing_publisher(
        self,
    ) -> None:
        mcp_result = self._get_actual_minecraft_mcp_result()
        facts = analyze_mcp_records(mcp_result)

        # Latest release date must be 2017-07-11 (ID 44531), NOT 2017-07-10 (ID 28039)
        assert facts["earliest_release"]["date"] == "2015-10-13"
        assert facts["latest_release"]["date"] == "2017-07-11"
        assert [r["game_id"] for r in facts["latest_release"]["records"]] == [44531]

        # Base game vs Season vs Episode classification
        assert [r["game_id"] for r in facts["record_types"]["base_game"]] == [15916]
        assert [r["game_id"] for r in facts["record_types"]["season"]] == [28039]
        assert {r["game_id"] for r in facts["record_types"]["episode"]} == {
            742,
            44531,
            43540,
            43728,
        }
        assert classify_record_type("Minecraft: Story Mode") == "base_game"
        assert classify_record_type("Minecraft: Story Mode — Season Two") == "season"
        assert (
            classify_record_type("Minecraft: Story Mode - Season Two - Episode 1")
            == "episode"
        )

        # Individual ratings vs unrated records
        assert facts["ratings"]["rated_count"] == 3
        assert facts["ratings"]["unrated_count"] == 3
        rated_by_id = {r["game_id"]: r["rating"] for r in facts["ratings"]["rated_records"]}
        assert rated_by_id == {15916: 3.4, 742: 3.09, 28039: 3.48}
        assert facts["ratings"]["rated_subset_mean"] == 3.32

        # Separate developer/publisher tracking: Mojang co-developer + null publisher on 44531
        dev_pub = facts["developers_and_publishers"]
        assert dev_pub["distinct_developers"] == ["Mojang", "Telltale Games"]
        assert dev_pub["distinct_publishers"] == ["Telltale Games"]
        assert [r["game_id"] for r in dev_pub["records_missing_publisher"]] == [44531]
        assert dev_pub["has_uniform_developer"] is False
        assert dev_pub["has_uniform_publisher"] is False

    def test_validator_catches_season_two_most_recent_error(self) -> None:
        mcp_result = self._get_actual_minecraft_mcp_result()
        flawed = (
            'The most recent game, "Minecraft: Story Mode — Season Two," was released '
            "on 2017-07-10 with a Metacritic score of 70."
        )
        violations = validate_answer_against_mcp_records(flawed, mcp_result)
        assert any("release-date inaccuracy" in v.lower() for v in violations)
        assert any("2017-07-11" in v for v in violations)

        # Also catch pairing the latest ID (44531) with the wrong date (2017-07-10)
        mismatched = (
            "The strictly latest release date is [ID 44531] Minecraft: Story Mode — "
            "Season Two, released on 2017-07-10."
        )
        mismatched_violations = validate_answer_against_mcp_records(mismatched, mcp_result)
        assert any("release-date inaccuracy" in v.lower() for v in mismatched_violations)

    def test_validator_catches_unscoped_average_rating_3_4_claim(self) -> None:
        mcp_result = self._get_actual_minecraft_mcp_result()
        flawed = (
            "Six records were found. The average rating is 3.4 across the series."
        )
        violations = validate_answer_against_mcp_records(flawed, mcp_result)
        assert any("average rating" in v.lower() for v in violations)

    def test_validator_catches_blanket_developer_publisher_claim(self) -> None:
        mcp_result = self._get_actual_minecraft_mcp_result()
        flawed = (
            "The games are developed and published by Telltale Games across PC and consoles."
        )
        violations = validate_answer_against_mcp_records(flawed, mcp_result)
        assert any("blanket developer/publisher" in v.lower() for v in violations)
        assert any("mojang" in v.lower() for v in violations)
        assert any("44531" in v for v in violations)

        # Also catch false claim that no record has a null/unrecorded publisher
        false_uniform = (
            "The developers and publishers are clearly listed as Telltale Games for all records. "
            "There are no records where the Publisher field is not recorded or null. "
            "Rating Count: 0."
        )
        uniform_violations = validate_answer_against_mcp_records(false_uniform, mcp_result)
        assert any("blanket developer/publisher" in v.lower() for v in uniform_violations)
        assert any("fabricated '0' rating count" in v.lower() for v in uniform_violations)

    def test_independent_mcp_fact_audit_tool_detects_flaws_and_passes_grounded_answer(
        self,
    ) -> None:
        audit_tool = MCPFactAuditTool(db_path=DB_PATH, server_script=MCP_SERVER_SCRIPT)

        flawed_draft = (
            "Six records found. The most recent game is Minecraft: Story Mode — Season Two "
            "(2017-07-10, Metacritic 70). The average rating is 3.4. The games are developed "
            "and published by Telltale Games."
        )
        flawed_report = json.loads(
            audit_tool._run(query=PRIMARY_DEMO_QUERY, draft_answer=flawed_draft)
        )
        assert flawed_report["status"] == "ok"
        assert flawed_report["is_grounded"] is False
        joined_v = " ".join(flawed_report["detected_violations"]).lower()
        assert "release-date inaccuracy" in joined_v
        assert "average rating" in joined_v
        assert "developer/publisher" in joined_v

        grounded_answer = (
            "Six matching records were retrieved from the SQLite database: 1 base game, "
            "1 season record, and 4 individual episode records. Release dates span from "
            "2015-10-13 to 2017-07-11, with the latest release being Minecraft: Story Mode - "
            "Season Two - Episode 1 (ID 44531) on 2017-07-11 (Metacritic: Not recorded), "
            "released one day after Minecraft: Story Mode — Season Two (ID 28039) on "
            "2017-07-10 (Metacritic: 70). Individual user ratings are available for three "
            "records—3.4 (332 ratings), 3.09 (67 ratings), and 3.48 (66 ratings)—while the "
            "remaining three records have insufficient ratings for a displayed user rating "
            "(Not recorded). Developers vary between Telltale Games and Telltale Games, Mojang, "
            "and publisher is Not recorded for ID 44531.\n"
            "- Base Game: [15916] Minecraft: Story Mode (2015-10-13)\n"
            "- Season Record: [28039] Minecraft: Story Mode — Season Two (2017-07-10)\n"
            "- Episode Records: [742] Minecraft: Story Mode - Episode 1: The Order of the Stone "
            "(2015-10-13), [43540] Minecraft: Story Mode - Episode 4: A Block and a Hard Place "
            "(2015-12-22), [43728] Minecraft: Story Mode - Episode 6: A Portal to Mystery "
            "(2016-06-06), [44531] Minecraft: Story Mode - Season Two - Episode 1 (2017-07-11)."
        )
        grounded_report = json.loads(
            audit_tool._run(query=PRIMARY_DEMO_QUERY, draft_answer=grounded_answer)
        )
        assert grounded_report["status"] == "ok"
        assert grounded_report["is_grounded"] is True
        assert grounded_report["detected_violations"] == []


# ---------------------------------------------------------------------------
# 9. Missing-database and MCP failure handling
# ---------------------------------------------------------------------------
class TestFailureHandling:
    def test_missing_database_handled_cleanly_in_database_layer(self, tmp_path: Path) -> None:
        missing_db = tmp_path / "does_not_exist.db"
        db = GameDatabase(db_path=missing_db)
        assert not db.exists()

        with pytest.raises(GameDatabaseError):
            db.connect()

        res = db.search_games("Minecraft Story Mode")
        assert res["status"] == "error"
        assert "not found" in res["error"].lower()
        assert res["match_count"] == 0
        assert res["records"] == []

    def test_corrupt_database_handled_cleanly(self, tmp_path: Path) -> None:
        bad_db = tmp_path / "corrupt.db"
        bad_db.write_bytes(b"not a valid sqlite file at all")
        db = GameDatabase(db_path=bad_db)
        res = db.search_games("Minecraft Story Mode")
        assert res["status"] == "error"
        assert res["match_count"] == 0

    def test_missing_database_handled_through_mcp_server(self, tmp_path: Path) -> None:
        missing_db = tmp_path / "missing_via_mcp.db"
        client = MCPGameClient(server_script=MCP_SERVER_SCRIPT, db_path=missing_db)
        res = client.search_games("Minecraft Story Mode")
        assert res["status"] == "error"
        assert "not found" in res["error"].lower()
        assert res["match_count"] == 0
        assert res["records"] == []

    def test_missing_mcp_server_script_handled_cleanly(self, tmp_path: Path) -> None:
        missing_server = tmp_path / "nonexistent_mcp_server.py"
        client = MCPGameClient(server_script=missing_server, db_path=DB_PATH)
        conn_status = client.check_connection()
        assert conn_status["status"] == "error"
        assert "not found" in conn_status["error"].lower()

        res = client.search_games("Minecraft Story Mode")
        assert res["status"] == "error"
        assert res["match_count"] == 0
        assert res["records"] == []

    def test_ollama_unreachable_and_missing_model_instructions(self) -> None:
        with patch("crew_workflow.requests.get") as mock_get:
            mock_get.side_effect = ConnectionError("Connection refused")
            # Simulate requests.RequestException
            import requests as _req

            mock_get.side_effect = _req.ConnectionError("Connection refused")
            status = check_ollama_status(base_url="http://localhost:11434")
            assert status["status"] == "error"
            assert status["ollama_running"] is False
            assert "ollama serve" in status["instructions"]
            assert f"ollama pull {OLLAMA_MODEL_NAME}" in status["instructions"]

        with patch("crew_workflow.requests.get") as mock_get:
            mock_get.return_value.raise_for_status.return_value = None
            mock_get.return_value.json.return_value = {
                "models": [{"name": "other-model:latest"}]
            }
            status = check_ollama_status(
                base_url="http://localhost:11434", model_name=OLLAMA_MODEL_NAME
            )
            assert status["status"] == "error"
            assert status["ollama_running"] is True
            assert status["model_installed"] is False
            assert f"ollama pull {OLLAMA_MODEL_NAME}" in status["instructions"]

    def test_extract_final_verified_answer_helper(self) -> None:
        sample = (
            "### Verification Audit\n- Count matches 6.\n\n"
            "### Final Verified Answer\nHere are the 6 verified games."
        )
        assert extract_final_verified_answer(sample) == "Here are the 6 verified games."
