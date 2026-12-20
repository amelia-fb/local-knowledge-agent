from lka.agent import NOT_FOUND, Agent
from lka.citations import Citation, parse_citations
from lka.llm import FakeLLM, LLMReply, ToolCall
from lka.search import HybridSearcher
from lka.tools import NoteTools

RENT = "home/lease-summary.pdf"


def make_agent(store, embedder, script, confirm=None, min_cosine=0.0):
    tools = NoteTools(store, HybridSearcher(store, embedder), embedder, confirm=confirm)
    return Agent(FakeLLM(script), tools, min_cosine=min_cosine), tools


def test_parse_citations_variants():
    text = "Rent is 530 [home/lease-summary.pdf:p1:4]; see [a/b.md:3-5, c.txt:L7] and [not a ref]."
    assert parse_citations(text) == [
        Citation(RENT, 4, 4, 1), Citation("a/b.md", 3, 5), Citation("c.txt", 7, 7)]


def test_answer_with_valid_citation(store, embedder):
    agent, _ = make_agent(store, embedder, [LLMReply(f"Weekly rent is 530 AUD [{RENT}:p1:4].")])
    ans = agent.ask("What is the weekly rent and bond for the apartment lease?")
    assert not ans.abstained
    assert [str(c) for c in ans.citations] == [f"{RENT}:p1:4"]
    assert ans.tool_calls[0][0] == "search_notes"


def test_first_search_results_are_shown_to_the_model(store, embedder):
    agent, _ = make_agent(store, embedder, [LLMReply(f"530 AUD [{RENT}:p1:4].")])
    agent.ask("weekly rent lease bond")
    tool_msgs = [m for m in agent.llm.calls[0] if m["role"] == "tool"]
    assert f"[{RENT}:p1:4] Weekly rent: 530 AUD" in tool_msgs[0]["content"]


def test_made_up_citation_triggers_retry_then_abstains(store, embedder):
    script = [LLMReply("Rent is 900 [home/made-up.md:1]."), LLMReply("Rent is 900.")]
    agent, _ = make_agent(store, embedder, script)
    ans = agent.ask("weekly rent lease bond")
    assert ans.abstained and ans.text == NOT_FOUND
    assert "no valid reference" in agent.llm.calls[1][-1]["content"]


def test_retry_can_recover(store, embedder):
    script = [LLMReply("Rent is 530 AUD."), LLMReply(f"Rent is 530 AUD [{RENT}:p1:4].")]
    agent, _ = make_agent(store, embedder, script)
    assert not agent.ask("weekly rent lease bond").abstained


def test_weak_retrieval_abstains_without_calling_the_model(store, embedder):
    agent, _ = make_agent(store, embedder, [], min_cosine=0.99)
    ans = agent.ask("What is the capital of France?")
    assert ans.abstained and "weak retrieval" in ans.reason
    assert agent.llm.calls == []


def test_model_abstention_phrases(store, embedder):
    for phrase in [NOT_FOUND, "Your notes don't mention a dentist.", "I couldn't find that in your notes.",
                   "The flight cost is not explicitly stated, but the budget was 180,000 yen."]:
        agent, _ = make_agent(store, embedder, [LLMReply(phrase)])
        assert agent.ask("dentist").abstained


def test_tool_loop_read_note(store, embedder):
    script = [
        LLMReply(tool_calls=[ToolCall("read_note", {"path": "home/recipes.md", "start_line": 10, "end_line": 13})]),
        LLMReply("Bake at 175 C for 55 to 60 minutes [home/recipes.md:13]."),
    ]
    agent, _ = make_agent(store, embedder, script)
    ans = agent.ask("banana bread oven temperature")
    assert [n for n, _ in ans.tool_calls] == ["search_notes", "read_note"]
    assert str(ans.citations[0]) == "home/recipes.md:13"


def test_read_note_refuses_paths_outside_notes(store, embedder):
    _, tools = make_agent(store, embedder, [])
    assert tools.read_note("../../etc/passwd").startswith("No note")


def test_save_note_asks_for_confirmation(store, embedder, notes):
    asked = []
    script = lambda: [
        LLMReply(tool_calls=[ToolCall("save_note", {"title": "Dentist", "content": "Checkup on 3 March."})]),
        LLMReply("Saved your note."),
    ]
    agent, tools = make_agent(store, embedder, script(), confirm=lambda p, c: asked.append(p) or False)
    agent.ask("Please save a note: dentist checkup on 3 March")
    assert asked == [asked[0]] and asked[0].startswith("inbox/")
    assert not (notes / "inbox").exists()

    agent, tools = make_agent(store, embedder, script(), confirm=lambda p, c: True)
    ans = agent.ask("Please save a note: dentist checkup on 3 March")
    saved = list((notes / "inbox").glob("*-dentist.md"))
    assert len(saved) == 1 and "Checkup on 3 March." in saved[0].read_text()
    assert not ans.abstained
    # the new note is searchable straight away
    assert any("inbox/" in h.chunk.path for h in tools.searcher.search("dentist checkup", k=3))


def test_list_recent(store, embedder):
    _, tools = make_agent(store, embedder, [])
    assert len(tools.list_recent(3).splitlines()) == 3
