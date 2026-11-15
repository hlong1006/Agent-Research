import asyncio
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from storage.blobs import FileBlobStore
from storage.checkpoints import SQLiteGraphSaver
from storage.sqlite import SQLiteStore


class Counter(TypedDict):
    count: int


def make_graph(saver):
    graph = StateGraph(Counter)
    graph.add_node("increment",lambda state:{"count":state["count"]+1})
    graph.add_node("approval",lambda state:{"count":state["count"]+interrupt("continue?")})
    graph.add_edge(START,"increment")
    graph.add_edge("increment","approval")
    graph.add_edge("approval",END)
    return graph.compile(checkpointer=saver)


def test_real_langgraph_interrupt_restore_and_resume_from_sqlite(tmp_path):
    store = SQLiteStore(tmp_path/"checkpoints.sqlite",FileBlobStore(tmp_path/"blobs"))
    graph = make_graph(SQLiteGraphSaver(store))
    config = {"configurable":{"thread_id":"offline-thread"}}
    first = graph.invoke({"count":1},config)
    assert first["count"] == 2 and "__interrupt__" in first
    reopened = SQLiteStore(store.path,store.blobs)
    saver = SQLiteGraphSaver(reopened)
    assert saver.get_tuple(config).pending_writes
    resumed = make_graph(saver).invoke(Command(resume=5),config)
    assert resumed["count"] == 7  # increment must not execute a second time
    history = list(saver.list(config,limit=2))
    assert len(history) == 2 and history[0].parent_config is not None
    assert list(saver.list(config,filter={"source":"missing"})) == []


def test_real_langgraph_async_resume_and_namespace_isolation(tmp_path):
    async def scenario():
        store = SQLiteStore(tmp_path/"async.sqlite",FileBlobStore(tmp_path/"blobs"))
        saver = SQLiteGraphSaver(store)
        config = {"configurable":{"thread_id":"async"}}
        graph = make_graph(saver)
        await graph.ainvoke({"count":0},config)
        final = await make_graph(SQLiteGraphSaver(store)).ainvoke(Command(resume=3),config)
        assert final["count"] == 4
        assert await saver.aget_tuple({"configurable":{"thread_id":"other"}}) is None
        assert [item async for item in saver.alist(config,limit=1)]
        await saver.adelete_thread("async")
        assert await saver.aget_tuple(config) is None
    asyncio.run(scenario())
