import asyncio
import json
import unittest
from dataclasses import replace

import httpx

from aether import Agent, Call, Limits, Tool
from aether.adapters.openai import OpenAIModel, Settings

CONFIG = Settings("test-credential", "https://model.invalid/v1", "test-model", stream=True)
USAGE = {"prompt_tokens": 12, "completion_tokens": 4}


def chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def tool_part(index, arguments, name=None):
    function = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    return {"index": index, "function": function}


class Stream(httpx.AsyncByteStream):
    def __init__(self, frames, *, finished=True):
        self.frames = frames
        self.finished = finished

    async def __aiter__(self):
        yield b": heartbeat\r\n\r\n"
        for frame in self.frames:
            data = f"data: {json.dumps(frame, ensure_ascii=False)}\r\n\r\n".encode()
            for index in range(0, len(data), 3):
                yield data[index:index + 3]
        if self.finished:
            yield b"data: [DONE]\r\n\r\n"


def response(frames, *, finished=True, stream=None):
    return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"},
                          stream=stream or Stream(frames, finished=finished))


class ChatStreamTests(unittest.IsolatedAsyncioTestCase):
    def make_model(self, handler, *, settings=CONFIG):
        model = OpenAIModel(settings, transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(model.aclose)
        return model

    async def test_fragments_form_one_decision_and_preserve_tool_order(self):
        def handle(request):
            sent = json.loads(request.content)
            self.assertIs(sent["stream"], True)
            self.assertEqual(sent["stream_options"], {"include_usage": True})
            return response([
                chunk({"reasoning_content": "private thinking", "content": "处理中"}),
                chunk({"tool_calls": [tool_part(1, '{"wait_for":[0]}', "await_input"),
                                       tool_part(0, '{"city":"北', "lookup")]}),
                chunk({"tool_calls": [tool_part(2, "{}", "archive"), tool_part(0, '京"}')]}),
                chunk({}, "tool_calls"),
                {"choices": [], "usage": USAGE},
            ])

        result = await self.make_model(handle).decide({"inputs": [], "pending": []}, [])
        self.assertEqual(result.content, "处理中")
        self.assertEqual(result.calls, (Call("lookup", {"city": "北京"}), Call("archive")))
        self.assertEqual(result.wait_for, (0,))
        self.assertEqual(result.usage, USAGE)

    async def test_stream_usage_option_and_json_fallback(self):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return response([chunk({"content": "summary"}), chunk({}, "stop")])
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                        "message": {"content": "plain response"}}]})

        settings = replace(CONFIG, stream_usage=False, max_tokens_field="max_completion_tokens")
        model = self.make_model(handle, settings=settings)
        summary = await model.summarize("", "earlier messages", 100)
        self.assertEqual(summary.content, "summary")
        self.assertEqual(summary.usage, {})
        result = await model.decide({"inputs": [], "pending": []}, [])
        self.assertEqual(result.content, "plain response")
        for request in requests:
            self.assertIs(request["stream"], True)
            self.assertNotIn("stream_options", request)
            self.assertNotIn("max_tokens", request)
        self.assertEqual([r["max_completion_tokens"] for r in requests], [8192, 1536])

    async def test_tool_arguments_as_an_object_in_stream_and_json(self):
        part = tool_part(0, {"city": "北京"}, "lookup")
        for stream in (True, False):
            def handle(_, stream=stream):
                if stream:
                    return response([chunk({"tool_calls": [part]}), chunk({}, "tool_calls")])
                return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls",
                    "message": {"tool_calls": [part]}}]})

            model = self.make_model(handle, settings=replace(CONFIG, stream=stream, stream_usage=False))
            result = await model.decide({"inputs": [], "pending": []}, [])
            self.assertEqual(result.calls, (Call("lookup", {"city": "北京"}),))

    async def test_incomplete_streams_discard_output_and_tool_calls(self):
        first = chunk({"content": "partial", "tool_calls": [tool_part(0, "{}", "lookup")]})
        cases = {
            "eof": ([first, chunk({}, "tool_calls"), {"choices": [], "usage": USAGE}], False),
            "length": ([first, chunk({}, "length"), {"choices": [], "usage": USAGE}], True),
            "error": ([first, {"error": {"message": "test-private-message"}}], True),
            "missing finish": ([first], True),
            "missing tool": ([chunk({"content": "partial"}), chunk({}, "tool_calls")], True),
        }
        for case, (frames, finished) in cases.items():
            with self.subTest(case=case):
                executed = []
                def handle(_, frames=frames, finished=finished):
                    return response(frames, finished=finished)

                model = self.make_model(handle)
                tool = Tool("lookup", "Test tool", {}, lambda calls=executed: calls.append(True))
                async with Agent(model, [tool], limits=Limits(model_retries=0)) as agent:
                    receipt = await agent.submit("Start")
                    result = await agent.wait(receipt.run_id, timeout=1)
                    self.assertEqual(result["state"], "failed")
                    self.assertIsNone(result["output"])
                    self.assertEqual(executed, [])
                    self.assertNotIn("test-private-message", result["error"])
                    self.assertEqual(result["usage"]["prompt_tokens"],
                                     12 if case in {"eof", "length"} else 0)

    async def test_new_input_invalidates_a_stream_already_returning_tool_arguments(self):
        entered, release = asyncio.Event(), asyncio.Event()
        executed = []
        attempts = 0

        class BlockedStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                first = chunk({"content": "old text", "tool_calls": [tool_part(0, "{}", "lookup")]})
                yield f"data: {json.dumps(first)}\n\n".encode()
                entered.set()
                await release.wait()
                async for frame in Stream([chunk({}, "tool_calls"), {"choices": [], "usage": USAGE}]):
                    yield frame

        def handle(request):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return response([], stream=BlockedStream())
            return response([chunk({"content": "new answer"}), chunk({}, "stop"),
                             {"choices": [], "usage": USAGE}])

        tool = Tool("lookup", "Test tool", {}, lambda: executed.append(True))
        async with Agent(self.make_model(handle), [tool]) as agent:
            receipt = await agent.submit("old input")
            await asyncio.wait_for(entered.wait(), 1)
            self.assertIsNone(agent.query(receipt.run_id)["output"])
            await agent.submit("new input", run_id=receipt.run_id)
            release.set()
            result = await agent.wait(receipt.run_id, timeout=1)
            events = agent.query(receipt.run_id, after=0)["events"]
        self.assertEqual([e.data["content"] for e in events if e.type == "output"], ["new answer"])
        self.assertEqual(result["discarded_decisions"], 1)
        self.assertEqual(result["usage"]["prompt_tokens"], 24)
        self.assertEqual(executed, [])

    async def test_cancellation_closes_body_while_the_model_is_streaming(self):
        started, closed = asyncio.Event(), asyncio.Event()

        class PendingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b": waiting\n\n"
                started.set()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        model = self.make_model(lambda _: response([], stream=PendingStream()))
        async with Agent(model) as agent:
            receipt = await agent.submit("start")
            await asyncio.wait_for(started.wait(), 1)
            await agent.cancel(receipt.run_id)
            await asyncio.wait_for(closed.wait(), 1)
            result = await agent.wait(receipt.run_id, timeout=1)
        self.assertEqual(result["state"], "cancelled")
        self.assertIsNone(result["output"])
