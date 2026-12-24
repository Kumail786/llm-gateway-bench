import asyncio

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from gateway.config import ProviderConfig
from gateway.formats import Delta, DeltaBatch, Finish, OpenAIEncoder, Usage, parse_openai_request
from gateway.providers import HttpProvider


async def test_sse_events_split_across_reads_are_reassembled():
    enc = OpenAIEncoder("m", True)
    words = [f" w{i}" for i in range(30)]
    blob = enc.start() + b"".join(enc.delta(w) for w in words) + enc.finish(Finish("stop", Usage(3, 30)))

    async def handler(request):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        for i in range(0, len(blob), 7):  # awkward split sizes
            await resp.write(blob[i:i + 7])
            if i % 70 == 0:
                await asyncio.sleep(0.001)
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    srv = TestServer(app, port=0)
    await srv.start_server()
    async with aiohttp.ClientSession() as session:
        p = HttpProvider("x", ProviderConfig(base_url=f"http://127.0.0.1:{srv.port}"), session)
        req = parse_openai_request({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        st = await p.open_stream(req, "m", {})
        texts = [e.text for e in st.first if isinstance(e, Delta)]
        fin = None
        async for ev in st.rest:
            if isinstance(ev, Delta):
                texts.append(ev.text)
            elif isinstance(ev, DeltaBatch):
                texts.extend(ev.texts)
            else:
                fin = ev
        await st.aclose()
    await srv.close()
    assert texts == words
    assert fin is not None and fin.usage.output_tokens == 30
