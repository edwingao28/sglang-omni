# SPDX-License-Identifier: Apache-2.0
"""The streaming cascade demo's page modules."""

import importlib.util
import re
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

CASCADE = Path(__file__).resolve().parents[3] / "playground" / "cascade"


@pytest.mark.asyncio
async def test_cascade_page_serves_every_module_its_app_imports() -> None:
    spec = importlib.util.spec_from_file_location(
        "cascade_playground", CASCADE / "app.py"
    )
    playground = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(playground)
    app_source = (CASCADE / "frontend" / "orb" / "app.js").read_text()
    module_names = re.findall(
        r'^import .+ from "\./([a-z_]+\.js)";$', app_source, re.MULTILINE
    )
    assert "camera.js" in module_names
    async with TestClient(
        TestServer(playground.create_app("http://127.0.0.1:1"))
    ) as client:
        statuses = {
            name: (await client.get(f"/static/orb/{name}")).status
            for name in module_names
        }
    assert statuses == dict.fromkeys(module_names, 200)


@pytest.mark.asyncio
async def test_public_lookup_requires_opt_in_and_same_origin() -> None:
    spec = importlib.util.spec_from_file_location(
        "cascade_playground", CASCADE / "app.py"
    )
    playground = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(playground)
    async with TestClient(
        TestServer(playground.create_app("http://127.0.0.1:1"))
    ) as client:
        assert (await client.post("/lookup", json={"text": "(12+8)*3"})).status == 404

    async with TestClient(
        TestServer(playground.create_app("http://127.0.0.1:1", public_tools=True))
    ) as client:
        url = str(client.make_url("/")).rstrip("/")
        assert (await client.post("/lookup", json={"text": "(12+8)*3"})).status == 403
        assert (
            await client.post(
                "/lookup",
                json={"text": "(12+8)*3"},
                headers={"Origin": "https://other.example"},
            )
        ).status == 403
        response = await client.post(
            "/lookup", json={"text": "(12+8)*3"}, headers={"Origin": url}
        )
        assert response.status == 200
        assert "60" in (await response.json())["say"]
        assert response.headers["Cache-Control"] == "no-store"
        assert (
            await client.post(
                "/lookup", json={"text": "x" * 201}, headers={"Origin": url}
            )
        ).status == 400
