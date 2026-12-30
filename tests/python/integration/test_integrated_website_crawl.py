"""Exercise the COMPASS crawler against a local ordinance website"""

from pathlib import Path
from shutil import copyfile

import pytest
from aiohttp import test_utils, web
from rebrowser_playwright.async_api import Page, async_playwright

from compass.extraction.solar.ordinance import SolarHeuristic
from compass.scripts.download import (
    download_jurisdiction_ordinances_from_website_compass_crawl,
)
from compass.services.provider import RunningAsyncServices
from compass.services.threaded import TempFileCache
from compass.utilities import url


@pytest.fixture
def ordinance_files(tmp_path, test_data_files_dir):
    """Build a two-page site with duplicate links and a non-solar PDF"""
    (tmp_path / "index.html").write_text(
        "<h1>Solar farm setbacks</h1>"
        '<a href="code.html">Zoning code</a>'
        '<a href="wind.pdf">Wind ordinance</a>',
        encoding="utf-8",
    )
    (tmp_path / "code.html").write_text(
        "<h1>Solar panel setback requirements</h1>"
        "<a>Solar ordinance</a>"
        "<a>Solar ordinance copy</a>"
        "<script>for (const link of document.querySelectorAll('a')) "
        "link.href = 'solar.pdf';</script>",
        encoding="utf-8",
    )
    copyfile(
        test_data_files_dir / "Caneadea New York.pdf", tmp_path / "solar.pdf"
    )
    copyfile(
        test_data_files_dir / "indiana_general_ord.pdf", tmp_path / "wind.pdf"
    )
    return tmp_path


@pytest.fixture
async def ordinance_site(ordinance_files):
    """Serve the fixtures on a temporary loopback port"""
    app = web.Application()
    app.router.add_static("/", ordinance_files)
    async with test_utils.TestServer(app) as server:
        yield str(server.make_url("/"))


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["solar.pdf", "wind.pdf"])
async def test_crawl_pdf_seed(ordinance_site, filename):
    """Only return a direct PDF seed if it passes the solar heuristic"""
    seed = ordinance_site + filename
    docs = await _crawl(seed, check_seed=True)

    expected = [seed] if filename == "solar.pdf" else []
    assert [doc.attrs["source"] for doc in docs] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "legal_library", [False, True], ids=["seed", "library"]
)
async def test_crawl_ordinance_site(ordinance_site, legal_library, mocker):
    """Collect a seed, library HTML and a linked PDF only once each"""
    async with async_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).is_file():
            pytest.skip("Install Chromium with playwright install chromium")

    mocker.patch.object(Page, "wait_for_timeout", return_value=None)
    if legal_library:
        mocker.patch.object(url, "_KNOWN_LEGAL_DB_DOMAINS", {"127.0.0.1"})

    seed = ordinance_site + "index.html"
    docs = await _crawl(seed, check_seed=not legal_library)

    expected = [(ordinance_site + "solar.pdf", 2, 2)]
    if legal_library:
        expected.append((ordinance_site + "code.html", 1, 1))
    expected.append((seed, 0, 0))
    assert [
        (
            doc.attrs["source"],
            doc.attrs["web_crawl_depth"],
            doc.attrs["website_link_relevance_score"],
        )
        for doc in docs
    ] == expected
    assert "caneadea" in docs[0].text.lower()
    assert "solar farm setbacks" in docs[-1].text.lower()


async def _crawl(seed, *, check_seed):
    """Crawl loopback fixtures without requiring Linux user namespaces"""
    async with RunningAsyncServices([TempFileCache()]):
        return (
            await download_jurisdiction_ordinances_from_website_compass_crawl(
                seed,
                heuristic=SolarHeuristic(),
                keyword_points={"zoning": 1, "ordinance": 2},
                file_loader_kwargs={
                    "pw_launch_kwargs": {"chromium_sandbox": False}
                },
                check_seed=check_seed,
                timeout_seconds=60,
            )
        )


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
