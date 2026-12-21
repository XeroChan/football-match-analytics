r"""Fetch raw match data (`matchCentreData`) from WhoScored Match Centre URLs.

Key Improvements over the legacy scraper:
1. Primary JS Extraction: Queries `window.require.config.params['args'].matchCentreData`
   directly via Selenium's `execute_script` with explicit polling, avoiding fragile regexes.
2. Safe Balanced-Brace JSON Fallback: Replaces the broken non-greedy regex
   (`r"matchCentreData:\\s*(\\{.*?\\}),\\s*\\n"`) which truncated early on nested JSON objects.
3. Context Manager Support: Ensures the browser process is always closed cleanly.
4. Batch & Offline Support: Can scrape multiple match URLs in a single browser session.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, ClassVar, Self

from selenium import webdriver
from selenium.common.exceptions import JavascriptException, WebDriverException
from selenium.webdriver.chrome.options import Options

logger = logging.getLogger(__name__)


class WhoScoredScraperError(Exception):
    """Custom exception raised when match data cannot be extracted from WhoScored."""


class WhoScoredScraper:
    """Selenium scraper for embedded Opta/WhoScored `matchCentreData` JSON.

    Example usage:
        >>> with WhoScoredScraper(headless=False) as scraper:
        ...     raw_data = scraper.scrape_match(1729376)
    """

    DEFAULT_CDP_URL: ClassVar[str] = "http://127.0.0.1:9222"

    DEFAULT_USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )

    _EXTRACT_PAGE_ARGS_FN: ClassVar[str] = """
    (savedKeys) => {
        try {
            var keys = savedKeys || [];
            var args = window.require && window.require.config && window.require.config.params &&
                window.require.config.params['args'];
            if (args && args.matchCentreData) {
                var pageArgs = Object.keys(args).map(function (key) {
                    var v = args[key];
                    var type = v === null ? 'null' : (Array.isArray(v) ? 'array' : typeof v);
                    var size = null, preview = null;
                    try {
                        if (type === 'array') size = v.length;
                        else if (type === 'object') size = Object.keys(v).length;
                        else if (type === 'string') size = v.length;
                        var s = type === 'function' ? String(v) : JSON.stringify(v);
                        preview = s === undefined
                            ? null
                            : (s.length > 300 ? s.slice(0, 300) + '...' : s);
                    } catch (e) { preview = '<unserializable: ' + e + '>'; }
                    return {key: key, type: type, size: size, preview: preview};
                });
                var savedArgs = {};
                for (var i = 0; i < keys.length; i++) {
                    var k = keys[i];
                    savedArgs[k] = args[k] !== undefined ? args[k] : null;
                }
                return {
                    savedArgs: savedArgs,
                    pageArgs: pageArgs
                };
            }
        } catch (e) {}
        return null;
    }
    """

    # Keys of `require.config.params['args']` that are persisted into the raw JSON,
    # paired with their target key on the saved dictionary (`None` means root `matchCentreData`).
    SAVED_PAGE_ARG_MAP: ClassVar[dict[str, str | None]] = {
        "matchCentreData": None,
        "matchCentreEventTypeJson": "_matchCentreEventTypeJson",
        "formationIdNameMappings": "_formationIdNameMappings",
    }

    def __init__(
        self,
        headless: bool = False,
        timeout_seconds: int = 25,
        poll_interval: float = 1.0,
        user_agent: str | None = None,
        cdp_url: str | None = None,
    ) -> None:
        """Initialize scraper configuration.

        Args:
            headless: Whether to run Chrome in headless mode. False is recommended
                because Cloudflare frequently blocks headless browsers on WhoScored.
            timeout_seconds: Maximum time to wait for `matchCentreData` to load on the page.
            poll_interval: Seconds between checks when waiting for JS data to populate.
            user_agent: Custom User-Agent header string (Selenium mode only).
            cdp_url: Optional Chrome DevTools Protocol URL (e.g. ``http://127.0.0.1:9222``)
                to attach via Playwright to an already-running Chromium browser.
        """
        self.headless = headless
        self.timeout_seconds = timeout_seconds
        self.poll_interval = poll_interval
        self.user_agent = user_agent or self.DEFAULT_USER_AGENT
        self.cdp_url = cdp_url
        self._driver: webdriver.Chrome | None = None
        self._playwright: Any = None
        self._cdp_browser: Any = None
        self._cdp_page: Any = None
        self._cdp_error_types: tuple[type[BaseException], ...] = ()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _build_chrome_options(self) -> Options:
        """Configures Chrome options to minimize automation detection."""
        options = Options()
        if self.headless:
            options.add_argument("--headless=new")

        options.add_argument("--disable-blink-features=AutomationControlled")
        options.add_argument(f"user-agent={self.user_agent}")
        options.add_argument("--disable-infobars")
        options.add_argument("--start-maximized")
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option("useAutomationExtension", False)
        return options

    @staticmethod
    def _select_cdp_page(browser: Any) -> Any:
        """Selects an existing WhoScored tab, any open tab, or creates a new tab."""
        contexts = list(getattr(browser, "contexts", ()))
        if not contexts:
            raise WhoScoredScraperError("No browser context available on CDP connection.")

        first_page: Any = None
        for context in contexts:
            for page in getattr(context, "pages", ()):
                if first_page is None:
                    first_page = page
                if "whoscored.com" in str(getattr(page, "url", "")).lower():
                    return page

        if first_page is not None:
            return first_page
        return contexts[0].new_page()

    def start(self) -> None:
        """Starts Selenium Chrome WebDriver or attaches over CDP via Playwright."""
        if self.cdp_url:
            if self._cdp_page is not None:
                return
            try:
                from playwright.sync_api import Error as PlaywrightError
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise WhoScoredScraperError(
                    "Playwright is required for --cdp-url mode. "
                    "Install it with: pip install playwright",
                ) from exc

            self._cdp_error_types = (PlaywrightError,)
            logger.info("Connecting over CDP to browser at %s...", self.cdp_url)
            self._playwright = sync_playwright().start()
            try:
                self._cdp_browser = self._playwright.chromium.connect_over_cdp(self.cdp_url)
                self._cdp_page = self._select_cdp_page(self._cdp_browser)
            except (PlaywrightError, WhoScoredScraperError) as exc:
                self.close()
                if isinstance(exc, WhoScoredScraperError):
                    raise
                raise WhoScoredScraperError(
                    f"Could not connect to Chromium CDP at '{self.cdp_url}'. "
                    "Start Brave, Chrome, or Edge first with "
                    "--remote-debugging-port=9222 --user-data-dir=<profile-dir>.",
                ) from exc
            return

        if self._driver is None:
            logger.info("Starting Chrome WebDriver (headless=%s)...", self.headless)
            options = self._build_chrome_options()
            self._driver = webdriver.Chrome(options=options)
            # Mask navigator.webdriver property to reduce bot-detection friction
            try:
                self._driver.execute_cdp_cmd(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {
                        "source": (
                            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
                        ),
                    },
                )
            except WebDriverException as exc:
                logger.debug("Could not mask navigator.webdriver via CDP: %s", exc)

    def close(self) -> None:
        """Closes Selenium WebDriver or disconnects the Playwright CDP session."""
        if self._driver is not None:
            logger.debug("Closing Chrome WebDriver...")
            try:
                self._driver.quit()
            except WebDriverException as exc:
                logger.warning("Error while closing WebDriver: %s", exc)
            finally:
                self._driver = None

        if self._cdp_browser is not None or self._playwright is not None:
            logger.debug("Disconnecting Playwright CDP session...")
            try:
                if self._cdp_browser is not None:
                    try:
                        self._cdp_browser.close()
                    except self._cdp_error_types as exc:
                        logger.warning("Error while disconnecting CDP browser: %s", exc)
                if self._playwright is not None:
                    try:
                        self._playwright.stop()
                    except self._cdp_error_types as exc:
                        logger.warning("Error while stopping Playwright: %s", exc)
            finally:
                self._cdp_page = None
                self._cdp_browser = None
                self._playwright = None

    def _ensure_started(self) -> None:
        """Raises if neither Selenium WebDriver nor a CDP page is active."""
        if self._cdp_page is None and self._driver is None:
            raise WhoScoredScraperError("Scraper is not started. Call start() or use `with`.")

    def _navigate(self, match_url: str) -> None:
        """Navigates the active CDP page or Selenium driver to `match_url`."""
        self._ensure_started()
        if self._cdp_page is not None:
            nav_timeout_ms = max(self.timeout_seconds, 30) * 1000
            try:
                self._cdp_page.goto(
                    match_url,
                    wait_until="domcontentloaded",
                    timeout=nav_timeout_ms,
                )
            except self._cdp_error_types as exc:
                raise WhoScoredScraperError(
                    f"Browser navigation failed for {match_url}: {exc}",
                ) from exc
            return

        assert self._driver is not None
        try:
            self._driver.get(match_url)
        except WebDriverException as exc:
            raise WhoScoredScraperError(
                f"Browser navigation failed for {match_url}: {exc}",
            ) from exc

    def _eval_page_args(self, saved_keys: list[str]) -> Any:
        """Runs `_EXTRACT_PAGE_ARGS_FN` in the active CDP page or Selenium driver."""
        if self._cdp_page is not None:
            return self._cdp_page.evaluate(self._EXTRACT_PAGE_ARGS_FN, saved_keys)
        assert self._driver is not None
        return self._driver.execute_script(
            f"return ({self._EXTRACT_PAGE_ARGS_FN})(arguments[0]);",
            saved_keys,
        )

    def _get_page_source(self, match_url: str) -> str:
        """Returns HTML source from the active CDP page or Selenium driver."""
        self._ensure_started()
        if self._cdp_page is not None:
            try:
                return str(self._cdp_page.content())
            except self._cdp_error_types as exc:
                raise WhoScoredScraperError(
                    f"Failed to read page source from {match_url}: {exc}",
                ) from exc

        assert self._driver is not None
        try:
            return self._driver.page_source
        except WebDriverException as exc:
            raise WhoScoredScraperError(
                f"Failed to read page source from {match_url}: {exc}",
            ) from exc

    @staticmethod
    def build_match_url(match_id: int) -> str:
        """Builds the canonical WhoScored Match Centre Live URL for a given `match_id`."""
        return f"https://www.whoscored.com/matches/{int(match_id)}/live/"

    @staticmethod
    def extract_json_object_from_html(
        html_source: str,
        key: str = "matchCentreData",
    ) -> dict[str, Any] | None:
        """Extracts a nested JSON object for `key` from raw HTML/JS source.

        Counts balanced curly braces `{}` while respecting string literals and escapes.
        """
        pattern = re.compile(rf"{re.escape(key)}\s*:\s*\{{")
        match = pattern.search(html_source)
        if not match:
            return None

        start_idx = match.end() - 1  # Index of the opening '{'
        depth = 0
        in_string = False
        escape_next = False

        for idx in range(start_idx, len(html_source)):
            char = html_source[idx]

            if escape_next:
                escape_next = False
                continue

            if char == "\\":
                if in_string:
                    escape_next = True
                continue

            if char == '"':
                in_string = not in_string
                continue

            if not in_string:
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        json_str = html_source[start_idx : idx + 1]
                        try:
                            return json.loads(json_str)
                        except json.JSONDecodeError as exc:
                            logger.warning(
                                "Balanced brace extraction found block for '%s' "
                                "but JSON parsing failed: %s",
                                key,
                                exc,
                            )
                            return None

        return None

    @classmethod
    def _attach_source_metadata(
        cls,
        match_data: dict[str, Any],
        match_id: int | None = None,
    ) -> dict[str, Any]:
        """Attaches `matchId` and canonical `_sourceUrl` to `match_data`."""
        if match_id is not None:
            if "matchId" not in match_data:
                match_data["matchId"] = int(match_id)
            match_data["_sourceUrl"] = cls.build_match_url(match_id)
        return match_data

    @classmethod
    def extract_all_from_html(
        cls,
        html_source: str,
        match_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Extracts `matchCentreData` and lookup dicts from raw HTML source.

        Uses balanced-brace parsing for all keys in `SAVED_PAGE_ARG_MAP`.
        """
        match_data = cls.extract_json_object_from_html(html_source, key="matchCentreData")
        if not match_data:
            return None

        for page_key, data_key in cls.SAVED_PAGE_ARG_MAP.items():
            if data_key is None:
                continue
            extra = cls.extract_json_object_from_html(html_source, key=page_key)
            if extra:
                match_data[data_key] = extra
            else:
                logger.warning("HTML fallback: '%s' not found in page source.", page_key)
        return cls._attach_source_metadata(match_data, match_id)

    @classmethod
    def find_unsaved_page_args(cls, page_args: Any) -> list[dict[str, Any]]:
        """Returns entries from `page_args` whose `key` is not in `SAVED_PAGE_ARG_MAP`."""
        if not isinstance(page_args, list):
            return []
        return [
            a
            for a in page_args
            if isinstance(a, dict) and a.get("key") not in cls.SAVED_PAGE_ARG_MAP
        ]

    @classmethod
    def _report_unsaved_page_args(cls, page_args: Any) -> None:
        """Logs unsaved keys of `require.config.params['args']`.

        Reports JS type, size, and a short JSON preview so nothing is dropped silently.
        """
        if not isinstance(page_args, list):
            logger.warning("Could not enumerate page args keys (got %r).", type(page_args).__name__)
            return

        all_keys = [str(a.get("key")) for a in page_args if isinstance(a, dict)]
        unsaved = cls.find_unsaved_page_args(page_args)
        logger.debug("Page args keys found (%d): %s", len(all_keys), ", ".join(all_keys))

        if not unsaved:
            logger.debug("All page args keys are saved to the raw JSON.")
            return

        logger.warning("%d page args key(s) are NOT saved to the raw JSON:", len(unsaved))
        for arg in unsaved:
            logger.warning(
                "  - %s | type=%s | size=%s | preview=%s",
                arg.get("key"),
                arg.get("type"),
                arg.get("size"),
                arg.get("preview"),
            )

    def _poll_js_match_data(self) -> dict[str, Any] | None:
        """Polls the browser window for `matchCentreData` until ready or timeout.

        Also captures auxiliary dictionaries listed in `SAVED_PAGE_ARG_MAP` and reports
        every other `args` key that is not being saved.
        """
        self._ensure_started()
        deadline = time.time() + self.timeout_seconds
        saved_keys = list(self.SAVED_PAGE_ARG_MAP)
        poll_errors = (JavascriptException, WebDriverException, *self._cdp_error_types)
        while time.time() < deadline:
            try:
                result = self._eval_page_args(saved_keys)
                saved_args = result.get("savedArgs") if isinstance(result, dict) else None
                if isinstance(saved_args, dict) and isinstance(
                    saved_args.get("matchCentreData"),
                    dict,
                ):
                    match_data: dict[str, Any] = saved_args["matchCentreData"]
                    self._report_unsaved_page_args(result.get("pageArgs"))
                    for page_key, data_key in self.SAVED_PAGE_ARG_MAP.items():
                        if data_key and saved_args.get(page_key):
                            match_data[data_key] = saved_args[page_key]
                    return match_data
            except poll_errors:
                pass

            time.sleep(self.poll_interval)

        return None

    def scrape_match(self, match_id: int) -> dict[str, Any]:
        """Navigates to a WhoScored Match Centre URL and extracts `matchCentreData`.

        Args:
            match_id: Numeric WhoScored match ID (e.g. 1729376).

        Returns:
            Dictionary containing the complete `matchCentreData` structure.

        Raises:
            WhoScoredScraperError: If `matchCentreData` cannot be retrieved via JS or HTML fallback.
        """
        match_url = self.build_match_url(match_id)
        logger.debug("Navigating to match URL: %s", match_url)
        self._navigate(match_url)

        # Method 1 (Primary & Most Reliable): Poll the browser's parsed JS object
        match_data = self._poll_js_match_data()

        # Method 2 (Fallback): Parse HTML source with balanced-brace JSON extraction
        if not match_data:
            logger.warning(
                "JS global not populated within timeout; trying HTML balanced-brace fallback...",
            )
            html_source = self._get_page_source(match_url)
            match_data = self.extract_all_from_html(html_source)
            if match_data:
                logger.warning(
                    "HTML fallback used: page args keys cannot be enumerated, so unsaved "
                    "keys are NOT reported for this match.",
                )

        if not match_data:
            raise WhoScoredScraperError(
                f"Could not extract 'matchCentreData' from {match_url}. "
                "Ensure the URL points to a valid WhoScored '/Live/' match centre page "
                "and was not blocked by a Cloudflare CAPTCHA challenge.",
            )

        self._attach_source_metadata(match_data, match_id)

        events_count = len(match_data.get("events", []))
        logger.debug(
            "Successfully extracted match data (matchId=%s, total_events=%d).",
            match_data.get("matchId", "unknown"),
            events_count,
        )
        return match_data
