"""Tests for data/loader.py — all Alpaca API calls are mocked."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from data.loader import DataLoadError, MarketDataLoader

# ── Fake Alpaca response helpers ──────────────────────────────────────

FAKE_API_KEY    = "PKTEST12345678"
FAKE_API_SECRET = "secretkey9876543210abcdef"


def _make_alpaca_bars(n_rows: int = 600) -> list[dict]:
    """Return synthetic Alpaca OHLCV bar dicts (BTC/USD format)."""
    timestamps = pd.date_range("2022-01-01", periods=n_rows, freq="1h", tz="UTC")
    rng        = np.random.default_rng(42)
    prices     = 30_000 + np.cumsum(rng.normal(0, 100, n_rows))

    return [
        {
            "t": ts.isoformat(),
            "o": float(prices[i] + rng.uniform(-50, 50)),
            "h": float(prices[i] + abs(rng.uniform(0, 200))),
            "l": float(prices[i] - abs(rng.uniform(0, 200))),
            "c": float(prices[i]),
            "v": float(abs(rng.normal(1_000, 100))),
            "n": int(rng.integers(100, 5000)),
            "vw": float(prices[i]),
        }
        for i, ts in enumerate(timestamps)
    ]


def _mock_response(
    bars: list[dict],
    next_page_token: str | None = None,
    status_code: int = 200,
) -> MagicMock:
    """Build a mock requests.Response returning Alpaca bar payload."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = {
        "bars": {"BTC/USD": bars},
        "next_page_token": next_page_token,
    }
    resp.raise_for_status.return_value = None
    return resp


@pytest.fixture
def loader() -> MarketDataLoader:
    return MarketDataLoader(api_key=FAKE_API_KEY, api_secret=FAKE_API_SECRET)


# ── Tests ─────────────────────────────────────────────────────────────

class TestFetchColumnSchema:
    @patch("data.loader.requests.get")
    def test_returns_ohlcv_plus_symbol_columns(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        df = loader.fetch("BTC-USD")

        for col in ("open", "high", "low", "close", "volume", "symbol"):
            assert col in df.columns, f"Missing column: {col}"

    @patch("data.loader.requests.get")
    def test_symbol_column_has_correct_value(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        df = loader.fetch("BTC-USD")
        assert (df["symbol"] == "BTC-USD").all()


class TestFetchValidation:
    def test_raises_data_load_error_for_unknown_symbol(self, loader):
        with pytest.raises(DataLoadError, match="Unknown symbol"):
            loader.fetch("UNKNOWN-XYZ")

    def test_raises_when_no_api_key_set(self):
        loader_no_key = MarketDataLoader(api_key="", api_secret="")
        with patch("data.loader.requests.get") as mock_get:
            mock_get.return_value = _mock_response(_make_alpaca_bars())
            with pytest.raises(DataLoadError, match="Alpaca credentials"):
                loader_no_key.fetch("BTC-USD")

    def test_raises_when_only_secret_missing(self):
        loader_no_secret = MarketDataLoader(api_key=FAKE_API_KEY, api_secret="")
        with patch("data.loader.requests.get") as mock_get:
            mock_get.return_value = _mock_response(_make_alpaca_bars())
            with pytest.raises(DataLoadError, match="Alpaca credentials"):
                loader_no_secret.fetch("BTC-USD")

    @patch("data.loader.requests.get")
    def test_raises_for_insufficient_rows(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars(n_rows=100))
        with pytest.raises(DataLoadError, match="Insufficient data"):
            loader.fetch("BTC-USD")

    @patch("data.loader.requests.get")
    def test_raises_when_api_returns_empty_bars(self, mock_get, loader):
        mock_get.return_value = _mock_response([])
        with pytest.raises(DataLoadError):
            loader.fetch("BTC-USD")

    @patch("data.loader.requests.get")
    def test_raises_when_requests_raises(self, mock_get, loader):
        import requests as req_lib
        mock_get.side_effect = req_lib.RequestException("network error")
        with pytest.raises(DataLoadError, match="Alpaca request failed"):
            loader.fetch("BTC-USD")

    @patch("data.loader.requests.get")
    def test_raises_on_http_error(self, mock_get, loader):
        import requests as req_lib
        resp = MagicMock()
        resp.raise_for_status.side_effect = req_lib.HTTPError("403 Forbidden")
        mock_get.return_value = resp
        with pytest.raises(DataLoadError):
            loader.fetch("BTC-USD")


class TestFetchIndex:
    @patch("data.loader.requests.get")
    def test_has_datetime_index(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        df = loader.fetch("BTC-USD")
        assert isinstance(df.index, pd.DatetimeIndex)

    @patch("data.loader.requests.get")
    def test_index_is_utc_aware(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        df = loader.fetch("BTC-USD")
        assert df.index.tz is not None
        assert str(df.index.tz) == "UTC"

    @patch("data.loader.requests.get")
    def test_index_is_sorted_ascending(self, mock_get, loader):
        shuffled = list(reversed(_make_alpaca_bars()))
        mock_get.return_value = _mock_response(shuffled)
        df = loader.fetch("BTC-USD")
        assert df.index.is_monotonic_increasing


class TestAlpacaRequestDetails:
    @patch("data.loader.requests.get")
    def test_correct_base_url_called(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        loader.fetch("BTC-USD")
        url = mock_get.call_args[0][0]
        assert "data.alpaca.markets" in url
        assert "bars" in url

    @patch("data.loader.requests.get")
    def test_api_key_in_headers(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        loader.fetch("BTC-USD")
        headers = mock_get.call_args[1]["headers"]
        assert headers.get("APCA-API-KEY-ID") == FAKE_API_KEY

    @patch("data.loader.requests.get")
    def test_api_secret_in_headers(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        loader.fetch("BTC-USD")
        headers = mock_get.call_args[1]["headers"]
        assert headers.get("APCA-API-SECRET-KEY") == FAKE_API_SECRET

    @patch("data.loader.requests.get")
    def test_symbol_param_is_btc_usd_slash(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        loader.fetch("BTC-USD")
        params = mock_get.call_args[1]["params"]
        assert params.get("symbols") == "BTC/USD"

    @patch("data.loader.requests.get")
    def test_timeframe_param_is_1Hour(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        loader.fetch("BTC-USD")
        params = mock_get.call_args[1]["params"]
        assert params.get("timeframe") == "1Hour"


class TestPagination:
    @patch("data.loader.requests.get")
    def test_fetches_all_pages(self, mock_get, loader):
        """When next_page_token is present, the loader must fetch the next page."""
        page1 = _make_alpaca_bars(n_rows=400)
        page2 = _make_alpaca_bars(n_rows=300)
        # Adjust page2 timestamps so they don't overlap
        for bar in page2:
            bar["t"] = str(
                pd.to_datetime(bar["t"]) + pd.Timedelta(hours=400)
            )

        mock_get.side_effect = [
            _mock_response(page1, next_page_token="tok123"),
            _mock_response(page2, next_page_token=None),
        ]
        df = loader.fetch("BTC-USD")
        assert len(df) == 700
        assert mock_get.call_count == 2

    @patch("data.loader.requests.get")
    def test_page_token_sent_on_second_request(self, mock_get, loader):
        page1 = _make_alpaca_bars(n_rows=400)
        page2 = _make_alpaca_bars(n_rows=300)
        for bar in page2:
            bar["t"] = str(
                pd.to_datetime(bar["t"]) + pd.Timedelta(hours=400)
            )
        mock_get.side_effect = [
            _mock_response(page1, next_page_token="cursor_abc"),
            _mock_response(page2, next_page_token=None),
        ]
        loader.fetch("BTC-USD")
        second_call_params = mock_get.call_args_list[1][1]["params"]
        assert second_call_params.get("page_token") == "cursor_abc"


class TestFetchMulti:
    @patch("data.loader.requests.get")
    def test_returns_dict_keyed_by_symbol(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        result = loader.fetch_multi(["BTC-USD"])
        assert "BTC-USD" in result

    @patch("data.loader.requests.get")
    def test_each_value_is_dataframe(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        result = loader.fetch_multi(["BTC-USD"])
        assert isinstance(result["BTC-USD"], pd.DataFrame)


class TestNoLiveAPI:
    @patch("data.loader.requests.get")
    def test_requests_get_is_mocked_not_live(self, mock_get, loader):
        mock_get.return_value = _mock_response(_make_alpaca_bars())
        loader.fetch("BTC-USD")
        mock_get.assert_called_once()

