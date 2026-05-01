"""
Tests for shortGPT/api_utils/eleven_api.py
Covers ElevenLabsAPI: get_voices, get_remaining_characters, generate_voice
Mocks all HTTP calls via unittest.mock.
"""
import json
import pytest
from unittest.mock import MagicMock, patch, mock_open

from shortGPT.api_utils.eleven_api import ElevenLabsAPI


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

FAKE_VOICES_RESPONSE = {
    "voices": [
        {"name": "Alice", "voice_id": "abc123"},
        {"name": "Bob",   "voice_id": "def456"},
    ]
}

FAKE_USER_RESPONSE = {
    "subscription": {
        "character_limit": 10000,
        "character_count": 3000,
    }
}


def _make_response(json_data=None, status_code=200, text=""):
    """Return a mock requests.Response-like object."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = json_data or {}
    mock_resp.text = text
    mock_resp.content = b"audio_bytes"
    return mock_resp


@pytest.fixture
def api(monkeypatch):
    """Return an ElevenLabsAPI instance with get_voices mocked at init time."""
    with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
        mock_get.return_value = _make_response(FAKE_VOICES_RESPONSE)
        instance = ElevenLabsAPI(api_key="test_key_123")
    return instance


# ---------------------------------------------------------------------------
# __init__ / get_voices
# ---------------------------------------------------------------------------

class TestGetVoices:
    def test_init_calls_get_voices(self):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_VOICES_RESPONSE)
            api = ElevenLabsAPI(api_key="key")
            mock_get.assert_called_once()

    def test_voices_dict_populated(self, api):
        assert api.voices == {"Alice": "abc123", "Bob": "def456"}

    def test_get_voices_returns_dict(self, api):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_VOICES_RESPONSE)
            result = api.get_voices()
        assert isinstance(result, dict)
        assert "Alice" in result

    def test_get_voices_url_contains_voices(self):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_VOICES_RESPONSE)
            api = ElevenLabsAPI(api_key="key")
            call_url = mock_get.call_args[0][0]
        assert "voices" in call_url

    def test_get_voices_sends_api_key_header(self):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_VOICES_RESPONSE)
            api = ElevenLabsAPI(api_key="my_secret")
            headers = mock_get.call_args[1]["headers"]
        assert headers.get("xi-api-key") == "my_secret"

    def test_get_voices_no_api_key_skips_header(self):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response({"voices": []})
            api = ElevenLabsAPI(api_key=None)
            headers = mock_get.call_args[1]["headers"]
        assert "xi-api-key" not in headers

    def test_empty_voices_list(self):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response({"voices": []})
            api = ElevenLabsAPI(api_key="key")
        assert api.voices == {}


# ---------------------------------------------------------------------------
# get_remaining_characters
# ---------------------------------------------------------------------------

class TestGetRemainingCharacters:
    def test_returns_correct_remaining(self, api):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_USER_RESPONSE)
            remaining = api.get_remaining_characters()
        assert remaining == 7000  # 10000 - 3000

    def test_raises_on_non_200(self, api):
        error_response = _make_response(
            json_data={"detail": {"message": "Unauthorized"}},
            status_code=401
        )
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = error_response
            with pytest.raises(Exception, match="Unauthorized"):
                api.get_remaining_characters()

    def test_uses_correct_url(self, api):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_USER_RESPONSE)
            api.get_remaining_characters()
            call_url = mock_get.call_args[0][0]
        assert "user" in call_url

    def test_sends_api_key_in_header(self, api):
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = _make_response(FAKE_USER_RESPONSE)
            api.get_remaining_characters()
            headers = mock_get.call_args[1]["headers"]
        assert headers.get("xi-api-key") == "test_key_123"

    def test_zero_remaining(self, api):
        response = _make_response({
            "subscription": {"character_limit": 5000, "character_count": 5000}
        })
        with patch("shortGPT.api_utils.eleven_api.requests.get") as mock_get:
            mock_get.return_value = response
            remaining = api.get_remaining_characters()
        assert remaining == 0


# ---------------------------------------------------------------------------
# generate_voice
# ---------------------------------------------------------------------------

class TestGenerateVoice:
    def test_successful_generation(self, api, tmp_path):
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=200)
            result = api.generate_voice(
                text="Hello world",
                character="Alice",
                filename=output_file,
            )
        assert result == output_file

    def test_file_written_on_success(self, api, tmp_path):
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=200)
            api.generate_voice("Hi", "Alice", output_file)
        assert open(output_file, "rb").read() == b"audio_bytes"

    def test_raises_on_error_status(self, api, tmp_path):
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=400, text="Bad request")
            with pytest.raises(Exception, match="Error in response"):
                api.generate_voice("Hi", "Alice", output_file)

    def test_url_contains_voice_id(self, api, tmp_path):
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=200)
            api.generate_voice("Hi", "Alice", output_file)
            call_url = mock_post.call_args[0][0]
        assert "abc123" in call_url

    def test_stability_and_clarity_in_payload(self, api, tmp_path):
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=200)
            api.generate_voice("Hi", "Alice", output_file, stability=0.5, clarity=0.8)
            payload = json.loads(mock_post.call_args[1]["data"])
        assert payload["stability"] == 0.5
        assert payload["similarity_boost"] == 0.8

    def test_unknown_character_still_calls_api(self, api, tmp_path, capsys):
        """Unknown character should print a warning but still attempt the call."""
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=200)
            # "Ghost" is not in voices; voice_id will be None
            api.generate_voice("Hi", "Ghost", output_file)
            captured = capsys.readouterr()
        assert "Ghost" in captured.out or mock_post.called

    def test_model_id_is_multilingual(self, api, tmp_path):
        output_file = str(tmp_path / "output.mp3")
        with patch("shortGPT.api_utils.eleven_api.requests.post") as mock_post:
            mock_post.return_value = _make_response(status_code=200)
            api.generate_voice("Hello", "Alice", output_file)
            payload = json.loads(mock_post.call_args[1]["data"])
        assert "multilingual" in payload["model_id"]
