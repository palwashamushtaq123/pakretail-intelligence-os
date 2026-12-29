import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
FALLBACK_MODELS = [
    PRIMARY_MODEL,
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


def _get_keys() -> list[str]:
    keys = [
        os.getenv("GOOGLE_API_KEY_1", "").strip(),
        os.getenv("GOOGLE_API_KEY_2", "").strip(),
        os.getenv("GEMINI_API_KEY", "").strip(),
    ]
    return [k for k in dict.fromkeys(keys) if k]


def generate_text(
    prompt: str,
    system_instruction: str = "",
    temperature: float = 0.2,
    fallback_text: str | None = None,
) -> str:
    keys = _get_keys()
    last_err = None

    for api_key in keys:
        client = genai.Client(api_key=api_key)
        for model_name in dict.fromkeys(FALLBACK_MODELS):
            try:
                config = {"temperature": temperature}
                if system_instruction:
                    config["system_instruction"] = system_instruction
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if resp and resp.text:
                    return resp.text.strip()
            except Exception as exc:
                last_err = exc
                continue

    if fallback_text is not None:
        return fallback_text

    raise RuntimeError(f"All Gemini API keys/models failed: {last_err}")
