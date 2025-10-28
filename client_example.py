import os

from openai import OpenAI


def main() -> None:
    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    api_key = os.getenv("OPENAI_API_KEY", "dummy")
    model = os.getenv("OPENAI_MODEL", os.getenv("SERVE_MODEL_NAME", "local-model"))

    client = OpenAI(base_url=base_url, api_key=api_key)

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello from vLLM."},
        ],
        temperature=0.2,
        max_tokens=64,
    )
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()




