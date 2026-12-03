from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat import ChatCompletionToolUnionParam
from collections.abc import Callable
from pathlib import Path
from typing import cast
import json

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = "qwen3.5:2b"

WORKSPACE = Path(__file__).parent / "workspace"

def list_files() -> str:
    return "\n".join(p.name for p in WORKSPACE.iterdir()) or "(empty)"

def read_file(filename: str) -> str:
    path = WORKSPACE / filename
    if not path.is_file():
        return f"error: no file named {filename}"
    return path.read_text(encoding="utf-8")

TOOLS: dict[str, Callable[..., str]] = {
    "list_files": list_files,
    "read_file": read_file,
}

TOOL_SCHEMAS: list[ChatCompletionToolUnionParam] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files in the user's workspace folder",
            "parameters": {"type": "object", "properties": {}},
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read one file from the user's workspace folder",
            "parameters": {
                "type": "object", 
                "properties": { "filename": { "type": "string" } },
                "required": ["filename"]
            },
        }
    },
]

def chat(user_message: str) -> str:
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "You are a helpful assistant"}, 
        {"role": "user", "content": user_message},
    ]
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOL_SCHEMAS,
    )
    
    message = response.choices[0].message
    if not message.tool_calls:
        return message.content or ""
    
    messages.append(cast(ChatCompletionMessageParam, message.model_dump(exclude_none=True)))
    for call in message.tool_calls:
        if call.type != "function":
            continue
        args = json.loads(call.function.arguments or "{}")
        print(f"[tool] {call.function.name}({args})")
        result = TOOLS[call.function.name](**args)
        messages.append({ 
            "role": "tool",
            "tool_call_id": call.id,
            "content": result
        })
    
    final = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )
    
    return final.choices[0].message.content or ""

if __name__ == "__main__":
    print(f"v0 assistant ({MODEL}) - ctrl+c to quit")
    try:
        while True:
            question = input("\nyou: ")
            print("thinking...")
            print("\nassistant: ", chat(question))
    except(EOFError, KeyboardInterrupt):
        print("\nbye!")