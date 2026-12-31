import requests
import json
from opik import track

client = track(project_name="testQwen35Mac")
# BASE_URL = "http://192.168.1.5:11434/api/chat/"
BASE_URL = "http://192.168.1.5:11434/v1/chat/completions"
# 
import requests
import json
from opik import track

@track(project_name="testQwen35Mac")
def chat_stream(messages):
    payload = {
        "model": "qwen2.5-coder:7b",
        "max_tokens": 1024,
        "stream": True,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(BASE_URL, json=payload, timeout=180, stream=True)
    resp.raise_for_status()
    # 强制按 utf-8 解码，避免 iter_lines 乱码
    resp.encoding = "utf-8"

    answer_buf = ""
    for raw_line in resp.iter_lines(decode_unicode=False):
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if line == "data: [DONE]":
            break
        if not line.startswith("data: "):
            continue
        try:
            data = json.loads(line[6:])
        except json.JSONDecodeError:
            continue

        choices = data.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta", {})
        content = delta.get("content")
        if content:
            answer_buf += content
            print(content, end="", flush=True)

    print()
    return answer_buf

def main():
    messages = [
        {"role": "system", "content": "你是一个乐于助人的助手。"}
    ]
    print("持续对话已启动，输入 exit 退出\n")
    while True:
        user_input = input("你：").strip()
        if user_input == "exit":
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        print("助手：", end="")
        reply = chat_stream(messages)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    import torch
    print(torch.xpu.is_available())  # 应返回 True
    print(torch.xpu.get_device_name(0))  # 应显示 Arc 140T 或类似名称
    try:
        pass
        # main()
    except KeyboardInterrupt:
        print("\n已退出。")
    except Exception as e:
        print(f"\n❌ 异常：{type(e).__name__}: {e}")
        