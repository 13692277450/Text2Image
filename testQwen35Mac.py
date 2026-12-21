import requests
import json

BASE_URL = "http://192.168.1.35:8080/v1/chat/completions"


def chat_stream(messages):
    payload = {
        "model": "mlx-community/Qwen3.5-9B-MLX-4bit",
        "max_tokens": 1024,
        "stream": True,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(BASE_URL, json=payload, timeout=180, stream=True)
    resp.raise_for_status()

    answer_buf = ""
    # 按行迭代 SSE 事件，避免手动 split("\n") 跨 chunk 截断
    for line in resp.iter_lines(decode_unicode=True):
        if not line:
            continue
        line = line.strip()
        if line == "data: [DONE]":
            print()
            return answer_buf
        if not line.startswith("data: "): # type: ignore
            continue
        try:
            data = json.loads(line[6:])
        except json.JSONDecodeError:
            continue

        choices = data.get("choices")
        if not choices:
            continue
        delta = choices[0].get("delta", {})

        # 正式回答内容
        content = delta.get("content")
        if content:
            answer_buf += content
            print(content, end="", flush=True)

        # 如果后端仍返回 reasoning（thinking 未完全关闭），可选择不显示
        # reasoning = delta.get("reasoning")
        # if reasoning:
        #     print(reasoning, end="", flush=True)

    print()
    return answer_buf


def main():
    messages = [
        {"role": "system", "content": "你是一个乐于助人的中文助手。"}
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
    try:
        main()
    except KeyboardInterrupt:
        print("\n已退出。")
    except Exception as e:
        print(f"\n❌ 异常：{type(e).__name__}: {e}")