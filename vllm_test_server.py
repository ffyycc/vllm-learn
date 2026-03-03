import time
from openai import OpenAI
import pynvml
import httpx

# vllm serve Qwen/Qwen2.5-1.5B-Instruct --gpu-memory-utilization 0.8 --max-model-len 2048

def get_gpu_info():
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return info.used / 1024**2, info.free / 1024**2

# 1. 初始状态检查
used, free = get_gpu_info()
print(f"--- 启动前显存: 已用 {used:.0f}MB, 剩余 {free:.0f}MB ---")

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1",
    timeout=httpx.Timeout(20.0, read=5.0, connect=5.0) 
)

# 2. 发起流式请求
start_time = time.time()
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "用 Python 写一个高效的 TwoSum 函数并解释"}],
    stream=True, # 开启流式输出
    temperature=0.3, # 调低随机性，适合写代码
)

print("生成的回答: ", end="", flush=True)
full_content = ""
for chunk in response:
    content = chunk.choices[0].delta.content
    if content:
        full_content += content
        print(content, end="", flush=True)

# 3. 性能结算
end_time = time.time()
duration = end_time - start_time
# 估算 token 数量 (简单粗暴按字符算，实际可用 response 里的 usage 字段)
token_count = len(full_content) / 2 # 粗略估算
print(f"\n\n--- 性能统计 ---")
print(f"总耗时: {duration:.2f} 秒")
print(f"预估速度: {token_count / duration:.1f} tokens/s")

used_after, _ = get_gpu_info()
print(f"当前显存占用: {used_after:.0f}MB")