import time
import pynvml
from vllm import LLM, SamplingParams

def get_gpu_info():
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / 1024**2, info.free / 1024**2
    except:
        return 0, 0

# 1. 启动前显存检查
used, free = get_gpu_info()
print(f"--- 引擎初始化前显存: 已用 {used:.0f}MB, 剩余 {free:.0f}MB ---")

# 2. 初始化 vLLM 离线引擎
# 注意：这里会直接占用显存，gpu_memory_utilization 可以根据需要调整
llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    trust_remote_code=True,
    gpu_memory_utilization=0.8, # 预占 80% 显存
    max_model_len=1024,
    enforce_eager=True # 节省 CUDA graph 占用的显存
)

# 3. 设置采样参数 (对应 OpenAI 的 temperature 等)
sampling_params = SamplingParams(
    temperature=0.3,
    max_tokens=512,
    # 离线版默认不支持流式直接打印到终端，但我们可以通过生成循环实现
)

prompt = "用 Python 写一个高效的 TwoSum 函数并解释"

# 4. 执行推理并计时
print("\n正在生成回答...\n")
start_time = time.time()

# vLLM generate 接收的是列表（支持批处理）
outputs = llm.generate([prompt], sampling_params)

# 5. 处理结果
full_content = ""
for output in outputs:
    full_content = output.outputs[0].text
    print(f"生成的回答:\n{full_content}")

# 6. 性能结算
end_time = time.time()
duration = end_time - start_time

# 离线版可以获取极其精确的 token 计数
prompt_token_ids = outputs[0].prompt_token_ids
completion_token_ids = outputs[0].outputs[0].token_ids
token_count = len(completion_token_ids)

print(f"\n--- 性能统计 ---")
print(f"总耗时: {duration:.2f} 秒")
print(f"实际生成 Token 数: {token_count}")
print(f"准确速度: {token_count / duration:.1f} tokens/s")

used_after, _ = get_gpu_info()
print(f"当前显存占用: {used_after:.0f}MB")