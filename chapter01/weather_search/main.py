"""
 实现一个简单的根据天气预测推荐旅游景点的智能旅行助手Agent。
"""


AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！
"""

import requests
import os
import re
from tavily import TavilyClient
from openai import OpenAI


# 天气查询工具
def get_weather(city: str) -> str:
    """
    通过调用 wttr.in API 查询真实的天气信息。
    """
    # API端点，我们请求JSON格式的数据
    url = f"https://wttr.in/{city}?format=j1"
    
    try:
        # 发起网络请求
        response = requests.get(url)
        # 检查响应状态码是否为200 (成功)
        response.raise_for_status() 
        # 解析返回的JSON数据
        data = response.json()
        
        # 提取当前天气状况
        current_condition = data['current_condition'][0]
        weather_desc = current_condition['weatherDesc'][0]['value']
        temp_c = current_condition['temp_C']
        
        # 格式化成自然语言返回
        return f"{city}当前天气：{weather_desc}，气温{temp_c}摄氏度"
        
    except requests.exceptions.RequestException as e:
        # 处理网络错误
        return f"错误：查询天气时遇到网络问题 - {e}"
    except (KeyError, IndexError) as e:
        # 处理数据解析错误
        return f"错误：解析天气数据失败，可能是城市名称无效 - {e}"

# 搜索推荐旅游工具
def get_attraction(city: str, weather: str) -> str:
    """
    根据城市和天气搜索推荐的旅游景点
    """
    # 调用 tavily 搜索给定天气所推荐的
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误：TAVILY_API_KEY 环境变量未设置"
    
    tavily_client = TavilyClient(api_key=api_key)
    query = f"'{city}'在'{weather}'天气下最值得去的旅游景点推荐及理由"
    
    try:
        response = tavily_client.search(query=query, search_depth="basic", include_answer=True)
        if response.get("answer"):
            return response["answer"]
        # 没有返回结果，格式化返回原始结果
        formatted_results = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']} : {result['content']}")
        if not formatted_results:
            return "抱歉，没有找到相关的旅游景点推荐。"
        return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)
    except Exception as e:
        return f"执行 Tavily 搜索时发生错误: {e}"

available_tools = {
    "get_weather": get_weather,
    "get_attraction": get_attraction
}


class OpanAICompatibleAgent:
    """
    调用任何兼容OpenAI 接口格式的LLM服务客户端
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def generate(self, prompt: str, system_prompt: str) -> str:
        """
        通过 LLM API 生成回应
        """
        print("正在调用大语言模型.....")
        try:
            messages = [
                {"role": 'system', "content": system_prompt},
                {"role": 'user', "content": prompt}
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False
            )
            answer = response.choices[0].message.content
            print("大语言模型响应成功。")
            return answer
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return "错误:调用语言模型服务时出错。"


# Agent 主流程，按照 感知——>思考(规划+工具选择)——>行动——>观察的流程进行
# LLM 客户端环境配置
API_KEY = "ak_2RY9SX6Fy2XI8t834Q25u6C29w30o"
BASE_URL = "https://api.longcat.chat/openai"
MODEL_ID = "LongCat-Flash-Lite"
TAVILY_API_KEY = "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"
os.environ['TAVILY_API_KEY'] = TAVILY_API_KEY
llm = OpanAICompatibleAgent(model=MODEL_ID, api_key=API_KEY, base_url=BASE_URL)

#请求初始化
user_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
prompt_history = [f'用户请求：{user_prompt}']
print(f"用户请求：{user_prompt}\n")

#主循环
for i in range(5):
    print(f"--- 循环 {i+1} ---\n")
    
    # 构建提示词
    full_prompt = "\n".join(prompt_history)
    llm_output = llm.generate(prompt=full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)
    
    # 模型输出多个 Thought-Action，需要截断
    match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)', llm_output, re.DOTALL)
    if match:
        truncated = match.group(1).strip()
        if truncated != llm_output.strip():
            llm_output = truncated
            print("已截断多余的 Thought-Action 对")
    print(f"模型输出:\n{llm_output}\n")
    prompt_history.append(llm_output)
    
    # 解析并执行行动
    action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
    if not action_match:
        observation = "错误: 未能解析到 Action 字段。请确保你的回复严格遵循 'Thought: ... Action: ...' 的格式。"
        observation_str = f"Observation: {observation}"
        print(f"{observation_str}\n" + "="*40)
        prompt_history.append(observation_str)
        print("解析错误:模型输出中未找到 Action。")
        continue
    action_str = action_match.group(1).strip()

    if action_str.startswith("Finish"):
        final_answer = re.match(r"Finish\[(.*)\]", action_str).group(1)
        print(f"任务完成，最终答案: {final_answer}")
        break

    tool_name = re.search(r"(\w+)\(", action_str).group(1)
    args_str = re.search(r"\((.*)\)", action_str).group(1)
    kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))

    if tool_name in available_tools:
        observation = available_tools[tool_name](**kwargs)
    else:
        observation = f"错误：未知工具 {tool_name}"
    
    # 观察结果
    observation_str = f"Observation: {observation}"
    print(f"{observation_str}\n" + "="*40)
    prompt_history.append(observation_str)