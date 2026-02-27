import asyncio
import json
import re
import uuid
import sys
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import ToolMessage, AIMessage, HumanMessage
from langchain_core.tools import tool

# 1. 定义本地工具：用于在终端请求用户输入
@tool
def ask_human_for_info(question: str) -> str:
    """
    当 Agent 发现缺少必要信息（如路径、参数、配置确认）无法继续执行时，调用此工具向用户提问。
    终端会挂起并等待用户输入，输入的内容将作为工具结果返回给 Agent。
    """
    print(f"\n\n❓ [Agent 提问]: {question}")
    user_response = input("👉 [请输入补充信息] (或输入 'exit' 退出): ")
    if user_response.lower() == 'exit':
        sys.exit(0)
    return user_response

class State(TypedDict):
    messages: Annotated[list, "对话消息列表"]

async def run_agent():
    # --- 2. 连接 MCP Server ---
    client = MultiServerMCPClient(
        {"cleaning_server": {"url": "http://localhost:8000/sse", "transport": "sse"}}
    )
    
    # 获取远程工具并合并本地工具
    remote_mcp_tools = await client.get_tools()
    all_tools = list(remote_mcp_tools) + [ask_human_for_info]
    
    print(f"✅ 成功加载工具: {[t.name for t in all_tools]}")
    
    # --- 3. 初始化大模型 ---
    model = ChatOpenAI(
        model="Qwen3-VL-235B-A22B-Thinking", 
        openai_api_key="none", 
        openai_api_base="http://10.184.66.100:4249/v1",
        max_tokens=8192,
        extra_body={"tool_choice": None}
    ).bind_tools(all_tools) # 绑定合并后的工具

    with open("docs/agent_skills.md", "r") as f:
        md_file = f.read()

    # --- 4. 定义节点逻辑 ---
    def call_model(state: State):
        print("\n--- 🧠 Agent 正在查阅历史记录并思考 ---")
        
        # 获取历史消息
        history = state["messages"]
        
        # 强化指令：要求它必须先检索历史
        system_instruction = (
            "你是一个拥有深度记忆能力的数据清洗专家。\n"
            "【重要指令】：在询问用户之前，你必须通过阅读下方的‘对话历史’来检查用户是否已经提供过相关信息（如 task_name, S3 路径等）。\n"
            "如果用户已经提供过，严禁重复询问，直接提取并执行下一步工具调用。\n"
            # "你需要输出你的思考内容，来告诉用户为什么要这么做，为什么要调用这个工具，当信息不充分时要向用户确认信息。\n"
            f"【操作手册规范】：\n{md_file}\n"
        )
        
        # 构造完整消息流
        messages = [("system", system_instruction)] + history
        
        response = model.invoke(messages)
        content = response.content
        
        tool_pattern = r'<tool_call>\n(.*?)\n</tool_call>'
        matches = re.findall(tool_pattern, content, re.DOTALL)
        
        if matches:
            parsed_tool_calls = []
            for match in matches:
                try:
                    tool_data = json.loads(match)
                    parsed_tool_calls.append({
                        "name": tool_data["name"],
                        "args": tool_data["arguments"],
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "tool_call"
                    })
                except Exception as e:
                    print(f"⚠️ 解析工具标签失败: {e}")
            return {"messages": [AIMessage(content=content, tool_calls=parsed_tool_calls)]}
        return {"messages": [response]}

    # --- 5. 构建流程图 ---
    workflow = StateGraph(State)
    workflow.add_node("agent", call_model)
    # ToolNode 会自动根据名称分发是调用远程 MCP 还是本地函数
    workflow.add_node("tools", ToolNode(all_tools))

    workflow.set_entry_point("agent")

    def should_continue(state: State):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return END

    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")
    app = workflow.compile()

    # --- 6. 运行 ---
    user_input = """
我需要将s3://multimodal2025-processed/cql_process/embedding_retrieval/20260211_chunjie_70M/cluster_classify/chunjie_v4/merged_classify下的数据进行rebalance，达到期望的70M。s3_path为s3://multimodal2025-processed/cql_process/embedding_retrieval，task_name为20260211_chunjie_70M，version为chunjie_v4，重采样阈值为0.98
"""
    print(f"👤 用户指令: {user_input}")

    async for chunk in app.astream(
        {"messages": [HumanMessage(content=user_input)]}, 
        stream_mode="updates" 
    ):
        for node_name, output in chunk.items():
            if "messages" in output:
                last_msg = output["messages"][-1]
                print(f"\n[{node_name}] >>>")
                if isinstance(last_msg, AIMessage) and last_msg.content:
                    print(last_msg.content)
                elif isinstance(last_msg, ToolMessage):
                    # 如果是本地工具返回，会显示在这里
                    print(f"📥 信息已同步给 Agent: {last_msg.content}")

if __name__ == "__main__":
    try:
        asyncio.run(run_agent())
    except KeyboardInterrupt:
        print("\nAgent 已停止。")