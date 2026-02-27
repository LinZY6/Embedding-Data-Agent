import asyncio
import json
import re
import uuid
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import ToolMessage, AIMessage, HumanMessage

# 1. 定义 Agent 的状态结构
class State(TypedDict):
    messages: Annotated[list, "对话消息列表"]

async def run_agent():
    # --- 2. 连接到你刚刚启动的 MCP Server ---
    # 确保 url 与 server.py 启动的地址一致
    client = MultiServerMCPClient(
        {
            "cleaning_server": {
                "url": "http://localhost:8000/sse", 
                "transport": "sse",
            }
        }
    )
    
    # 动态获取 Server 暴露的所有工具 (如 build_worker)
    mcp_tools = await client.get_tools()
    print(f"✅ 成功加载工具: {[t.name for t in mcp_tools]}")
    for t in mcp_tools:
        print(f"🛠️  工具名称: {t.name}")
        print(f"📝 工具描述: {t.description}") # 这里就是 MCP 自动找回来的描述
        print(f"📋 输入参数 Schema: {json.dumps(t.args_schema, indent=2, ensure_ascii=False) if hasattr(t, 'args_schema') else '无'}\n")
    
    
    # --- 3. 初始化大模型并绑定工具 ---
    # 这里的 model 参数需根据你的本地环境调整
    model = ChatOpenAI(
        model="Qwen3-VL-235B-A22B-Thinking", 
        openai_api_key="none", 
        openai_api_base="http://10.184.66.100:4249/v1",
        max_tokens=8192,
        # 关键修改：通过 extra_body 强制覆盖 tool_choice，避免触发后端的 auto 校验
        extra_body={
            "tool_choice": None, 
        }
    ).bind_tools(mcp_tools)

    with open("docs/agent_skills.md", "r") as f:md_file = f.read()
    # --- 4. 定义节点逻辑：处理模型输出与工具标签 ---
    def call_model(state: State):
        print("\n--- 🧠 Agent 正在思考 ---")
        
        # 注入系统指令，引导 Agent 优先使用工具
        system_instruction = (
            "你是一个拥有深度思考能力的数据清洗专家。\n"
            "在执行任何操作前，你必须先详细分析用户的意图，并解释你为什么要选择特定的工具和参数。\n"
            f"如果对路径或 SOP 有疑问，请参考 {md_file}。\n"
            "你的回复格式必须严格遵守：\n"
            "Thought: [在此处写下你的逻辑推理、参数选择理由以及对数据清洗风险的评估]\n"
            "<tool_call>\n"
            "{...}\n"
            "</tool_call>"
        )
        messages = [("system", system_instruction)] + state["messages"]
        
        response = model.invoke(messages)
        content = response.content
        
        # 匹配模型输出中的 <tool_call> 标签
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
                    print(f"🛠️  检测到工具调用需求: {tool_data['name']}")
                except Exception as e:
                    print(f"⚠️ 解析工具标签失败: {e}")
            
            return {"messages": [AIMessage(content=content, tool_calls=parsed_tool_calls)]}
        
        return {"messages": [response]}

    # --- 5. 构建 LangGraph 流程图 ---
    workflow = StateGraph(State)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(mcp_tools))

    workflow.set_entry_point("agent")

    def should_continue(state: State):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return END

    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")

    app = workflow.compile()

    # --- 6. 执行对话测试 ---
    user_input = """
我需要将s3://multimodal2025-processed/cql_process/embedding_retrieval/20260211_chunjie_70M/cluster_classify/chunjie_v4/merged_classify下的数据进行rebalance，达到期望的70M。s3_path为s3://multimodal2025-processed/cql_process/embedding_retrieval，task_name为20260211_chunjie_70M，version为chunjie_v4，重采样阈值为0.98
"""
    # user_input = "如果对路径或 SOP 有疑问该怎么做？我能看看操作具体内容吗？"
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
                    print(f"📥 工具执行反馈: {last_msg.content}")

if __name__ == "__main__":
    try:
        asyncio.run(run_agent())
    except KeyboardInterrupt:
        print("\nAgent 已停止。")