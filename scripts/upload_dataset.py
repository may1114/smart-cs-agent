import json

from langsmith import Client

from config.settings import settings

client = Client(
    api_url=settings.langsmith_endpoint,
    api_key=settings.langsmith_api_key,
)
dataset_name = "cs_agent_test_dataset"

# 1. 从本地 JSON 文件读取数据
with open("tests/evals/agent_test_set.json", "r", encoding="utf-8") as f:
    examples = json.load(f)

# 2. 创建数据集
dataset = client.create_dataset(
    dataset_name=dataset_name, description="智能客服 Agent 黄金测试集"
)

# 3. 批量导入
client.create_examples(
    dataset_id=dataset.id,
    examples=examples,
)
print(f"数据集 {dataset_name} 导入完成，共 {len(examples)} 条用例")
