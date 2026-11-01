import httpx
from langchain.tools import tool

from config.settings import settings


@tool
def product_query(product_desc: str) -> dict:
    """
    商品查询工具，根据商品描述查询商品信息,
    包括：
      - 商品名称
      - 商品描述
      - 商品价格
      - 商品图片
      - 商品属性
    """
    try:
        response = httpx.get(
            f"{settings.ecommerce_api_base}/products?desc={product_desc}",
            headers={"Authorization": f"Bearer {settings.ecommerce_api_token}"},
        )
        if response.status_code != 200:
            return {"error": "商品系统错误，请稍后重试或转人工"}
    except httpx.TimeoutException:
        return {"error": "商品系统超时，请稍后重试或转人工"}
    return response.json()
